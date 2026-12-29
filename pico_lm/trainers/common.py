"""训练层公共工具：随机种子、设备选择、checkpoint 存取、对数概率计算、文本生成。

【为什么单独抽出来】
- 每个阶段（预训练 / SFT / DPO / RM / PPO）都要用这些能力，放在一个文件里避免重复代码。
- 这里不包含任何具体训练逻辑，只提供「零件」。
"""
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from ..data.tokenizer import CharTokenizer
from ..models.gpt import TinyGPT


def set_seed(seed: int) -> None:
    """固定随机种子，让每次运行的结果可复现（数据打乱、参数初始化、采样都变得可重复）。"""
    random.seed(seed)  # Python 自带的随机数
    torch.manual_seed(seed)  # PyTorch 的 CPU 随机数
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)  # 有 GPU 时同时固定 GPU 随机数


def get_device(name: str) -> torch.device:
    """根据配置决定用 CPU 还是 GPU。

    name 可以是：
    - "auto"：有 GPU 就用 cuda，没有就用 cpu（推荐，代码不用改就能换机器跑）。
    - "cpu" / "cuda"：强制指定；如果写了 cuda 但机器没有 GPU，直接报清楚的错误。
    """
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("配置要求 cuda，但当前环境没有可用的 GPU；请把 device 改为 auto 或 cpu")
    return torch.device(name)


def save_checkpoint(model: torch.nn.Module, path: str | Path, extra: dict | None = None) -> None:
    """保存模型到文件（.pt）。

    保存三样东西：
    - model：模型当前所有参数的数值（state_dict）；
    - model_cfg：模型结构超参数，之后加载时靠它重新搭建同结构的空模型；
    - extra：调用方附加的信息，比如阶段名、训练步数。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)  # 目录不存在就创建
    payload = {"model": model.state_dict(), "model_cfg": dict(model.config)}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_gpt(path: str | Path, device: torch.device) -> TinyGPT:
    """从 checkpoint 文件恢复一个 TinyGPT 模型，并放到指定设备上。

    步骤：读文件 -> 按 model_cfg 搭出空模型 -> 把参数数值装进去 -> 搬到 device。
    weights_only=False 允许文件里除了张量还存放字典等普通 Python 对象（我们的 model_cfg）。
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = TinyGPT(**ckpt["model_cfg"])  # ** 表示把字典展开成关键字参数传进去
    model.load_state_dict(ckpt["model"])
    return model.to(device)


def response_token_logprobs(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor):
    """计算每个位置上「正确词的对数概率」，返回 (逐 token logp, mask)，形状都是 [b, t]。

    【为什么 DPO / PPO 需要这个】
    - 模型输出的是每个位置的打分 logits，先做 log_softmax 变成对数概率。
    - 再把 y 中正确答案所在位置的概率「挑」出来（gather），就是模型对这个答案的打分。
    - 对数概率越接近 0（负数越大），说明模型越「认同」这个答案。
    - mask 标出哪些位置是真正的回答 token（y != -100）；被 mask 掉的位置 logp 置 0，不参与求和。
    """
    logits, _ = model(x)  # 只要 logits，不需要内置的 loss
    log_probs = F.log_softmax(logits, dim=-1)  # 沿词表维度做 log_softmax
    mask = y.ne(-100)  # 布尔张量：True 表示这个位置要算回答
    safe_y = y.clamp(min=0)  # -100 不能拿去 gather，先夹到 0（这些位置之后会被 mask 成 0）
    # unsqueeze(-1) 把 y 从 [b, t] 变 [b, t, 1]；gather 沿词表维按 y 的 id 取值；squeeze 再去掉那一维
    token_lp = log_probs.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
    return token_lp * mask, mask  # 布尔张量乘数字会自动转成 0/1，起到「屏蔽非回答位置」的作用


@torch.no_grad()
def generate(
    model: TinyGPT,
    tokenizer: CharTokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    device: torch.device,
) -> str:
    """自回归生成：每次预测下一个 token，接到末尾，再预测下一个，直到达到长度或输出 <eos>。

    - `@torch.no_grad()`：生成只看结果、不训练，关掉梯度记录可以省内存、跑更快。
    - temperature：温度。越小越保守（总选最可能的词），越大越随机。
    - top_k：只在概率最高的 k 个候选里采样，避免抽到离谱的字。
    """
    model.eval()  # 切到评估模式（关闭 dropout）
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [tokenizer.bos_id]
    # 转成形状 [1, 长度] 的张量，并放到对应设备上；批量大小为 1
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    generated: list[int] = []
    max_len = model.config["max_seq_len"]

    for _ in range(max_new_tokens):
        # 只取最后 max_len 个 token 作为输入，超出模型上限的旧内容截掉
        logits, _ = model(idx[:, -max_len:])
        # 只关心最后一个位置的输出：它预测的是「下一个 token」
        logits = logits[:, -1, :] / max(temperature, 1e-6)
        if top_k > 0:
            # 取分数最高的 top_k 个值；比第 k 名还低的分数全部改成负无穷，softmax 后概率就是 0
            values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < values[:, [-1]]] = -float("inf")
        probs = F.softmax(logits, dim=-1)  # 转成概率分布
        next_id = torch.multinomial(probs, num_samples=1)  # 按概率随机抽 1 个 token
        if next_id.item() == tokenizer.eos_id:  # .item() 把单元素张量转成普通整数
            break
        # cat 把新 token 拼到序列末尾，形成新输入，继续下一轮预测
        idx = torch.cat([idx, next_id], dim=1)
        generated.append(next_id.item())
    return tokenizer.decode(generated)
