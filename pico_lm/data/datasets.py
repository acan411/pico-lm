"""数据集模块：把 data/ 里的原始文本和 jsonl 转成训练要用的「输入 x + 答案 y」。

【先理解训练数据的统一形式】
- 语言模型的训练永远是：给模型看前面若干个 token（x），让它预测下一个 token（答案 y）。
- 比如 x = [豆, 豆, 很]，y = [豆, 很, 喜]。模型在位置 0 预测「豆」，位置 1 预测「很」……
- 不同阶段只是「喂什么数据、哪些位置算损失」不同：
  * 预训练：整篇语料连续切块，每个位置都算损失，学语言本身。
  * SFT：问答对，prompt（"问：你是谁？\\n答："）部分不算损失，只学回答部分 + 结束符 <eos>。
  * DPO / RM：每组样本同时包含 chosen（好回答）和 rejected（差回答），供后面比较。
  * PPO：只需要 prompt 列表，回答由模型现场生成（见 trainers/ppo.py）。

【y 里的 -100 是什么】
- PyTorch 的交叉熵损失函数约定：标签为 -100 的位置不计算损失（ignore_index=-100）。
- 所以我们把「prompt 部分」和「凑长度的 pad 部分」的 y 都填成 -100，模型就只学回答。

【Dataset 和 collate_fn 是什么】
- Dataset：像一个列表，需要能用 len(ds) 取长度、ds[i] 取第 i 个样本。PyTorch 的 DataLoader 靠这两个动作取数据。
- collate_fn：DataLoader 每次攒够一个 batch 的若干样本后，调用它把这些长短不一的样本拼成整齐的张量。
  这一步主要是做「右填充」：短句在末尾补 <pad>，让同一批样本长度一致。
"""
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset  # PyTorch 提供的数据集基类

from .tokenizer import CharTokenizer

IGNORE = -100  # 损失函数要忽略的标签值，含义见文件开头说明


def read_jsonl(path: str | Path) -> list[dict]:
    """读取 jsonl（每行一个 JSON 对象）文件，返回字典列表。"""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def pad_stack(seqs: list[list[int]], pad_value: int) -> torch.Tensor:
    """把若干长度不同的整数序列，右侧补 pad_value，堆叠成一个二维张量 [样本数, 最长长度]。

    例如 [[1, 2, 3], [4, 5]]，pad=0 -> tensor([[1,2,3],[4,5,0]])
    张量（Tensor）就是 PyTorch 里的多维数组，模型只能吃张量，不能直接吃 Python 列表。
    """
    max_len = max(len(s) for s in seqs)
    # torch.full 创建指定形状、全部填同一个值的张量；dtype=torch.long 表示整数（词 id 必须是整数）
    out = torch.full((len(seqs), max_len), pad_value, dtype=torch.long)
    for i, seq in enumerate(seqs):  # enumerate 同时拿到下标 i 和元素 seq
        out[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return out


class BlockDataset(Dataset):
    """预训练数据集：把整篇语料的 token 流按 block_size 切成固定长度的小块。

    长度为 block_size + 1 的块会拆成 x（前 block_size 个）和 y（整体后移一位），
    这样 y[j] 就是「看到 x[0..j] 后应该预测的下一个词」。
    """

    def __init__(self, token_ids: list[int], block_size: int):
        self.samples = []
        # range(起点, 终点, 步长)：每 block_size 个 token 取一段
        for start in range(0, len(token_ids) - block_size, block_size):
            chunk = token_ids[start:start + block_size + 1]  # 切片取 [start, start+block_size+1)
            self.samples.append((chunk[:-1], chunk[1:]))  # :-1 去掉最后一个；1: 去掉第一个

    def __len__(self) -> int:
        # DataLoader 会调用 len(dataset) 知道总共有多少个样本
        return len(self.samples)

    def __getitem__(self, idx: int):
        # 双下划线方法是 Python 的特殊方法：ds[idx] 时会自动调用它，返回第 idx 个样本
        x, y = self.samples[idx]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def encode_prompt_response(tokenizer: CharTokenizer, prompt: str, response: str) -> tuple[list[int], list[int]]:
    """把一条「提示 + 回答」编码成 (x, y)。

    规则：
    - 整串 id = prompt_ids + response_ids + [eos_id]（回答末尾加结束符，教模型学会收尾）。
    - x 是整串去掉最后一个 token，y 是整串去掉第一个 token（即 y 是 x 的「下一词」）。
    - prompt 内部位置的 y 置为 -100；prompt 最后一个位置要保留，它预测的是回答的第一个字。
    """
    prompt_ids = tokenizer.encode(prompt)
    response_ids = tokenizer.encode(response) + [tokenizer.eos_id]
    ids = prompt_ids + response_ids
    x = ids[:-1]
    # idx 是 x 中当前 token 的下标，它要预测的目标是 ids[idx + 1]
    # idx < len(prompt_ids) - 1 时目标仍落在 prompt 里，不算损失 -> -100
    y = [IGNORE if idx < len(prompt_ids) - 1 else ids[idx + 1] for idx in range(len(x))]
    return x, y


class SFTDataset(Dataset):
    """SFT 数据集：每条样本是 jsonl 里的一行 {prompt, response}。"""

    def __init__(self, tokenizer: CharTokenizer, rows: list[dict]):
        self.samples = [encode_prompt_response(tokenizer, r["prompt"], r["response"]) for r in rows]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        x, y = self.samples[idx]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


class PreferenceDataset(Dataset):
    """DPO 与 RM 共用：每条样本是 {prompt, chosen, rejected}，编码成两组 (x, y)。"""

    def __init__(self, tokenizer: CharTokenizer, rows: list[dict]):
        self.samples = []
        for r in rows:
            chosen = encode_prompt_response(tokenizer, r["prompt"], r["chosen"])
            rejected = encode_prompt_response(tokenizer, r["prompt"], r["rejected"])
            # 解包元组：chosen 本身就是 (x, y) 两个元素
            self.samples.append((chosen, rejected))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        (xc, yc), (xr, yr) = self.samples[idx]  # xc/yc = chosen 的输入/标签，xr/yr = rejected 的
        return (
            torch.tensor(xc, dtype=torch.long),
            torch.tensor(yc, dtype=torch.long),
            torch.tensor(xr, dtype=torch.long),
            torch.tensor(yr, dtype=torch.long),
        )


def sft_collate(batch, pad_id: int):
    """SFT 的 collate_fn：把 batch 里每条样本的 (x, y) 分别右填充后堆叠。

    batch 是 DataLoader 传进来的列表，每个元素就是 SFTDataset.__getitem__ 的返回值。
    """
    xs = pad_stack([b[0].tolist() for b in batch], pad_id)  # 输入用 <pad> 填充
    ys = pad_stack([b[1].tolist() for b in batch], IGNORE)  # 标签用 -100 填充（不计损失）
    return xs, ys


def preference_collate(batch, pad_id: int):
    """DPO / RM 的 collate_fn：chosen 和 rejected 各自填齐，返回 4 个张量。"""
    xc = pad_stack([b[0].tolist() for b in batch], pad_id)
    yc = pad_stack([b[1].tolist() for b in batch], IGNORE)
    xr = pad_stack([b[2].tolist() for b in batch], pad_id)
    yr = pad_stack([b[3].tolist() for b in batch], IGNORE)
    return xc, yc, xr, yr


def load_prompts(tokenizer: CharTokenizer, rows: list[dict]) -> list[list[int]]:
    """从偏好数据里提取去重后的 prompt，并编码成 id 列表（给 PPO 在线采样用）。"""
    seen, prompts = set(), []
    for r in rows:
        prompt = r["prompt"]
        if prompt not in seen:
            seen.add(prompt)
            prompts.append(tokenizer.encode(prompt))
    return prompts
