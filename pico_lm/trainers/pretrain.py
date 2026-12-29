"""阶段 2：预训练 —— 用「预测下一个词」任务在大段语料上训练模型，让它学会语言规律。

【一次训练循环在做什么（最重要的一段，建议从这里理解）】
    for step in range(1, steps + 1):     # 重复很多步
        x, y = next(batch_iter)          # 1. 取一小批数据：x 是输入，y 是正确答案
        _, loss = model(x, y)            # 2. 前向：模型预测 + 和答案比较，得到损失 loss
        optimizer.zero_grad(...)         # 3. 清空上一次的梯度
        loss.backward()                  # 4. 反向传播：算出每个参数该往哪个方向改
        clip_grad_norm_(...)             # 5. 梯度裁剪：防止一步改得太猛
        optimizer.step()                 # 6. 真正更新参数（这就是「学习」发生的地方）

后面 SFT / DPO / RM / PPO 的循环骨架都与此类似，只是 loss 的算法不同。
"""
import math

import torch
from torch.utils.data import DataLoader, random_split

from ..config import resolve
from ..data.datasets import BlockDataset
from ..data.tokenizer import load_or_build_tokenizer
from ..models.gpt import TinyGPT
from .common import generate, get_device, save_checkpoint, set_seed


@torch.no_grad()  # 评估只看 loss，不需要算梯度
def _evaluate(model: TinyGPT, dataset, batch_size: int, device: torch.device) -> float:
    """在验证集上算平均损失（模型没见过的数据，用来判断是否真的学到规律而不是死记）。"""
    was_training = model.training
    model.eval()  # 关闭 dropout，结果稳定
    total, count = 0.0, 0
    for x, y in DataLoader(dataset, batch_size=batch_size):
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        # loss 是这批样本的平均损失，乘以样本数还原成「总损失」，最后再除以总样本数
        total += loss.item() * x.size(0)
        count += x.size(0)
    if was_training:
        model.train()  # 恢复原来的模式
    return total / max(count, 1)


def run(cfg: dict) -> None:
    """预训练入口：cfg 是 load_config("pretrain") 得到的配置字典。"""
    set_seed(cfg["seed"])  # 固定随机种子
    device = get_device(cfg["device"])  # cpu 或 cuda
    data_dir = resolve(cfg["paths"]["data_dir"])  # 数据目录的绝对路径
    out_dir = resolve(cfg["paths"]["out_dir"])  # 输出目录
    out_dir.mkdir(parents=True, exist_ok=True)  # 不存在就创建

    # 1) 准备词表和语料，把整篇文字编码成整数 id 列表
    tokenizer = load_or_build_tokenizer(data_dir, out_dir / "vocab.json")
    text = (data_dir / cfg["data"]["corpus"]).read_text(encoding="utf-8")
    token_ids = tokenizer.encode(text)

    # 2) 切成固定长度的小块，并随机划出 10% 做验证集
    block_size = cfg["data"]["block_size"]
    full_ds = BlockDataset(token_ids, block_size)
    n_val = max(1, int(len(full_ds) * cfg["data"]["val_ratio"]))
    # random_split 按给定数量把数据集随机分成两份；固定 generator 种子保证每次划分一致
    train_ds, val_ds = random_split(
        full_ds,
        [len(full_ds) - n_val, n_val],
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )

    # 3) 搭建模型。dict(cfg["model"], vocab_size=...) 把基础配置复制一份并加上词表大小
    model_cfg = dict(cfg["model"], vocab_size=tokenizer.vocab_size)
    model = TinyGPT(**model_cfg).to(device)
    print(
        f"[pretrain] device={device} vocab={tokenizer.vocab_size} params={model.num_params():,} "
        f"train_blocks={len(train_ds)} val_blocks={len(val_ds)}"
    )

    # 4) 优化器：AdamW 是训练 Transformer 最常用的优化器，lr 是学习率（步子大小）
    train_cfg = cfg["train"]
    loader = DataLoader(train_ds, batch_size=train_cfg["batch_size"], shuffle=True, drop_last=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=0.1)

    def infinite_batches():
        """无限循环地吐出 batch，这样训练步数不用受数据集大小限制。

        `yield` 让函数变成「生成器」：每次遇到 yield 就返回一个 batch，下次再继续循环。
        """
        while True:
            yield from loader

    batch_iter = infinite_batches()
    running_loss, running_n = 0.0, 0  # 用于计算一段时间内的平均训练损失
    model.train()  # 训练模式（启用 dropout）

    # 5) 主训练循环（就是文件开头注释里的 6 个步骤）
    for step in range(1, train_cfg["steps"] + 1):
        x, y = next(batch_iter)
        x, y = x.to(device), y.to(device)  # 数据也要搬到和模型相同的设备上
        _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # 梯度裁剪：把所有梯度的整体范数限制在 grad_clip 以内，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
        optimizer.step()

        running_loss += loss.item()  # .item() 把只有一个数的张量取出为 Python 浮点数
        running_n += 1
        if step % train_cfg["eval_every"] == 0 or step == train_cfg["steps"]:
            val_loss = _evaluate(model, val_ds, train_cfg["batch_size"], device)
            # ppl(困惑度) = exp(loss)，可以直观理解为「模型在多少个词里犹豫」，越低越好
            print(
                f"[pretrain] step {step:>4}/{train_cfg['steps']} "
                f"train_loss={running_loss / running_n:.3f} val_loss={val_loss:.3f} "
                f"ppl={math.exp(min(val_loss, 20)):.1f}"
            )
            running_loss, running_n = 0.0, 0  # 重置，统计下一段

    # 6) 保存 checkpoint（后续 SFT 阶段会加载它）
    ckpt_path = resolve(train_cfg["ckpt"])
    save_checkpoint(model, ckpt_path, extra={"stage": "pretrain", "step": train_cfg["steps"]})
    print(f"[pretrain] checkpoint -> {ckpt_path}")

    # 7) 生成一段续写，直观看看预训练学到了什么（此时只会续写，还不会答题）
    sample = generate(
        model,
        tokenizer,
        cfg["sample_prompt"],
        cfg["sample_tokens"],
        cfg["generate"]["temperature"],
        cfg["generate"]["top_k"],
        device,
    )
    print(f"[pretrain] 续写示例：{cfg['sample_prompt']}{sample}")
