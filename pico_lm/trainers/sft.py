"""阶段 3：有监督微调（SFT）—— 在「问 -> 答」示范数据上继续训练，让模型学会按要求回答。

【和预训练的区别】
- 预训练用的是整篇连续文本，每个位置都算损失，模型只会「接着往下写」。
- SFT 用的是问答对，prompt（"问：你是谁？\\n答："）部分的标签是 -100，只学回答部分，
  相当于手把手教模型：看到这种格式的问题，就该这样回答。
- 训练循环骨架和 pretrain.py 完全一样，只是数据（SFTDataset）和初始权重（加载 pretrain.pt）不同。
"""
import torch
from torch.utils.data import DataLoader

from ..config import resolve
from ..data.datasets import SFTDataset, read_jsonl, sft_collate
from ..data.tokenizer import load_or_build_tokenizer
from .common import generate, get_device, load_gpt, save_checkpoint, set_seed


def run(cfg: dict) -> None:
    """SFT 入口：cfg 是 load_config("sft") 得到的配置字典。"""
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    data_dir = resolve(cfg["paths"]["data_dir"])
    out_dir = resolve(cfg["paths"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # 词表必须和预训练时是同一份（outputs/vocab.json 已存在就直接加载），否则 id 对不上
    tokenizer = load_or_build_tokenizer(data_dir, out_dir / "vocab.json")

    # 不从头建模型，而是加载预训练好的权重，在它的基础上继续训练
    train_cfg = cfg["train"]
    model = load_gpt(resolve(train_cfg["init"]), device)
    print(f"[sft] device={device} init={train_cfg['init']} params={model.num_params():,}")

    # 读取问答对，构建数据集和 DataLoader
    rows = read_jsonl(data_dir / cfg["data"]["sft"])
    dataset = SFTDataset(tokenizer, rows)
    pad_id = tokenizer.pad_id
    loader = DataLoader(
        dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,  # 每轮打乱顺序
        drop_last=True,  # 最后一批凑不满就丢掉，保证每批大小一致
        # collate_fn 决定如何把若干条样本拼成一个 batch。
        # 这里用 lambda（匿名小函数）把 pad_id 提前固定进去，交给 sft_collate 处理。
        collate_fn=lambda batch: sft_collate(batch, pad_id),
    )
    print(f"[sft] samples={len(dataset)}")

    def infinite_batches():
        """和数据加载器解耦：只要还训练就一直从 loader 里取下一批（取完会自动开始新一轮）。"""
        while True:
            yield from loader

    batch_iter = infinite_batches()
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"])
    running_loss, running_n = 0.0, 0
    model.train()

    # 主训练循环：与 pretrain.py 相同，都是 前向 -> 清零梯度 -> 反向传播 -> 裁剪 -> 更新
    for step in range(1, train_cfg["steps"] + 1):
        x, y = next(batch_iter)  # x: [batch, 序列长]，y 里 prompt 位置为 -100
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)  # 损失只在 y != -100 的回答位置计算

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
        optimizer.step()

        running_loss += loss.item()
        running_n += 1
        if step % train_cfg["eval_every"] == 0 or step == train_cfg["steps"]:
            print(f"[sft] step {step:>4}/{train_cfg['steps']} loss={running_loss / running_n:.3f}")
            running_loss, running_n = 0.0, 0

    # 保存 SFT 后的模型；DPO 或 RM+PPO 会以它为起点
    ckpt_path = resolve(train_cfg["ckpt"])
    save_checkpoint(model, ckpt_path, extra={"stage": "sft", "step": train_cfg["steps"]})
    print(f"[sft] checkpoint -> {ckpt_path}")

    # 用示例问题现场生成回答，检查模型是否学会「按格式答题」
    sample = generate(
        model,
        tokenizer,
        cfg["sample_prompt"],
        cfg["sample_tokens"],
        cfg["generate"]["temperature"],
        cfg["generate"]["top_k"],
        device,
    )
    print(f"[sft] 回答示例：{cfg['sample_prompt'].strip()}{sample}")
