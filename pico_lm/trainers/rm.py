"""阶段 4B-1：训练奖励模型（RM）—— 学一个「打分器」，给回答质量打分。

【它在 RM + PPO 路线里的作用】
- 输入一条 (prompt + 回答)，输出一个数字分数，分数越高表示回答越好。
- 之后 PPO 阶段用它当裁判：策略模型生成的回答由它打分，作为强化学习的奖励信号。

【怎么训练（Bradley-Terry 偏好损失）】
- 每条偏好对分别过一遍奖励模型：r_chosen = 好回答的分数，r_rejected = 差回答的分数。
- 希望 r_chosen - r_rejected（margin）越大越好。
- loss = -logsigmoid(margin)，和 DPO 的损失形式相同，只是这里的分数来自 RM 的打分头。

【和 DPO 的区别】
- DPO 直接用策略模型本身的对数概率做比较，不需要单独的模型；
- RM + PPO 多训练一个模型，再用强化学习去优化策略，步骤更多、更接近经典 RLHF。
"""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..config import resolve
from ..data.datasets import PreferenceDataset, pad_stack, read_jsonl
from ..data.tokenizer import load_or_build_tokenizer
from ..models.reward import RewardModel
from .common import get_device, load_gpt, save_checkpoint, set_seed


def run(cfg: dict) -> RewardModel:
    """RM 训练入口：cfg 是 load_config("rm_ppo") 得到的配置字典，返回训练好的奖励模型。"""
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    data_dir = resolve(cfg["paths"]["data_dir"])
    out_dir = resolve(cfg["paths"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_or_build_tokenizer(data_dir, out_dir / "vocab.json")
    pad_id = tokenizer.pad_id
    train_cfg = cfg["rm"]  # 奖励模型自己的训练配置在 rm_ppo.yaml 的 rm: 段

    # 以 SFT 模型为骨干（已具备基本语言能力），在外面加一个打分头
    base = load_gpt(resolve(train_cfg["init"]), device)
    model = RewardModel(base).to(device)

    # 和 DPO 用同一份偏好数据；RM 只需要 x（整句输入），不需要 y（标签）
    rows = read_jsonl(data_dir / cfg["data"]["dpo"])
    dataset = PreferenceDataset(tokenizer, rows)

    def collate(batch):
        """把一批样本里 chosen 的输入和 rejected 的输入分别补齐堆叠。"""
        xc = pad_stack([b[0].tolist() for b in batch], pad_id)
        xr = pad_stack([b[2].tolist() for b in batch], pad_id)
        return xc, xr

    loader = DataLoader(
        dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        drop_last=True,
        collate_fn=collate,
    )
    print(f"[rm] device={device} pairs={len(dataset)} init={train_cfg['init']}")

    def infinite_batches():
        while True:
            yield from loader

    batch_iter = infinite_batches()
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"])
    running = {"loss": 0.0, "margin": 0.0, "acc": 0.0, "n": 0}
    model.train()

    for step in range(1, train_cfg["steps"] + 1):
        xc, xr = next(batch_iter)
        xc, xr = xc.to(device), xr.to(device)

        # 奖励模型给好/差回答各打一个分，形状都是 [batch]
        r_chosen = model(xc, pad_id)
        r_rejected = model(xr, pad_id)
        margin = r_chosen - r_rejected
        loss = -F.logsigmoid(margin).mean()  # 好回答分数越高、差回答越低，loss 越小

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
        optimizer.step()

        running["loss"] += loss.item()
        running["margin"] += margin.mean().item()
        # pair_acc：有多少比例的偏好对打分顺序是正确的（好回答分数 > 差回答分数）
        running["acc"] += (r_chosen > r_rejected).float().mean().item()
        running["n"] += 1

        if step % train_cfg["eval_every"] == 0 or step == train_cfg["steps"]:
            n = max(running["n"], 1)
            print(
                f"[rm] step {step:>4}/{train_cfg['steps']} loss={running['loss'] / n:.3f} "
                f"margin={running['margin'] / n:.3f} pair_acc={running['acc'] / n:.2f}"
            )
            running = {"loss": 0.0, "margin": 0.0, "acc": 0.0, "n": 0}

    # 保存奖励模型（包含骨干参数和打分头）
    ckpt_path = resolve(train_cfg["ckpt"])
    save_checkpoint(model, ckpt_path, extra={"stage": "rm", "step": train_cfg["steps"]})
    print(f"[rm] checkpoint -> {ckpt_path}")
    return model
