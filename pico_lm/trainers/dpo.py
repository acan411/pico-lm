"""阶段 4A：DPO 对齐 —— 用「偏好对」直接教模型：好回答的概率要高于差回答。

【核心思想（不用奖励模型、不用强化学习，一个损失函数搞定）】
- 数据里每条都有 prompt、chosen（好的回答）、rejected（差的回答）。
- 分别算出策略模型对好/差回答的对数概率：policy_lp_c、policy_lp_r。
- 关键是「相对参考模型（冻结的 SFT 模型）的变化量」：
      margin = beta * [(策略: 好 - 差) - (参考: 好 - 差)]
  希望 margin 越大越好（策略比参考更偏爱好的回答），损失就是 -logsigmoid(margin)：
  margin 越是大正数，损失越接近 0；margin 是负数时损失很大，逼着模型去改。
- 保留「参考模型」是为了防止模型过度优化、把语言能力练坏。

【本文件的训练循环】
    for step:
        xc, yc, xr, yr = 一个 batch 的好/差样本
        policy_lp_c / policy_lp_r = 当前策略对好/差回答的打分
        ref_lp_c / ref_lp_r       = 冻结参考模型的打分（不训练）
        margin -> loss            = 上面公式
        反向传播更新「策略模型」参数（参考模型永远不变）
"""
import copy

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..config import resolve
from ..data.datasets import PreferenceDataset, preference_collate, read_jsonl
from ..data.tokenizer import load_or_build_tokenizer
from .common import (
    generate,
    get_device,
    load_gpt,
    response_token_logprobs,
    save_checkpoint,
    set_seed,
)


def _response_logp(model, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """算一条回答的对数概率（整句求和再按回答 token 数取平均），返回形状 [batch]。

    取平均是为了避免「长回答天然概率更低」带来的量级差异，小样本下更稳定。
    """
    token_lp, mask = response_token_logprobs(model, x, y)  # 逐 token 对数概率，非回答位置为 0
    # 先对每行求和（dim=1），再除以该行回答 token 数；clamp 防止除以 0
    return token_lp.sum(dim=1) / mask.sum(dim=1).clamp(min=1)


def run(cfg: dict) -> None:
    """DPO 入口：cfg 是 load_config("dpo") 得到的配置字典。"""
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    data_dir = resolve(cfg["paths"]["data_dir"])
    out_dir = resolve(cfg["paths"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_or_build_tokenizer(data_dir, out_dir / "vocab.json")
    train_cfg = cfg["train"]
    pad_id = tokenizer.pad_id

    # 策略模型：从 SFT 权重开始，会被更新
    policy = load_gpt(resolve(train_cfg["init"]), device)
    # 参考模型：把策略完整复制一份并冻结，只作为「别跑太偏」的锚点
    reference = copy.deepcopy(policy).to(device)
    reference.eval()
    for param in reference.parameters():
        param.requires_grad_(False)  # 关掉梯度，优化器不会改它

    # 读取偏好对，构建数据集与 DataLoader
    rows = read_jsonl(data_dir / cfg["data"]["dpo"])
    dataset = PreferenceDataset(tokenizer, rows)
    loader = DataLoader(
        dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        drop_last=True,
        collate_fn=lambda batch: preference_collate(batch, pad_id),
    )

    def infinite_batches():
        while True:
            yield from loader

    batch_iter = infinite_batches()
    beta = train_cfg["beta"]  # 温度系数：越大越激进地偏好好回答
    optimizer = torch.optim.AdamW(policy.parameters(), lr=train_cfg["lr"])
    print(f"[dpo] device={device} pairs={len(dataset)} beta={beta}")

    def demo(label: str) -> None:
        """训练前后各生成一次，方便肉眼对比。"""
        text = generate(
            policy,
            tokenizer,
            cfg["sample_prompt"],
            cfg["sample_tokens"],
            cfg["generate"]["temperature"],
            cfg["generate"]["top_k"],
            device,
        )
        print(f"[dpo] {label}：{cfg['sample_prompt'].strip()}{text}")

    demo("对齐前")

    # running 用来累计一段时间内的各项指标，打印后清零
    running = {"loss": 0.0, "margin": 0.0, "acc": 0.0, "n": 0}
    policy.train()

    for step in range(1, train_cfg["steps"] + 1):
        # 一个 batch 的四元组：好回答的 x/y、差回答的 x/y
        xc, yc, xr, yr = next(batch_iter)
        xc, yc, xr, yr = xc.to(device), yc.to(device), xr.to(device), yr.to(device)

        # 策略模型对好/差回答的打分（需要梯度，因为要更新策略）
        policy_lp_c = _response_logp(policy, xc, yc)
        policy_lp_r = _response_logp(policy, xr, yr)
        # 参考模型打分：不训练，用 no_grad 省掉梯度记录
        with torch.no_grad():
            ref_lp_c = _response_logp(reference, xc, yc)
            ref_lp_r = _response_logp(reference, xr, yr)

        # DPO 的核心公式：相对参考模型，策略对「好回答 vs 差回答」的偏好提升了多少
        margin = beta * ((policy_lp_c - policy_lp_r) - (ref_lp_c - ref_lp_r))
        loss = -F.logsigmoid(margin).mean()  # 负对数 sigmoid，margin 越大 loss 越小

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), train_cfg["grad_clip"])
        optimizer.step()

        running["loss"] += loss.item()
        running["margin"] += margin.mean().item()
        # 准确率：策略给好回答的概率大于差回答的比例。(a > b) 得到布尔张量，.float() 变 0/1
        running["acc"] += (policy_lp_c > policy_lp_r).float().mean().item()
        running["n"] += 1

        if step % train_cfg["eval_every"] == 0 or step == train_cfg["steps"]:
            n = max(running["n"], 1)
            print(
                f"[dpo] step {step:>4}/{train_cfg['steps']} loss={running['loss'] / n:.3f} "
                f"margin={running['margin'] / n:.3f} prefer_acc={running['acc'] / n:.2f}"
            )
            running = {"loss": 0.0, "margin": 0.0, "acc": 0.0, "n": 0}

    # 保存对齐后的策略模型
    ckpt_path = resolve(train_cfg["ckpt"])
    save_checkpoint(policy, ckpt_path, extra={"stage": "dpo", "step": train_cfg["steps"]})
    print(f"[dpo] checkpoint -> {ckpt_path}")
    demo("对齐后")
