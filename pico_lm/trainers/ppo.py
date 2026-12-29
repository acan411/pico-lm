"""阶段 4B-2：PPO 强化学习 —— 让策略模型自己生成回答，由奖励模型打分，再按分数更新它。

【和前面阶段的根本区别】
- 预训练 / SFT / DPO / RM 都是「给定数据 -> 算损失 -> 反向传播」，数据是固定的。
- PPO 的数据是策略模型「现场生成」的：生成 -> 打分 -> 更新 -> 再生成，如此循环。
  这是一条在线学习的闭环，所以代码比前面复杂一些，下面按每轮迭代的步骤逐段说明。

【一轮迭代（iter）的流程】
  1. 随机挑几个 prompt，让策略模型采样出回答（_rollout），同时记下旧对数概率和「价值估计」。
  2. 奖励模型给每条完整回答打分，作为这条轨迹的奖励。
  3. 每个回答 token 的奖励 = -kl_coef * KL(新策略 || 参考模型)，末尾 token 再额外加上 RM 奖励。
     KL 惩罚的作用：别为了让 RM 打高分而把语言能力改坏，别离 SFT 模型太远。
  4. 从后往前累加得到每个 token 的「回报 returns」；adv = returns - 价值估计，优势越大说明
     这个 token 比预期越好，应被鼓励。
  5. 用收集到的同一批数据训练几遍（epochs）：算新旧策略概率比 ratio，
     用 PPO 的裁剪目标（clip）限制「一次改动幅度」，同时回归价值损失、加一点熵奖励鼓励探索。

【数据形状约定】
- B = 本轮收集到的样本数，T = 这批样本里最长的序列长度（短的右填充 <pad>）。
- mask[i, pos] = True 表示第 i 条样本的 pos 位置是「回答 token」，是真正要优化的部分。
"""
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import resolve
from ..data.datasets import load_prompts, read_jsonl
from ..data.tokenizer import load_or_build_tokenizer
from ..models.gpt import TinyGPT
from ..models.reward import RewardModel
from .common import (
    generate,
    get_device,
    load_gpt,
    response_token_logprobs,
    save_checkpoint,
    set_seed,
)


class ActorCritic(nn.Module):
    """演员（策略） + 评论家（价值头）：共享同一个 GPT 骨干。

    - 策略头就是 GPT 自带的 lm_head，输出每个词的概率分布，用来「行动」（选下一个 token）。
    - 价值头是新加的线性层，输出一个数，估计「从当前位置往后大概能拿多少回报」，用来算优势。
    """

    def __init__(self, gpt: TinyGPT):
        super().__init__()
        self.gpt = gpt
        self.value_head = nn.Linear(gpt.config["d_model"], 1)
        nn.init.normal_(self.value_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, input_ids: torch.Tensor):
        hidden = self.gpt.hidden(input_ids)  # [B, T, d_model]
        logits = self.gpt.lm_head(hidden)  # [B, T, vocab]
        values = self.value_head(hidden).squeeze(-1)  # [B, T] 每个位置的价值估计
        return logits, values


@torch.no_grad()
def _rollout(
    ac: ActorCritic,
    tokenizer,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float,
    device: torch.device,
) -> dict:
    """从 prompt 出发，一个 token 一个 token 地采样出一条回答。

    返回值里除了生成的 token 序列，还记录：
    - old_logp：采样当时策略对每个回答 token 的对数概率（之后算 ratio 要用）；
    - values：每个回答位置的「价值估计」（之后算优势要用）。
    """
    was_training = ac.training
    ac.eval()  # 采样时不启用 dropout，保证和之后的更新可复现
    ids = list(prompt_ids)
    prompt_len = len(ids)  # 记下 prompt 长度，后面的 token 才是模型生成的回答
    max_len = ac.gpt.config["max_seq_len"]
    old_logp, values = [], []

    for _ in range(max_new_tokens):
        # 把当前已生成的整串内容作为输入（太长就截掉最前面的部分）
        cond = torch.tensor([ids[-max_len:]], dtype=torch.long, device=device)
        logits, vals = ac(cond)
        step_logits = logits[0, -1]  # 只看最后一个位置：它预测下一个 token
        # 采样用带温度的分布（更随机，方便探索）；记录对数概率用原分布，保证策略梯度无偏
        probs = F.softmax(step_logits / max(temperature, 1e-6), dim=-1)
        next_id = torch.multinomial(probs, num_samples=1).item()
        old_logp.append(F.log_softmax(step_logits, dim=-1)[next_id].item())
        values.append(vals[0, -1].item())
        ids.append(next_id)
        if next_id == tokenizer.eos_id:  # 模型主动输出结束符，停止生成
            break

    if was_training:
        ac.train()
    return {
        "ids": ids,  # prompt + 回答 的完整 token 序列
        "prompt_len": prompt_len,
        "response_len": len(ids) - prompt_len,  # 回答长度，0 表示一上来就输出了 <eos>
        "old_logp": old_logp,
        "values": values,
    }


def run(cfg: dict) -> None:
    """PPO 入口：cfg 是 load_config("rm_ppo") 得到的配置字典。"""
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    data_dir = resolve(cfg["paths"]["data_dir"])
    out_dir = resolve(cfg["paths"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_or_build_tokenizer(data_dir, out_dir / "vocab.json")
    pad_id = tokenizer.pad_id
    ppo_cfg = cfg["ppo"]  # PPO 自己的配置在 rm_ppo.yaml 的 ppo: 段
    clip_eps = ppo_cfg["clip_eps"]  # PPO 裁剪范围，典型值 0.2
    kl_coef = ppo_cfg["kl_coef"]  # KL 惩罚系数，越大越不敢偏离参考模型

    # 三个模型：
    # 1) ac：正在训练的策略（actor）+ 价值头（critic）
    # 2) ref：冻结的 SFT 参考模型，用来算 KL 惩罚
    # 3) rm：冻结的奖励模型，用来给回答打分
    ac = ActorCritic(load_gpt(resolve(ppo_cfg["init"]), device)).to(device)
    ref = load_gpt(resolve(ppo_cfg["init"]), device)
    ref.eval()
    for param in ref.parameters():
        param.requires_grad_(False)

    rm_ckpt = torch.load(resolve(ppo_cfg["rm_ckpt"]), map_location=device, weights_only=False)
    rm = RewardModel(load_gpt(resolve(ppo_cfg["init"]), device))
    rm.load_state_dict(rm_ckpt["model"])  # 把训练好的 RM 权重装进奖励模型
    rm = rm.to(device)
    rm.eval()
    for param in rm.parameters():
        param.requires_grad_(False)

    # 从偏好数据里取 prompt 列表（去重），PPO 每轮从中随机挑一些来现场生成回答
    rows = read_jsonl(data_dir / cfg["data"]["dpo"])
    prompts = load_prompts(tokenizer, rows)
    print(f"[ppo] device={device} prompts={len(prompts)} iters={ppo_cfg['iters']}")

    def demo(label: str) -> None:
        """训练前后各生成一次示例回答，方便对比。"""
        ac.eval()
        text = generate(
            ac.gpt,
            tokenizer,
            cfg["sample_prompt"],
            cfg["sample_tokens"],
            cfg["generate"]["temperature"],
            cfg["generate"]["top_k"],
            device,
        )
        print(f"[ppo] {label}：{cfg['sample_prompt'].strip()}{text}")

    demo("PPO 前")

    optimizer = torch.optim.AdamW(ac.parameters(), lr=ppo_cfg["lr"])

    for it in range(1, ppo_cfg["iters"] + 1):
        # ---------- 步骤 1：挑 prompt，采样回答 ----------
        batch_prompts = random.sample(prompts, min(ppo_cfg["prompts_per_iter"], len(prompts)))
        trajectories = []
        for prompt_ids in batch_prompts:
            traj = _rollout(
                ac, tokenizer, prompt_ids, ppo_cfg["max_new_tokens"], ppo_cfg["temperature"], device
            )
            if traj["response_len"] > 0:  # 空回答没法算损失，丢掉
                trajectories.append(traj)
        if not trajectories:
            print(f"[ppo] iter {it}: 本批没有有效回答，跳过")
            continue

        # ---------- 步骤 2：把长短不一的轨迹整理成对齐的张量 ----------
        bsz = len(trajectories)
        seq_len = max(len(t["ids"]) for t in trajectories) - 1  # 输入比完整序列少最后一个 token
        # x/y 是训练用的输入和标签；full_ids 保留完整序列给奖励模型打分
        x = torch.full((bsz, seq_len), pad_id, dtype=torch.long, device=device)
        y = torch.full((bsz, seq_len), -100, dtype=torch.long, device=device)
        full_ids = torch.full((bsz, seq_len + 1), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
        old_logp = torch.zeros((bsz, seq_len), device=device)
        old_values = torch.zeros((bsz, seq_len), device=device)
        end_positions = []  # 每条样本最后一个回答位置，用来放 RM 的终局奖励

        for i, traj in enumerate(trajectories):
            ids = traj["ids"]
            length = len(ids) - 1  # x 的长度
            full_ids[i, : length + 1] = torch.tensor(ids, device=device)
            x[i, :length] = torch.tensor(ids[:-1], device=device)
            start = traj["prompt_len"] - 1  # 这个位置预测的是回答的第一个 token
            for pos in range(start, length):
                y[i, pos] = ids[pos + 1]
                mask[i, pos] = True
            n = traj["response_len"]
            # 把这条轨迹记录的旧对数概率、旧价值，填到对应位置（位置与回答 token 一一对应）
            old_logp[i, start:start + n] = torch.tensor(traj["old_logp"], device=device)
            old_values[i, start:start + n] = torch.tensor(traj["values"], device=device)
            end_positions.append(length - 1)

        # ---------- 步骤 3~4：奖励、KL、回报、优势（都不需要梯度） ----------
        with torch.no_grad():
            rewards = rm(full_ids, pad_id)  # 每条完整回答的 RM 分数，形状 [B]
            # 参考模型的逐 token 对数概率；非回答位置是 0
            ref_logp, _ = response_token_logprobs(ref, x, y)
            # KL 的简易估计：old_logp - ref_logp（回答位置上，当前策略比参考模型多出的概率）
            kl = (old_logp - ref_logp) * mask
            token_reward = -kl_coef * kl  # 偏离参考模型越多，惩罚越大
            # 在每条样本的最后一个回答位置，加上奖励模型给的分
            row_idx = torch.arange(bsz, device=device)
            token_reward[row_idx, torch.tensor(end_positions, device=device)] += rewards
            # 从后往前累加，得到每个位置「从现在到结束」能拿到的总回报（gamma=1 的回报）
            returns = torch.flip(torch.cumsum(torch.flip(token_reward, [1]), dim=1), [1])
            # 优势 = 回报 - 价值估计：为正说明结果比预期好，该鼓励；为负说明比预期差，该抑制
            advantages = (returns - old_values) * mask
            # 对优势做标准化（减均值、除标准差），让更新幅度更稳定
            mean = advantages[mask].mean()
            std = advantages[mask].std(unbiased=False)
            advantages = (advantages - mean) / (std + 1e-8) * mask

        # ---------- 步骤 5：用这批数据训练 epochs 遍 ----------
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "approx_kl": 0.0, "epochs": 0}
        # 更新阶段保持 eval（关闭 dropout），避免新旧策略对数概率因随机失活产生偏差
        ac.eval()
        for _ in range(ppo_cfg["epochs"]):
            logits, values = ac(x)  # 用当前参数重新前向一遍
            log_probs = F.log_softmax(logits, dim=-1)
            safe_y = y.clamp(min=0)
            new_logp = log_probs.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1) * mask
            # 熵：策略分布有多随机，乘一个小的正系数鼓励探索、防止过早变死板
            entropy = -(log_probs.exp() * log_probs).sum(-1)[mask].mean()

            # ratio = 新策略概率 / 旧策略概率（取 exp 后就是两者的差在对数空间还原）
            ratio = torch.exp((new_logp - old_logp) * mask)
            # PPO 核心：把 ratio 限制在 [1-clip, 1+clip]，取「未裁剪收益」和「裁剪后收益」的较小值，
            # 这样一次更新不会把策略推得离旧策略太远
            surrogate = torch.min(
                ratio * advantages,
                torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages,
            )
            policy_loss = -surrogate[mask].mean()  # 回答位置上的平均，取负号变成最小化
            # 价值头回归目标 returns，让价值估计越来越准
            value_loss = F.mse_loss(values[mask], returns[mask])
            # 总损失 = 策略损失 + 价值损失权重 * 价值损失 - 熵奖励
            loss = policy_loss + ppo_cfg["vf_coef"] * value_loss - ppo_cfg["entropy_coef"] * entropy

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ac.parameters(), ppo_cfg["grad_clip"])
            optimizer.step()

            stats["policy_loss"] += policy_loss.item()
            stats["value_loss"] += value_loss.item()
            # 新旧策略的平均 KL，衡量这一步改动有多大（太大说明不稳定）
            stats["approx_kl"] += ((old_logp - new_logp) * mask).sum().item() / mask.sum().item()
            stats["epochs"] += 1

        epochs = max(stats["epochs"], 1)
        print(
            f"[ppo] iter {it:>3}/{ppo_cfg['iters']} reward={rewards.mean().item():.3f} "
            f"kl={kl.sum().item() / mask.sum().item():.3f} "
            f"policy_loss={stats['policy_loss'] / epochs:.3f} "
            f"value_loss={stats['value_loss'] / epochs:.3f} "
            f"approx_kl={stats['approx_kl'] / epochs:.4f}"
        )

    # 只保存策略模型（ac.gpt），价值头只为训练服务，后续生成用不到
    ckpt_path = resolve(ppo_cfg["ckpt"])
    save_checkpoint(ac.gpt, ckpt_path, extra={"stage": "ppo", "iters": ppo_cfg["iters"]})
    print(f"[ppo] checkpoint -> {ckpt_path}")
    demo("PPO 后")
