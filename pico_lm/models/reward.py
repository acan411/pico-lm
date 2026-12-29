"""奖励模型模块：给一段「prompt + 回答」打一个分数，分数越高代表回答越好。

【它在 RM + PPO 路线里的位置】
- 先训练它：喂入偏好对 (chosen, rejected)，要求 chosen 的分数 > rejected 的分数。
- PPO 阶段用它当「裁判」：策略模型生成回答后，由它打分作为奖励，指导策略往高分方向更新。

【结构】
- backbone：复制一份 SFT 模型的 TinyGPT 骨干（已经懂一点语言）。
- head：一个线性层，把每个位置的隐藏向量 [d_model] 压成 1 个数字（分数）。
- 整句话的分数取「最后一个非 pad token」位置上的分数，因为因果模型在该位置看到了整段内容。
"""
import copy

import torch
import torch.nn as nn

from .gpt import TinyGPT


class RewardModel(nn.Module):
    def __init__(self, backbone: TinyGPT):
        super().__init__()
        # deepcopy：完整复制一份骨干（包括权重），这样训练奖励模型不会改到原来的 SFT 模型
        self.backbone = copy.deepcopy(backbone)
        d_model = self.backbone.config["d_model"]
        self.head = nn.Linear(d_model, 1)  # 输入 d_model 维，输出 1 个分数
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head.bias)
        # 保存 config 便于和 GPT 一样用公共的 save_checkpoint 保存/重建
        self.config = dict(self.backbone.config)

    def forward(self, input_ids: torch.Tensor, pad_id: int) -> torch.Tensor:
        """输入 [b, t] 的 token 序列，返回 [b] 的整句奖励分数。"""
        hidden = self.backbone.hidden(input_ids)  # [b, t, d_model]
        scores = self.head(hidden).squeeze(-1)  # [b, t, 1] -> squeeze 去掉最后一维 -> [b, t]
        # 哪些位置不是 <pad>：ne 是 "not equal" 的意思，返回布尔张量，.long() 转成 0/1
        mask = input_ids.ne(pad_id).long()
        # 每行 1 的个数 - 1，就是最后一个真实 token 的下标（因为右侧填充）
        last_idx = (mask.sum(dim=1) - 1).clamp(min=0)  # clamp 防止全 pad 时出现负数
        # gather：按 last_idx 把每行对应位置的分数取出来，结果 [b, 1]，再 squeeze 成 [b]
        return scores.gather(1, last_idx.unsqueeze(1)).squeeze(1)
