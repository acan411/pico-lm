"""入口：RM + PPO 对齐（受 configs/base.yaml 的 align 开关控制）。

【怎么运行】
    uv run python -m pico_lm.scripts.run_rm_ppo

【开关行为】
    - align: dpo（默认）时：只打印 [skip] 提示然后退出，不训练任何东西。
    - align: rm_ppo 时：先训练奖励模型（rm.py），再跑 PPO 强化学习（ppo.py）。
    两个 trainer 都依赖 outputs/sft.pt，所以要先有 SFT 的产物。
"""
from ..config import load_config


def main() -> None:
    cfg = load_config("rm_ppo")
    align = cfg.get("align")  # 用 .get 取，取不到返回 None
    if align != "rm_ppo":
        print(
            f"[skip] 当前 align={align}，已跳过 RM + PPO；"
            "如需生效，把 configs/base.yaml 中的 align 改为 rm_ppo 后重跑。"
        )
        return  # 开关没开就直接结束，不继续往下执行

    # 开关打开时才导入训练模块并执行：先奖励模型，再 PPO
    from ..trainers import ppo, rm

    rm.run(cfg)
    ppo.run(cfg)


if __name__ == "__main__":
    main()
