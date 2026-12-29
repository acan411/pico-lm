"""总入口：按顺序跑完整流程（预训练 -> SFT -> 对齐），对齐方式由 base.yaml 的 align 决定。

【怎么运行】
    在项目根目录执行：
        uv run python -m pico_lm.scripts.run_all

【`-m` 表示什么】
    `python -m 包.模块` 会把这个模块文件当成程序入口运行，相当于自动执行文件里的 main()。
    `pico_lm.scripts.run_all` 对应文件 pico_lm/scripts/run_all.py。

【读完这个文件可以往哪看】
    每个阶段都是一行 xxx.run(load_config("阶段名"))，
    想知道具体怎么训练，就去 trainers/pretrain.py、sft.py、dpo.py、rm.py、ppo.py。
"""
from ..config import VALID_ALIGNS, load_config
from ..trainers import dpo, pretrain, sft


def main() -> None:
    # 对齐方式开关在共享配置 base.yaml 里；这里借加载 pretrain 顺便把它读出来。
    align = load_config("pretrain")["align"]
    if align not in VALID_ALIGNS:
        raise ValueError(f"align 只能是 {VALID_ALIGNS}，当前为 {align!r}")

    print("========== 1/3 预训练 ==========")
    pretrain.run(load_config("pretrain"))

    print("\n========== 2/3 有监督微调 ==========")
    sft.run(load_config("sft"))

    # 根据开关选择对齐路线：默认 DPO；改成 rm_ppo 才会训练奖励模型 + PPO。
    if align == "rm_ppo":
        # 延迟导入：只有真的走这条路线时才导入，避免没用到时也加载相关模块
        from ..trainers import ppo, rm

        cfg = load_config("rm_ppo")
        print("\n========== 3/3 对齐：RM + PPO ==========")
        rm.run(cfg)
        ppo.run(cfg)
    else:
        print("\n========== 3/3 对齐：DPO ==========")
        dpo.run(load_config("dpo"))

    print(f"\n全部完成（align={align}），产物在 outputs/ 目录。")


# 这是 Python 的标准入口写法：只有直接运行本文件时条件才成立，被别的模块 import 时不会自动执行。
if __name__ == "__main__":
    main()
