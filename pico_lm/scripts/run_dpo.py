"""入口：只跑 DPO 对齐阶段。用法：uv run python -m pico_lm.scripts.run_dpo

注意：前提是 outputs/sft.pt 已经存在（先跑过 SFT）。
"""
from ..config import load_config
from ..trainers import dpo


def main() -> None:
    dpo.run(load_config("dpo"))


if __name__ == "__main__":
    main()
