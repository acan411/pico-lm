"""入口：只跑有监督微调（SFT）阶段。用法：uv run python -m pico_lm.scripts.run_sft

注意：前提是 outputs/pretrain.pt 和 outputs/vocab.json 已经存在（先跑过预训练）。
"""
from ..config import load_config
from ..trainers import sft


def main() -> None:
    sft.run(load_config("sft"))


if __name__ == "__main__":
    main()
