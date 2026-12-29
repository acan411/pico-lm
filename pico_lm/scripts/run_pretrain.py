"""入口：只跑预训练阶段。用法：uv run python -m pico_lm.scripts.run_pretrain

脚本层很薄：只做「读配置 -> 调用对应 trainer」两件事，训练逻辑都在 trainers/pretrain.py 里。
"""
from ..config import load_config
from ..trainers import pretrain


def main() -> None:
    # load_config("pretrain") 会读取 configs/base.yaml + configs/pretrain.yaml 并合并
    pretrain.run(load_config("pretrain"))


if __name__ == "__main__":
    main()
