"""入口：加载某个阶段的 checkpoint，用指定问题生成回答。

【用法示例】
    uv run python -m pico_lm.scripts.generate --ckpt outputs/dpo.pt --prompt "问：你是谁？\\n答："

【命令行参数怎么来的】
    argparse 是 Python 自带的命令行解析库。add_argument("--ckpt", ...) 表示
    运行时可以写 `--ckpt outputs/dpo.pt` 来覆盖默认值，解析结果放在 args 对象里。
"""
import argparse

from ..config import load_config, resolve
from ..data.tokenizer import CharTokenizer
from ..trainers.common import generate, get_device, load_gpt


def main() -> None:
    parser = argparse.ArgumentParser(description="pico-lm 生成脚本")
    parser.add_argument("--ckpt", default="outputs/dpo.pt", help="checkpoint 路径")
    parser.add_argument("--prompt", default="问：你是谁？\n答：", help="提示词")
    parser.add_argument("--max-new-tokens", type=int, default=40, help="最多生成多少个 token")
    parser.add_argument("--temperature", type=float, default=0.8, help="采样温度，越小越保守")
    args = parser.parse_args()

    # 借 pretrain 阶段配置读出共享项 device 和 generate.top_k（base.yaml 里的内容）
    cfg = load_config("pretrain")
    device = get_device(cfg["device"])
    # 加载词表（必须和训练时同一份）和模型权重
    tokenizer = CharTokenizer.load(resolve(cfg["paths"]["out_dir"]) / "vocab.json")
    model = load_gpt(resolve(args.ckpt), device)
    model.eval()
    text = generate(
        model,
        tokenizer,
        args.prompt,
        args.max_new_tokens,
        args.temperature,
        cfg["generate"]["top_k"],
        device,
    )
    print(args.prompt.strip() + text)


if __name__ == "__main__":
    main()
