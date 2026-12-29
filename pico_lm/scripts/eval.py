"""入口：评测脚本 —— 用一套固定问题检查模型到底「能不能用」。

【为什么需要评测】
- 训练日志里的 loss 只说明模型和训练数据拟合得好不好，不等于它会答题。
- 评测集是固定的一组问题（data/eval.jsonl），每道题写明「回答里出现哪些关键词就算过」。
- 每次训练完跑一遍，对比通过率，才知道改动是变好还是变坏。

【怎么运行】
    uv run python -m pico_lm.scripts.eval
    uv run python -m pico_lm.scripts.eval --ckpt outputs/sft.pt   # 对比不同阶段的模型

【评测数据的字段】
    {"id": "identity", "question": "你是谁？", "expect_any": ["豆豆"]}
    - question：问模型的问题（会套上统一的对话模板再喂给模型）。
    - expect_any：期望回答里出现的任意一个关键词就判为 PASS（规则评测，简单可复现）。

【注意】
    评测时用「贪心解码」（top_k=1，每步只选概率最高的词），保证同一个模型每次结果一样。
"""
import argparse

from ..chat import build_prompt
from ..config import load_config, resolve
from ..data.datasets import read_jsonl
from ..data.tokenizer import CharTokenizer
from ..trainers.common import generate, get_device, load_gpt


def main() -> None:
    # ---------- 1. 解析命令行参数 ----------
    parser = argparse.ArgumentParser(description="pico-lm 固定评测集评测脚本")
    parser.add_argument("--ckpt", default="outputs/dpo.pt", help="要评测的 checkpoint 路径")
    parser.add_argument("--data", default="data/eval.jsonl", help="评测集文件路径")
    parser.add_argument("--max-new-tokens", type=int, default=40, help="每道题最多生成多少 token")
    args = parser.parse_args()

    # ---------- 2. 准备设备、词表、模型（和 generate.py 的做法一样） ----------
    # 借 pretrain 配置读取 base.yaml 里的共享项：device、paths
    cfg = load_config("pretrain")
    device = get_device(cfg["device"])
    tokenizer = CharTokenizer.load(resolve(cfg["paths"]["out_dir"]) / "vocab.json")
    model = load_gpt(resolve(args.ckpt), device)
    model.eval()  # 评测模式：关闭 dropout

    # ---------- 3. 逐题评测 ----------
    cases = read_jsonl(resolve(args.data))  # jsonl 每行一个 JSON 对象，就是一道评测题
    passed = 0

    for case in cases:
        # 用统一模板拼提示词，保证和 SFT 训练格式完全一致
        prompt = build_prompt(case["question"])
        # temperature=1.0 且 top_k=1：每步只取概率最高的 token，结果确定、可复现
        answer = generate(
            model,
            tokenizer,
            prompt,
            args.max_new_tokens,
            temperature=1.0,
            top_k=1,
            device=device,
        )
        # 只要回答里出现 expect_any 列表里的任意一个关键词，就算这道题通过
        ok = any(keyword in answer for keyword in case["expect_any"])
        if ok:
            passed += 1
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {case.get('id', ''):<16} {case['question']} -> {answer}")

    # ---------- 4. 汇总通过率 ----------
    total = max(len(cases), 1)  # 防止评测集为空时除以 0
    print(f"\n评测完成：{passed}/{len(cases)} 通过（通过率 {passed / total:.1%}），模型：{args.ckpt}")


if __name__ == "__main__":
    main()
