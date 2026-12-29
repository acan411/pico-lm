"""对话模板模块：统一「问题 -> 提示词」的拼接格式，评测和服务都调用这里。

【为什么需要单独一个文件】
SFT 训练时我们用的是这种格式：
    问：你是谁？
    答：我是豆豆，一个喜欢学习的小机器人。
真正推理时，模型只看到「问：...\\n答：」这段提示，然后一个字一个字往下续写回答。
如果评测脚本或服务端自己换了格式（比如少了「问：」「答：」、换了冒号），
模型没见过这种输入，回答就会明显变差——这就是常说的「训练与推理模板不一致」。

所以把模板集中在这里，eval.py（评测）和 serve.py（本地服务）都调 build_prompt，
保证和 SFT 数据一模一样。
"""


def build_prompt(question: str, history: list[tuple[str, str]] | None = None) -> str:
    """把历史对话和当前问题拼成模型认识的提示词。

    参数：
    - question：用户这次问的问题（纯文本，不要自己带「问：」「答：」）。
    - history：可选的历史轮次列表，每个元素是 (之前的问题, 之前的回答)。
      不传或传 None 就当成单轮问答。

    返回示例（有一轮历史时）：
        问：你是谁？
        答：我是豆豆。
        问：你喜欢什么？
        答：
    """
    parts: list[str] = []

    # `history or []`：history 是 None 时用空列表代替，避免遍历 None 报错
    for prev_question, prev_answer in history or []:
        # 历史轮次完整保留「问题 + 回答」，所以末尾有换行
        parts.append(f"问：{prev_question}\n答：{prev_answer}\n")

    # 当前问题只给到「答：」，后面的内容交给模型自己续写
    parts.append(f"问：{question}\n答：")
    return "".join(parts)


def trim_history(
    history: list[tuple[str, str]],
    question: str,
    tokenizer,
    budget_tokens: int,
) -> list[tuple[str, str]]:
    """历史太长时，从最旧的一轮开始丢弃，直到整个提示词的 token 数不超过预算。

    模型一次能看的长度是有限的（本项目的 max_seq_len 只有 64 个字符），
    把历史全塞进去只会被截断或者挤掉当前问题，所以要主动裁剪。

    参数 tokenizer 需要提供 .encode(text) -> list[int] 方法，用来数 token 个数。
    """
    kept = list(history)  # 复制一份，避免直接改掉调用方传进来的列表

    # 当还有历史可丢、且拼出来的提示词仍然超预算时，丢掉最早的一轮（下标 0）
    while kept and len(tokenizer.encode(build_prompt(question, kept))) > budget_tokens:
        kept.pop(0)

    return kept
