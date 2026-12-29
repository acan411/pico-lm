"""分词器模块：把中文句子变成一串整数编号，生成时再变回文字。

【为什么需要它】
- 模型只会算数字，不认识汉字。所以先把每个「字」映射成一个整数 id，这叫「词表」。
- 本项目是「字符级」分词：一个汉字（或标点、换行）就是一个 token，最简单直观。
- 词表由内置数据里的所有字汇总得到，第一次构建后会存到 outputs/vocab.json，
  后面 SFT / DPO / RM / PPO 阶段都加载同一份词表，保证 id 对应关系一致。

【4 个特殊 token】
- <pad>：填充符。一个 batch 里句子长短不一，短句补 <pad> 凑齐长度，计算损失时要忽略它。
- <bos>：句子开始符（本项目基本没用到，先占位）。
- <eos>：句子结束符。模型学到之后，生成时一旦输出 <eos> 就表示回答说完了。
- <unk>：未知字符。遇到词表外的新字时用它代替，避免程序崩溃。
"""
import json
from pathlib import Path

# 特殊符号常量，统一在这里定义，代码里不要再手写字符串
PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = (PAD, BOS, EOS, UNK)


class CharTokenizer:
    """字符级分词器：负责 encode（文字 -> id 列表）和 decode（id 列表 -> 文字）。"""

    def __init__(self, chars: list[str]):
        # itos = "id to string"：下标是 id，值是字符。前 4 个固定是特殊 token，后面是所有普通字符。
        self.itos = list(SPECIALS) + list(chars)
        # stoi = "string to id"：反过来，字符 -> id，查表用。字典推导式写法。
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}

    # `@property` 让方法可以像属性一样访问，例如 tokenizer.vocab_size，不用加括号。
    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD]

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS]

    @property
    def eos_id(self) -> int:
        return self.stoi[EOS]

    @property
    def unk_id(self) -> int:
        return self.stoi[UNK]

    def encode(self, text: str) -> list[int]:
        """文字 -> id 列表。逐字查表，查不到就用 <unk> 的 id。"""
        # `for ch in text` 会逐个字符遍历（中文一个字就是一个字符）。
        # dict.get(key, 默认值)：查不到时不报错，返回默认值。
        return [self.stoi.get(ch, self.unk_id) for ch in text]

    def decode(self, ids: list[int]) -> str:
        """id 列表 -> 文字。特殊 token（如 <eos>）不还原成文字，直接跳过。"""
        special_ids = {self.pad_id, self.bos_id, self.eos_id, self.unk_id}
        # 列表推导式 + join：把查到的字符拼成一个字符串
        return "".join(self.itos[i] for i in ids if i not in special_ids)

    def save(self, path: str | Path) -> None:
        """把词表存成 JSON 文件（一整个 id->字符 的列表，按顺序保存）。"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)  # 确保目录存在
        # ensure_ascii=False 让中文原样写入，而不是变成 \uXXXX 转义
        Path(path).write_text(json.dumps(self.itos, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        """从 JSON 文件恢复词表。

        `@classmethod` 表示这个方法属于「类」而不是某个实例，调用方式：CharTokenizer.load(...)。
        文件里前 4 个是特殊 token，[len(SPECIALS):] 是切片语法，取第 4 个之后的全部元素。
        """
        itos = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(itos[len(SPECIALS):])

    @classmethod
    def from_texts(cls, texts: list[str]) -> "CharTokenizer":
        """从一批文本里收集所有出现过的字符，去重、排序后构建词表。"""
        # 集合推导式 `{...}` 自动去重；sorted 排序保证每次构建结果完全一致。
        chars = sorted({ch for text in texts for ch in text if ch not in SPECIALS})
        return cls(chars)


def _collect_texts(data_dir: Path) -> list[str]:
    """把内置数据（语料、SFT 问答、DPO 偏好对）里所有文字收集起来，用于构建词表。"""
    texts = [(data_dir / "corpus.txt").read_text(encoding="utf-8")]
    for name in ("sft.jsonl", "dpo.jsonl"):
        path = data_dir / name
        if not path.exists():  # 某个文件不存在就跳过，不报错
            continue
        # jsonl 格式：一行一个 JSON 对象。splitlines() 按行切分。
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():  # 空行跳过
                continue
            row = json.loads(line)  # 每个 row 是形如 {"prompt": ..., "response": ...} 的字典
            # row.values() 取出所有字段值；isinstance(v, str) 只保留字符串字段
            texts.extend(v for v in row.values() if isinstance(v, str))
    return texts


def load_or_build_tokenizer(data_dir: Path, vocab_path: Path) -> CharTokenizer:
    """词表文件存在就直接加载，不存在才从内置数据构建并保存。"""
    if vocab_path.exists():
        return CharTokenizer.load(vocab_path)
    tokenizer = CharTokenizer.from_texts(_collect_texts(data_dir))
    tokenizer.save(vocab_path)
    return tokenizer
