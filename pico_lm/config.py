"""配置加载模块：把 configs/ 下的 YAML 文件读成 Python 字典。

【这个文件做什么】
- 每个训练阶段（pretrain / sft / dpo / rm_ppo）运行前，都会调用这里的 load_config("阶段名")。
- load_config 会把「共享配置 base.yaml」和「该阶段自己的 yaml」合并成一个字典（dict），
  之后训练代码只需要查字典，比如 cfg["train"]["steps"] 就是训练步数。

【为什么要拆成 base + 阶段】
- base.yaml 放所有阶段都一样的设置（随机种子、设备、模型大小、对齐开关等）。
- 每个阶段 yaml 只放自己的设置（比如 sft 的 batch_size、dpo 的 beta）。
- 我们故意禁止阶段 yaml 出现和 base 同名的顶层键，防止某个阶段偷偷改掉全局设置，
  这就是「配置隔离」：出问题时只可能是对应阶段文件的事。

【Python 小知识】
- `from pathlib import Path`：Path 是 Python 自带的路径工具，比拼字符串更安全。
- 文件开头三引号包裹的内容是文档字符串（docstring），用来说明文件或函数的用途。
- 字典用 `cfg["key"]` 取值，嵌套字典就连续取：`cfg["paths"]["data_dir"]`。
"""
from pathlib import Path
from typing import Any

import yaml  # PyYAML 库，用来解析 .yaml 文本

# `__file__` 是当前这个 .py 文件本身的路径。
# `.resolve()` 变成绝对路径，`.parent` 取上一级目录（pico_lm/），再上一级就是项目根目录。
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"

# 合法的对齐方式。写成元组（tuple）表示不可修改的列表，用来做校验。
VALID_ALIGNS = ("dpo", "rm_ppo")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归合并两个字典：override 里有相同键就覆盖，嵌套字典则逐层合并。

    例子：
        _deep_merge({"a": {"x": 1, "y": 2}}, {"a": {"y": 9}})
        结果是 {"a": {"x": 1, "y": 9}}
    函数名前面的下划线 `_` 是 Python 惯例，表示「这个函数只在本文件内部使用」。
    """
    merged = dict(base)  # 先复制一份 base，避免把原字典改掉
    for key, value in override.items():
        # 两边同一个 key 都是字典 -> 递归进去逐层合并；否则直接覆盖
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(stage: str) -> dict[str, Any]:
    """读取 base.yaml 和 <stage>.yaml，返回合并后的配置字典。

    参数 stage 例如 "pretrain"、"sft"、"dpo"、"rm_ppo"。
    """
    # read_text 一次性读取文件全部内容，encoding="utf-8" 保证中文不乱码；
    # yaml.safe_load 把 YAML 文本解析成 Python 字典，空文件会得到 None，所以后面用 `or {}` 兜底。
    base = yaml.safe_load((CONFIG_DIR / "base.yaml").read_text(encoding="utf-8")) or {}
    stage_path = CONFIG_DIR / f"{stage}.yaml"
    stage_cfg = yaml.safe_load(stage_path.read_text(encoding="utf-8")) or {}

    # 配置隔离校验：阶段文件和 base 的顶层键如果重名，直接抛异常报错，不让它悄悄覆盖。
    conflicts = sorted(set(base) & set(stage_cfg))  # set 求交集，sorted 让报错信息顺序稳定
    if conflicts:
        raise ValueError(
            f"配置隔离被破坏：{stage}.yaml 与 base.yaml 顶层键重名 {conflicts}，请改名或移入 base.yaml"
        )

    cfg = _deep_merge(base, stage_cfg)
    cfg["stage"] = stage  # 顺手记录当前阶段名，方便日志里打印
    return cfg


def resolve(path: str | Path) -> Path:
    """把配置里的相对路径（如 outputs/pretrain.pt）转成绝对路径。

    这样无论你在哪个目录执行命令，文件都会落在项目根目录下面，不会找错地方。
    """
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p
