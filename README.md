# pico-lm

极简 LLM 训练全流程教学项目：**数据准备 → 预训练 → 有监督微调(SFT) → 对齐(DPO / RM+PPO) → 评测 → 本地对话服务**。
纯 PyTorch、字符级分词、微型 GPT（约 4.5 万参数），CPU 上几分钟跑完，自动检测并优先使用 CUDA。

## 程序怎么走（先看大概，再看细节）

### 先看大概：整个训练流程 5 步

```mermaid
flowchart LR
    A["准备语料与词表"] --> B["1. 预训练：学语言规律"]
    B --> C["2. SFT：学按格式答题"]
    C --> D["3. 对齐：学偏好（DPO 或 RM+PPO）"]
    D --> E["4. 评测：固定题看通过率"]
    E --> F["5. 对话服务：命令行或网页聊天"]
```

### 再看细节：总入口 run_all 三步走

```mermaid
flowchart TD
    A["uv run python -m pico_lm.scripts.run_all"] --> B["load_config：合并 base.yaml + 当前阶段 yaml"]
    B --> C["1/3 预训练：pretrain.run"]
    C --> C1["产出 outputs/vocab.json、outputs/pretrain.pt"]
    C1 --> D["2/3 有监督微调：sft.run（加载 pretrain.pt）"]
    D --> D1["产出 outputs/sft.pt"]
    D1 --> E{"base.yaml 的 align"}
    E -- "dpo（默认）" --> F["3/3 对齐：dpo.run（加载 sft.pt）"]
    F --> F1["产出 outputs/dpo.pt"]
    E -- "rm_ppo" --> G["3/3-1 训练奖励模型：rm.run（加载 sft.pt）"]
    G --> G1["产出 outputs/rm.pt"]
    G1 --> H["3/3-2 PPO 强化学习：ppo.run（加载 sft.pt 和 rm.pt）"]
    H --> H1["产出 outputs/ppo.pt"]
```

### 先看大概：训练一步其实就 4 件事

```mermaid
flowchart LR
    A["1. 看一批题（取数据）"] --> B["2. 猜答案，算差多少（前向得到 loss）"]
    B --> C["3. 算出每个参数该往哪改（反向传播）"]
    C --> D["4. 改一点参数（更新）"]
    D --> A
```

### 再看细节：预训练循环的 6 个动作

```mermaid
flowchart TD
    P1["1. 准备词表与语料：corpus.txt 编码成 token id"] --> P2["2. 按 block_size 切块，随机留 10% 做验证集"]
    P2 --> P3["3. 搭建 TinyGPT（约 4.5 万参数）"]
    P3 --> P4["4. 建优化器 AdamW，准备无限循环的 batch 迭代器"]
    P4 --> L1["① 取一个小批数据：x 是输入，y 是正确答案"]
    L1 --> L2["② 前向：model(x, y) 预测下一个字并和答案比对，得到 loss"]
    L2 --> L3["③ 清空上一次梯度：optimizer.zero_grad"]
    L3 --> L4["④ 反向传播：loss.backward 算出每个参数该往哪改"]
    L4 --> L5["⑤ 梯度裁剪：clip_grad_norm_ 防止一步改太猛"]
    L5 --> L6["⑥ 更新参数：optimizer.step（学习发生在这里）"]
    L6 --> Q1{"到 eval_every 步或最后一步？"}
    Q1 -- "是" --> EV["在验证集算 val_loss 与 ppl，打印日志"]
    Q1 -- "否" --> Q2{"还有训练步数？"}
    EV --> Q2
    Q2 -- "是" --> L1
    Q2 -- "否" --> SV["保存 outputs/pretrain.pt"]
    SV --> GEN["用示例提示词续写一段，肉眼检查效果"]
```

### SFT：只学回答部分

```mermaid
flowchart TD
    S1["加载 outputs/pretrain.pt 与同一份 vocab.json"] --> S2["读 data/sft.jsonl，prompt 位置标签设为 -100（不算损失）"]
    S2 --> S3["训练循环 500 步：取 batch → 前向 → 清梯度 → 反向 → 裁剪 → 更新"]
    S3 --> S4["保存 outputs/sft.pt"]
    S4 --> S5["用示例问题生成回答，检查是否学会按格式作答"]
```

### DPO：好回答概率要高于差回答

```mermaid
flowchart TD
    D1["加载 outputs/sft.pt；复制一份冻结为参考模型 reference"] --> D2["读 data/dpo.jsonl：prompt / chosen / rejected"]
    D2 --> D3["每步取一个 batch：好回答 (xc,yc) 与差回答 (xr,yr)"]
    D3 --> D4["策略模型算好/差回答的对数概率 policy_lp_c、policy_lp_r"]
    D4 --> D5["参考模型（不训练）算 ref_lp_c、ref_lp_r"]
    D5 --> D6["margin = beta × [(策略好-差) - (参考好-差)]，loss = -logsigmoid(margin)"]
    D6 --> D7["清梯度 → 反向传播 → 梯度裁剪 → 只更新策略模型"]
    D7 --> Q{"跑完 80 步？"}
    Q -- "否" --> D3
    Q -- "是" --> D8["保存 outputs/dpo.pt，打印对齐前后示例"]
```

### RM + PPO（align 改为 rm_ppo 才走）

```mermaid
flowchart TD
    R1["RM：以 outputs/sft.pt 为骨干，外加打分头 RewardModel"] --> R2["读偏好对，每步取 chosen / rejected 整句"]
    R2 --> R3["分别打分 r_chosen、r_rejected；loss = -logsigmoid(r_chosen - r_rejected)"]
    R3 --> R4["反向更新 60 步，保存 outputs/rm.pt"]
    R4 --> P0["PPO：准备三模型——可训练的策略+价值头 ac、冻结参考 ref、冻结奖励模型 rm"]
    P0 --> P1["步骤1：随机挑 prompt，逐 token 采样回答，记下 old_logp 与 values"]
    P1 --> P2["步骤2：把长短不一的轨迹对齐成张量 x / y / full_ids / mask"]
    P2 --> P3["步骤3：奖励模型给每条完整回答打分 rewards"]
    P3 --> P4["步骤4：逐 token 奖励 = -kl_coef × KL；最后一个回答位置再加 rewards"]
    P4 --> P5["步骤5：从后往前累加得 returns，优势 advantages = returns - old_values 并标准化"]
    P5 --> P6["步骤6：同一批数据训练 epochs 遍：ratio 裁剪的 PPO 损失 + 价值损失 - 熵奖励，反向更新 ac"]
    P6 --> Q{"跑完 iters 轮？"}
    Q -- "否" --> P1
    Q -- "是" --> P7["保存 outputs/ppo.pt（只存策略模型 ac.gpt）"]
```

### 训练完之后：评测 / 生成 / 本地服务

```mermaid
flowchart LR
    E1["eval.py：读 data/eval.jsonl → build_prompt → 贪心生成 top_k=1 → 关键词 expect_any 判 PASS/FAIL"] --> E2["打印通过率"]
    G1["generate.py：加载 vocab.json + ckpt → 生成文本"]
    S1["serve.py：ChatSession.ask → 空/超长/敏感词过滤 → trim_history + build_prompt → generate → 记入历史"] --> S2["CLI 对话或 HTTP /api/chat"]
```

## 目录结构与分层

```
pico-lm/
├── configs/                 # 配置：base 共享项 + 各阶段独立配置
│   ├── base.yaml            #   seed / device / align / paths / model / generate（只读共享）
│   ├── pretrain.yaml        #   预训练阶段
│   ├── sft.yaml             #   有监督微调阶段
│   ├── dpo.yaml             #   DPO 对齐阶段
│   └── rm_ppo.yaml          #   RM + PPO 对齐阶段
├── data/                    # 内置微型语料
│   ├── corpus.txt           #   预训练语料（小镇机器人豆豆的故事）
│   ├── sft.jsonl            #   指令-回答对（47 条，含拒答/不确定/安全边界样本）
│   ├── dpo.jsonl            #   偏好对 chosen / rejected（24 组）
│   └── eval.jsonl           #   固定评测集（16 题，每题给判定关键词）
├── pico_lm/
│   ├── config.py            # 配置加载：base 与阶段隔离校验
│   ├── chat.py              # 对话模板：统一「问题 -> 提示词」拼接与历史裁剪
│   ├── data/                # 数据层：分词器、各阶段 Dataset 与 collate
│   │   ├── tokenizer.py
│   │   └── datasets.py
│   ├── models/              # 模型层
│   │   ├── gpt.py           #   TinyGPT（所有阶段共用骨干）
│   │   └── reward.py        #   RewardModel（骨干 + 标量打分头）
│   ├── trainers/            # 训练层：每个阶段一个模块
│   │   ├── common.py        #   seed / device / checkpoint / 生成等公共工具
│   │   ├── pretrain.py
│   │   ├── sft.py
│   │   ├── dpo.py
│   │   ├── rm.py
│   │   └── ppo.py
│   └── scripts/             # 入口层：薄封装，只负责读配置并调用 trainers
│       ├── run_pretrain.py
│       ├── run_sft.py
│       ├── run_dpo.py
│       ├── run_rm_ppo.py
│       ├── run_all.py
│       ├── generate.py
│       ├── eval.py          #   固定评测集评测脚本
│       └── serve.py         #   本地服务：CLI 对话 / HTTP 接口 + 网页聊天框
└── outputs/                 # 运行产物（已 gitignore）：词表、各阶段 checkpoint
```

依赖方向严格单向：`scripts → trainers → models / data → config`，模型与数据互不反向依赖。

## 新手阅读路线（不知道从哪看时按这个顺序）

每个文件开头都有一段中文说明，讲清「这个文件负责什么、谁调用它」，建议顺序：

1. `configs/base.yaml` —— 先知道有哪些可调参数（模型大小、步数、`align` 开关）。
2. `pico_lm/scripts/run_all.py` —— 看程序入口：整个流程就是依次调用 `pretrain.run` → `sft.run` → `dpo.run`（或 `rm.run` + `ppo.run`）。
3. `pico_lm/config.py` —— 搞懂配置怎么从 yaml 变成字典，以及「配置隔离」在哪校验。
4. `pico_lm/data/tokenizer.py` —— 文字如何变成数字 id，模型才看得懂。
5. `pico_lm/data/datasets.py` —— 数据如何被切成 (x, y)；重点看 `-100` 的含义：哪些位置不算损失。
6. `pico_lm/models/gpt.py` —— 模型长什么样：词嵌入 → Block（注意力+前馈）→ 输出每个词的打分。
7. `pico_lm/trainers/common.py` —— 公共零件：设备选择、checkpoint 存取、logp 计算、`generate` 生成。
8. `pico_lm/trainers/pretrain.py` —— 第一个完整训练循环，**重点看 `run()` 里的 6 步**（取数据→前向→清梯度→反向→裁剪→更新）。
9. `pico_lm/trainers/sft.py` → `dpo.py` → `rm.py` → `ppo.py` —— 循环骨架相同，只看每阶段「损失怎么算、数据从哪来」的差异即可。
10. `pico_lm/scripts/generate.py` —— 训练完之后怎么加载模型、加载词表并生成回答。
11. `pico_lm/chat.py` → `scripts/eval.py` → `scripts/serve.py` —— 对话模板如何统一、固定评测集怎么判分、本地服务如何把模型包成 CLI 和 HTTP 接口。

一句话记法：**脚本入口找 `scripts/`，怎么训找 `trainers/`，模型结构找 `models/`，数据转换找 `data/`。**

## 配置隔离约定

- `configs/base.yaml` 只放共享项；各阶段 yaml **不允许**出现与 base 同名的顶层键，否则加载时直接报错，避免误覆盖。
- 加载某阶段配置时只合并 `base + 该阶段文件`，读不到其他阶段的配置。
- 对齐方式由 `base.yaml` 的 `align` 开关统一控制：`dpo`（默认）或 `rm_ppo`。

## 快速开始（uv）

```bash
cd D:\WorkSpace\ai-learn\repo\pico-lm
uv sync                                  # 创建 .venv 并安装 torch / numpy / pyyaml
uv run python -m pico_lm.scripts.run_all # 一键：预训练 → SFT → 对齐(按 align 开关)
```

也可以分阶段运行：

```bash
uv run python -m pico_lm.scripts.run_pretrain
uv run python -m pico_lm.scripts.run_sft
uv run python -m pico_lm.scripts.run_dpo
uv run python -m pico_lm.scripts.run_rm_ppo
uv run python -m pico_lm.scripts.generate --ckpt outputs/dpo.pt --prompt "问：你是谁？\n答："
```

### 切换到 RM + PPO

编辑 `configs/base.yaml`：

```yaml
align: rm_ppo
```

再执行 `uv run python -m pico_lm.scripts.run_all`（或单独 `run_rm_ppo`）。
当 `align: dpo` 时运行 `run_rm_ppo` 会打印 `[skip]` 提示并直接退出，不会偷偷训练。

### 评测（判断模型能不能用）

```bash
uv run python -m pico_lm.scripts.eval                          # 默认评测 outputs/dpo.pt
uv run python -m pico_lm.scripts.eval --ckpt outputs/sft.pt     # 对比 SFT 阶段
```

- 评测集在 `data/eval.jsonl`，每题写明判定关键词 `expect_any`，回答里出现任意一个即 PASS。
- 评测用贪心解码（`top_k=1`）保证结果可复现；输出每题 PASS/FAIL 与总通过率。

### 本地对话服务

```bash
# 方式一：终端里直接聊（exit 退出，clear 清空历史）
uv run python -m pico_lm.scripts.serve

# 方式二：本地 HTTP 接口 + 自带网页聊天框
uv run python -m pico_lm.scripts.serve --mode http --port 8000
# 浏览器打开 http://127.0.0.1:8000
# 或用接口：POST /api/chat  {"question": "你是谁？"}  ->  {"answer": "..."}
```

- 服务端通过 `pico_lm/chat.py` 拼提示词，和 SFT 训练格式保持一致；支持多轮历史（超长自动丢最早轮次）。
- 入口过滤：空问题、超长问题、示例级敏感词黑名单会直接拒答，不调用模型。

## 各阶段在做什么

| 阶段 | 数据 | 目标 | 可观察指标 |
|---|---|---|---|
| 预训练 | corpus.txt 切块 | 下一个词预测，学习语言规律 | train/val loss 下降、生成续写 |
| SFT | sft.jsonl | 只对回答部分计损失，学会按指令作答 | loss 下降、能复述示范答案 |
| DPO | dpo.jsonl | 提高 chosen 相对 rejected 的对数概率（含冻结参考模型约束） | loss 下降、margin 上升、prefer_acc |
| RM | dpo.jsonl | Bradley-Terry 偏好损失，学一个打分器 | loss 下降、pair_acc |
| PPO | sft.jsonl 的 prompt | 策略在线采样回答，RM 给奖励，KL 惩罚限制偏离参考模型 | reward、kl、policy/value loss |

## 本机实测（CPU，2026-12-21）

- 预训练：`train_loss 5.75 → 3.62`，`val_loss 5.41 → 4.94`（120 步，SFT 扩充到 47 条后重跑）
- SFT：`loss 3.38 → 0.37`（500 步）
- DPO：`loss 0.69 → 0.58`，`margin 0.01 → 0.24`，`prefer_acc 1.00`
- 评测（`eval --ckpt outputs/dpo.pt`）：15/16 通过（93.8%），失败项为 `goodbye`（小模型偶发跑偏）
- 本地服务：CLI 管道输入与 HTTP `/api/chat`、`GET /`、非法 JSON（返回 400）均已验证
- RM+PPO（临时切 `align: rm_ppo` 验证）：RM `pair_acc` 0.83 → 0.99；PPO 8 轮 `approx_kl ≤ 0.02`，回答未跑偏

## 已知限制

- 语料仅约 1 万字符、模型仅 4.5 万参数：预训练再训会过拟合（val loss 回升），所以只设 120 步。
- 评测是关键词匹配的规则评测，只能粗略判断「有没有说到点上」，回答部分跑偏也可能命中关键词（如 `refuse_curse`）。
- DPO 用「按回答 token 数平均的对数概率」，与论文的求和形式略有差异，对长短不一的小样本更稳。
- PPO 更新阶段关闭 dropout，避免新旧策略对数概率因随机失活产生偏差；这是教学简化。
- CPU 下 PPO 的 rollout 逐条串行生成，仅够演示；有 CUDA 时改 `configs/base.yaml` 的 `device: cuda` 或保留 `auto` 即可自动使用 GPU。
- `serve.py` 的 HTTP 服务是单线程、进程内共享一份对话历史；敏感词黑名单只是演示入口过滤位置，不是完整安全方案。
