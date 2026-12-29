"""模型模块：TinyGPT —— 一个极小的 GPT（因果 Transformer），全项目共用的「大脑」。

【它做的事情（和数据流）】
    输入整数序列 [batch, 长度 T]
      -> wte + wpe  : 每个 token id 查成向量（词嵌入），并加上位置向量（告诉模型先后顺序）
      -> N 个 Block : 每个 Block 先做自注意力（看前文），再做前馈网络（逐位置加工）
      -> ln_f       : 最后做一次层归一化
      -> lm_head    : 把向量映射成「词表大小的打分（logits）」，分数越高越可能是下一个词
    训练时再把 logits 和正确答案 y 比较，算出损失 loss。loss 越小，预测越准。

【几个关键词】
- 因果（causal）：注意力只能看左边（前文），不能偷看右边答案，否则就是作弊。
- 参数（weights）：模型里可学习的数字。本项目的模型约 4.5 万个参数，全部通过 loss 反向传播来更新。
- 张量形状约定：B = batch 大小（一次看几句），T = 序列长度（每句几个 token），C = d_model（向量维度）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """多头因果自注意力：让每个位置的 token 去「看」它前面的 token，并汇总信息。

    继承 nn.Module 是 PyTorch 定义神经网络的标准写法：
    在 __init__ 里声明要学的层（子模块），在 forward 里写前向计算。
    只要定义了 forward，调用 model(x) 时 PyTorch 会自动执行 forward(x)。
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()  # 必须先调用父类的初始化
        # 把 d_model 平均分给多个注意力头：每个头只处理一小部分维度
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        # 一个线性层同时算出 Q(查询)、K(键)、V(值)，输出维度是 3 倍，之后再拆开
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        # 把多个头的结果拼回 d_model 维
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape  # 解包张量形状：batch、序列长、向量维度
        q, k, v = self.qkv(x).split(c, dim=-1)  # 沿最后一维平均切成三份，分别当 Q、K、V
        # 变换形状为 [b, 头数, t, 每头维度]，让 PyTorch 的注意力函数可以按头并行计算
        shape = (b, t, self.n_heads, self.head_dim)
        q, k, v = (tensor.view(shape).transpose(1, 2) for tensor in (q, k, v))
        # scaled_dot_product_attention 是 PyTorch 内置的注意力实现。
        # is_causal=True 自动加因果遮罩：第 i 个位置只能关注 <= i 的位置。
        # dropout_p 只在训练时生效，评估/生成时传 0。
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        y = y.transpose(1, 2).contiguous().view(b, t, c)  # 把头的维度换回去并合并成 [b, t, c]
        return F.dropout(self.proj(y), p=self.dropout, training=self.training)


class MLP(nn.Module):
    """前馈网络：对每个位置单独做「升维 -> GELU 激活 -> 降维」，增强非线性表达能力。"""

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.fc = nn.Linear(d_model, d_ff)  # 先放大到 d_ff 维
        self.proj = nn.Linear(d_ff, d_model)  # 再压回 d_model 维
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.gelu(self.fc(x))  # GELU 是常用的非线性激活函数
        return F.dropout(self.proj(y), p=self.dropout, training=self.training)


class Block(nn.Module):
    """一个 Transformer 块 = 注意力子层 + 前馈子层。

    `x = x + 子层(...)` 叫「残差连接」：把输入直接加到输出上，训练更稳定、梯度更好传。
    `self.ln_1(x)` 是层归一化，先把数值尺度拉稳，再送进子层。
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))  # 先做注意力，再残差相加
        x = x + self.mlp(self.ln_2(x))  # 再做前馈，再残差相加
        return x


class TinyGPT(nn.Module):
    """极简 GPT 主体：embedding + 若干 Block + 输出层。"""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 96,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 256,
        max_seq_len: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        # 把超参数存成字典，保存 checkpoint 时一起写入，加载时靠它重建同结构的模型。
        self.config = {
            "vocab_size": vocab_size,
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "d_ff": d_ff,
            "max_seq_len": max_seq_len,
            "dropout": dropout,
        }
        self.wte = nn.Embedding(vocab_size, d_model)  # 词嵌入表：id -> 向量
        self.wpe = nn.Embedding(max_seq_len, d_model)  # 位置嵌入表：第几个位置 -> 向量
        # ModuleList 表示一串子模块；for _ in range(...) 里的下划线表示「循环变量用不到」
        self.blocks = nn.ModuleList(
            [Block(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)  # 输出前的最终归一化
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)  # 把向量映射成每个词的得分
        self.apply(self._init_weights)  # 对每个子模块调用初始化函数，给小随机初始值
        self.lm_head.weight = self.wte.weight  # 输入输出共享词嵌入，少一份参数，小模型更好训

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """参数初始化：正态分布(均值 0, 标准差 0.02)，这是 GPT 的常规做法。"""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        """统计可训练参数总数，日志里用来确认模型规模。"""
        return sum(p.numel() for p in self.parameters())

    def hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        """前向走到最后一个归一化层，返回每个位置的隐藏向量 [b, t, d_model]。

        DPO / PPO / 奖励模型都要直接复用这里的隐藏向量。
        """
        b, t = input_ids.shape
        max_len = self.config["max_seq_len"]
        if t > max_len:
            raise ValueError(f"序列长度 {t} 超过 max_seq_len={max_len}")
        # arange(t) 生成 [0, 1, ..., t-1]，表示每个 token 的位置编号
        pos = torch.arange(t, device=input_ids.device)
        # 词向量 + 位置向量，再按训练/评估模式决定是否做 dropout
        x = F.dropout(self.wte(input_ids) + self.wpe(pos), p=0.0, training=self.training)
        for block in self.blocks:  # 依次穿过每一层 Block
            x = block(x)
        return self.ln_f(x)

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None):
        """前向传播：返回 (logits, loss)。

        - input_ids：输入 token 张量 [b, t]。
        - targets：可选。训练时传入正确答案 [b, t]（不用算的位置填 -100）；不传则只返回 logits（生成时用）。
        - logits 形状 [b, t, vocab_size]：每个位置对词表里每个词的打分。
        """
        hidden = self.hidden(input_ids)
        logits = self.lm_head(hidden)
        loss = None
        if targets is not None:
            # 交叉熵损失：把 logits 展平成 [b*t, vocab_size]，targets 展平成 [b*t]，
            # 逐位置比较「预测分布」和「正确词」，ignore_index=-100 的位置会被跳过。
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100
            )
        return logits, loss
