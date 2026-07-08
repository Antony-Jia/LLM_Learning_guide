# 03 GPT (Causal Autoregressive Masking)

## 1. 这个模块在做什么

GPT（Generative Pre-trained Transformer）是 OpenAI 在 2018 年提出的**单向自回归 Transformer 解码器**语言模型。如果说 BERT 让 Transformer 在"理解"任务上大放异彩，那么 GPT 则确立了 Transformer 在"生成"任务上的统治地位，并最终演化为今天所有大语言模型（LLM）的鼻祖。

### 1.1 要解决的核心问题

自然语言生成本质上是一个**序列预测问题**：给定已生成的前文，预测下一个 token。这要求模型严格遵守**因果性（Causality）**——当前 token 只能依赖历史 token，绝不能"偷看"未来。否则训练时模型会作弊（直接从标签抄答案），推理时则无法工作（因为未来 token 根本不存在）。

GPT 的核心就是：**如何用 Transformer 的自注意力机制实现严格的自回归生成**。答案就是**因果掩码（Causal Mask）**——一个下三角矩阵，把注意力矩阵的右上角"屏蔽"掉。

### 1.2 核心思想：因果掩码 + 自回归语言模型

GPT 用 Transformer Decoder（去掉 cross-attention 的纯解码器）做**自回归语言模型**：

$$P(w_1, w_2, \dots, w_L) = \prod_{t=1}^{L} P(w_t \mid w_1, \dots, w_{t-1})$$

训练时，所有位置并行计算（效率高），但通过因果掩码保证位置 $t$ 只能关注 $\leq t$ 的位置。推理时，逐个 token 生成，每步用 KV-cache 缓存历史。

### 1.3 在 Transformer 发展史中的位置

- **2017**：Transformer 提出，Encoder-Decoder 架构用于翻译。
- **2018**：GPT-1 首次用 Transformer Decoder 做无监督预训练 + 有监督微调，证明"预训练 + 微调"在生成任务上有效。
- **2019**：GPT-2 证明零样本能力。
- **2020**：GPT-3 证明上下文学习。
- **2022 至今**：ChatGPT、GPT-4、Llama 等全部沿用 GPT 的 Decoder-only + 因果掩码架构。

可以说，**今天几乎所有 LLM 都是 GPT 架构的变体**。理解因果掩码是理解所有现代大模型的第一步。

### 1.4 GPT 与 BERT 的根本区别

| 维度 | GPT | BERT |
| --- | --- | --- |
| 架构 | Decoder-only | Encoder-only |
| 注意力 | 因果掩码（下三角） | 全可见（无掩码） |
| 训练目标 | 预测下一个 token | 预测被遮盖 token |
| 能否生成 | 能（自回归） | 不能（需改造） |
| 训练效率 | 所有位置都有损失信号 | 只有 15% 位置有损失 |

注意一个微妙点：GPT 训练时**每个位置都产生一个损失**（预测下一个 token），而 BERT 只有遮盖位置产生损失。所以同样序列长度，GPT 的训练信号密度更高。

## 2. 所需数学知识

| 数学知识 | 在本文中的作用 |
| --- | --- |
| 矩阵下三角化 | 构造因果掩码 $M$，将注意力矩阵右上角置为 $-\infty$ |
| Softmax 的极限性质 | 解释为什么 $-\infty$ 加到 score 上后，对应位置的注意力权重变为 0 |
| 条件概率与链式法则 | 自回归语言模型的概率分解基础 |
| 自回归分解（Autoregressive Factorization） | 将联合概率 $P(w_{1:L})$ 分解为条件概率连乘 |
| 缩放点积注意力 | 理解 $\sqrt{d_k}$ 缩放的作用，防止点积过大导致 Softmax 饱和 |
| 信息泄漏（Information Leakage） | 因果掩码防止训练时未来信息泄漏到当前表示 |

### 2.1 Softmax 的极限性质

Softmax 定义为 $\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}$。当某个 $x_j \to -\infty$ 时：

$$e^{x_j} \to 0 \implies \text{softmax}(x_j) \to 0$$

这就是因果掩码的数学原理：把不可见位置的 score 设为 $-\infty$，Softmax 后权重为 0，相当于该位置对当前 token "不可见"。

### 2.2 为什么用加法而非乘法掩码

实现上，掩码是**加到 score 矩阵上**的：$\text{softmax}(\frac{QK^T}{\sqrt{d_k}} + M)$，而不是乘法。因为 Softmax 是非线性函数，乘法掩码（把权重直接乘 0）会破坏梯度传播。加法掩码通过 $-\infty$ 让 Softmax 自然输出 0，梯度也能正常回传（虽然 $-\infty$ 处梯度为 0，但这是期望的——被屏蔽位置本就不应影响当前表示）。

## 3. 核心公式

### 3.1 自回归语言模型目标

给定语料，最大化序列似然：

$$\mathcal{L} = -\sum_{t=1}^{L} \log P(w_t \mid w_{<t}; \theta)$$

其中 $\theta$ 是模型参数。这是负对数似然（NLL），等价于交叉熵。

### 3.2 缩放点积注意力

$$\text{Score} = \frac{Q K^T}{\sqrt{d_k}}$$

其中 $Q \in \mathbb{R}^{L \times d_k}$, $K \in \mathbb{R}^{L \times d_k}$, $V \in \mathbb{R}^{L \times d_v}$。

**为什么除以 $\sqrt{d_k}$**？当 $d_k$ 较大时，$QK^T$ 的元素方差约为 $d_k \cdot \text{Var}(Q) \cdot \text{Var}(K)$，数值很大，导致 Softmax 进入梯度饱和区（接近 one-hot）。除以 $\sqrt{d_k}$ 将方差缩放回 $O(1)$，保持梯度健康。

### 3.3 因果掩码矩阵

$$M_{i,j} = \begin{cases} 0 & \text{if } i \geq j \\ -\infty & \text{if } i < j \end{cases}$$

这是一个严格下三角的"加性掩码"：对角线及以下为 0（可见），以上为 $-\infty$（不可见）。

### 3.4 掩码注意力

$$A = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)$$

$$\text{Output} = A V$$

展开看，位置 $i$ 的输出：

$$\text{Output}_i = \sum_{j=1}^{i} \text{softmax}\left(\frac{Q_i K_j^T}{\sqrt{d_k}}\right) V_j$$

求和上限是 $i$ 而非 $L$，这就是因果性的数学表达。

### 3.5 推导：为什么位置 $i$ 只看前 $i$ 个位置

对位置 $i$，掩码后的 score 向量为：

$$s_i = \left[\frac{Q_i K_1^T}{\sqrt{d_k}}, \dots, \frac{Q_i K_i^T}{\sqrt{d_k}}, -\infty, \dots, -\infty\right]$$

Softmax 后：

$$\alpha_{i,j} = \begin{cases} \frac{\exp(Q_i K_j^T / \sqrt{d_k})}{\sum_{k=1}^{i} \exp(Q_i K_k^T / \sqrt{d_k})} & j \leq i \\ 0 & j > i \end{cases}$$

因此 $\text{Output}_i = \sum_{j=1}^{i} \alpha_{i,j} V_j$，只涉及 $j \leq i$ 的位置。证毕。

### 3.6 GPT 的完整一层

GPT 的每个 Transformer Block（Pre-LN 版本，GPT-2 之后）：

$$h = x + \text{Attn}(\text{LN}(x))$$
$$x' = h + \text{FFN}(\text{LN}(h))$$

其中 Attn 内部使用因果掩码。注意 GPT-1 用的是 Post-LN（`LN(x + Attn(x))`），GPT-2 改为 Pre-LN 以提升深层稳定性。

## 4. 小例子

### 4.1 因果掩码手算

序列：`我 喜欢 学习`（长度 4，含一个起始符），$L=4$。

掩码矩阵 $M$：

$$
M = \begin{bmatrix}
0 & -\infty & -\infty & -\infty \\
0 & 0 & -\infty & -\infty \\
0 & 0 & 0 & -\infty \\
0 & 0 & 0 & 0
\end{bmatrix}
$$

假设未掩码的 score 矩阵 $\frac{QK^T}{\sqrt{d_k}}$ 为：

$$
S = \begin{bmatrix}
1 & 2 & 3 & 4 \\
1 & 1 & 2 & 3 \\
0 & 1 & 1 & 2 \\
1 & 0 & 1 & 1
\end{bmatrix}
$$

掩码后 $S + M$：

$$
S + M = \begin{bmatrix}
1 & -\infty & -\infty & -\infty \\
1 & 1 & -\infty & -\infty \\
0 & 1 & 1 & -\infty \\
1 & 0 & 1 & 1
\end{bmatrix}
$$

对第 3 行（位置 $i=2$，"学习"）做 Softmax：

- 有效分数：$[0, 1, 1]$（第 1、2、3 列）
- $\exp$：$[1, 2.718, 2.718]$，和 $= 6.436$
- 权重：$[0.155, 0.422, 0.422]$
- 第 4 列权重为 0（被 $-\infty$ 屏蔽）

所以"学习"的表示由"我"(0.155)、"喜欢"(0.422)、"学习"自身(0.422) 加权聚合而成，**完全看不到第 4 个 token**。

### 4.2 训练损失计算

对序列 `我 喜欢 学习 NLP`，模型在每个位置预测下一个 token：

| 位置 | 输入 | 预测目标 |
| --- | --- | --- |
| 1 | 我 | 喜欢 |
| 2 | 喜欢 | 学习 |
| 3 | 学习 | NLP |
| 4 | NLP | (EOS) |

损失 = $\frac{1}{4}[-\log P(\text{喜欢}|\text{我}) - \log P(\text{学习}|\text{我,喜欢}) - \log P(\text{NLP}|\text{我,喜欢,学习}) - \log P(\text{EOS}|\dots)]$

一次前向传播，4 个位置的损失同时计算，这就是 GPT 训练高效的原因。

## 5. PyTorch 实现要点

### 5.1 生成因果掩码

```python
import torch

seq_len = 4
# 方法 1：triu + full
mask = torch.triu(torch.full((seq_len, seq_len), float('-inf')), diagonal=1)
# 方法 2：tril ones 取反
# mask = torch.tril(torch.ones(seq_len, seq_len))  # 0/1 布尔掩码
# mask = mask.masked_fill(mask == 0, float('-inf'))

print(mask)
# [[  0, -inf, -inf, -inf],
#  [  0,   0, -inf, -inf],
#  [  0,   0,   0, -inf],
#  [  0,   0,   0,   0]]
```

### 5.2 简化版 GPT Block

```python
import torch.nn as nn

class GPTBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Linear(dim_ff, d_model)
        )

    def forward(self, x, causal_mask):
        # Pre-LN 结构
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask)
        x = x + attn_out
        h = self.ln2(x)
        x = x + self.ffn(h)
        return x
```

### 5.3 完整前向传播

```python
class MiniGPT(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=4, num_layers=4, max_len=512):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([
            GPTBlock(d_model, nhead, d_model * 4) for _ in range(num_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

    def forward(self, input_ids):
        L = input_ids.size(1)
        pos = torch.arange(L, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        # 因果掩码：关键！
        mask = torch.triu(torch.full((L, L), float('-inf'), device=x.device), diagonal=1)
        for block in self.blocks:
            x = block(x, mask)
        x = self.ln_f(x)
        logits = self.lm_head(x)  # [batch, L, vocab_size]
        return logits
```

### 5.4 训练循环中的损失

```python
import torch.nn.functional as F

# input_ids: [batch, L]，labels 是 input_ids 右移一位
# 常见做法：labels = input_ids[:, 1:], logits = logits[:, :-1, :]
logits = model(input_ids)
loss = F.cross_entropy(
    logits[:, :-1, :].reshape(-1, vocab_size),
    input_ids[:, 1:].reshape(-1)
)
```

## 6. 看代码时重点关注什么

1. **掩码的形状和 dtype**：`attn_mask` 可以是 float（加法掩码，$-\infty$）或 bool（True 表示不可见）。`nn.MultiheadAttention` 两种都支持，但语义不同，别搞混。
2. **`diagonal=1` 的含义**：`triu(..., diagonal=1)` 保留主对角线及以下为 0，以上为 $-\infty$。如果写 `diagonal=0` 会把对角线也屏蔽，导致位置看不到自己，错误。
3. **掩码在 Softmax 之前相加**：必须在 `softmax(scores + mask)` 之前加，不是之后。PyTorch 的 `attn_mask` 参数自动处理这一点。
4. **训练时输入右移**：GPT 预测下一个 token，所以 `logits[:, :-1]` 对齐 `labels[:, 1:]`。这是初学者常错的地方。
5. **推理时的 KV-cache**：生成时每步只需计算新 token 的 Q，K/V 可缓存。是否正确实现 cache 决定生成速度。
6. **Pre-LN vs Post-LN**：GPT-1 是 Post-LN，GPT-2 起改为 Pre-LN。看代码时注意 LayerNorm 在残差连接内还是外。
7. **Weight Tying**：`lm_head` 和 `tok_emb` 共享权重，减少参数且通常提升性能。

## 7. 论文背景与动机

- **论文**：Radford et al., "Improving Language Understanding by Generative Pre-Training", 2018（OpenAI 技术报告，未正式发表）。
- **时代背景**：2018 年 NLP 任务仍以特定任务微调为主，缺乏通用预训练表示。GPT 借鉴 ULMFit 的"无监督预训练 + 有监督微调"思路，但用更强的 Transformer Decoder 替代 LSTM。
- **动机**：证明无监督预训练的 Transformer Decoder 在多种 NLP 任务（分类、蕴含、相似度、QA）上微调后能达到 SOTA。
- **规模**：GPT-1 有 1.17 亿参数，预训练于 BookCorpus（约 7000 本书）。
- **影响**：确立了 Decoder-only 架构 + 自回归预训练的范式，直接催生 GPT-2、GPT-3 乃至所有现代 LLM。

## 8. 工程实践与调参直觉

- **学习率调度**：GPT 系列用 cosine decay + warmup，warmup 通常占 0.1%~1% 总步数。
- **梯度裁剪**：自回归模型训练时梯度可能爆炸，通常裁剪到 max_norm=1.0。
- **序列长度**：训练时用固定长度（如 1024/2048），推理时可变。注意位置编码要覆盖最大长度。
- **采样策略**：推理时用 top-k、top-p（nucleus sampling）或 temperature 控制生成多样性。纯 greedy 容易重复。
- **Batch 构造**：训练时按长度分桶（length bucketing）减少 padding，提升效率。
- **因果掩码的内存**：$L \times L$ 矩阵在长序列时占用大，FlashAttention 等优化可在不显式构造掩码的情况下实现因果注意力。

## 9. 常见误区与陷阱

1. **"因果掩码只在推理时用"**：错！训练时也必须用，否则模型会看到未来 token，训练-推理不一致。
2. **"掩码用 0/1 乘法"**：错，应该用 $-\infty$ 加法。乘法掩码在 Softmax 后无法真正归零（因为 Softmax 是归一化的）。
3. **"GPT 没有 Encoder 所以不能理解"**：GPT 虽是 Decoder-only，但通过自注意力仍能建模上下文，只是单向。理解能力不弱，只是训练目标不同。
4. **"训练时每个位置预测当前 token"**：错，是预测**下一个** token。输入和标签错位一位。
5. **"因果掩码让训练低效"**：虽然每位置只看前文，但所有位置并行计算损失，训练效率反而比 BERT 高（BERT 只有 15% 位置有损失）。
6. **"掩码矩阵每层不同"**：错，因果掩码对所有层、所有头都相同，只需构造一次。

## 10. 与其他方法对比

| 维度 | GPT（因果） | BERT（双向） | T5（Encoder-Decoder） | RNN/LSTM |
| --- | --- | --- | --- | --- |
| 注意力 | 单向因果 | 全双向 | Encoder 双向 + Decoder 因果 | 隐式单向 |
| 并行训练 | 是（掩码实现） | 是 | Encoder 是，Decoder 部分并行 | 否（时序依赖） |
| 生成能力 | 强 | 弱 | 强 | 中 |
| 理解能力 | 中 | 强 | 强 | 弱 |
| 长程依赖 | 强 | 强 | 强 | 弱 |

**GPT vs BERT 的训练信号**：GPT 每个位置都预测下一个 token，$L$ 个位置都有损失；BERT 只有 15% 位置有损失。所以相同序列，GPT 的有效训练信号约为 BERT 的 6-7 倍。

**GPT vs T5**：T5 用完整 Encoder-Decoder，Encoder 双向看输入，Decoder 因果生成输出，适合 seq2seq 任务。GPT 用纯 Decoder，输入输出拼接在一起处理，更简洁但输入部分也是单向的。

## 11. 扩展阅读

- **原始论文**：Radford et al., "Improving Language Understanding by Generative Pre-Training", 2018
- **GPT-2 论文**：Radford et al., "Language Models are Unsupervised Multitask Learners", 2019
- **GPT-3 论文**：Brown et al., "Language Models are Few-Shot Learners", NeurIPS 2020
- **The Annotated GPT-2**：Harvard NLP 组的逐行代码注释，极佳学习资源
- **minGPT / nanoGPT**：Andrej Karpathy 的极简 GPT 实现，几百行代码复现 GPT 训练
- **FlashAttention**：Dao et al., 2022，高效实现因果注意力，现代 LLM 训练标配
- **可视化**：Jay Alammar, "The Illustrated GPT-2"
