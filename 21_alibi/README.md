# 21 ALiBi (Attention with Linear Biases)

## 1. 这个模块在做什么

ALiBi（Attention with Linear Biases）是 Press 等人在 2021 年提出的位置编码方法。它完全摒弃了位置 Embedding 向量，转而**直接在注意力分数矩阵上添加一个与 Token 相对距离成正比的线性惩罚项**。这个看似简单的改动赋予了模型强大的上下文长度外推能力：在 1024 长度上训练的模型，可以直接在 2048 甚至更长的序列上推理，性能几乎不下降。

### 1.1 要解决的核心问题

所有基于位置 Embedding 的方法（无论是可学习的还是正弦的）都面临同一个问题：**位置 $i$ 的编码向量在训练中只见过 $i \in [0, L_{\text{train}})$ 的值，推理时超出这个范围就遇到了"未见过的输入"**。

ALiBi 的解法极为优雅：**不使用任何位置向量，只在注意力分数上加一个与距离成正比的负数**。这个计算对任意长度的序列都有定义，因此天然支持外推。

### 1.2 ALiBi vs 其他位置编码

| 特性 | 绝对位置编码 | RoPE | ALiBi |
| --- | --- | --- | --- |
| 位置信息注入 | 加到 Embedding | 乘到 Q/K | 加到注意力分数 |
| 可学习参数 | 有/无 | 无 | 无 |
| 相对位置感知 | 间接 | 直接（内积） | 直接（偏置） |
| 外推能力 | 差 | 中等 | 强 |
| 实现复杂度 | 低 | 中 | 极低 |
| 多尺度建模 | 无 | 有（不同频率） | 有（不同斜率） |

### 1.3 应用场景

ALiBi 主要被 BLOOM（176B）和 MPT 等模型采用。虽然 RoPE 在后来的大模型中更流行，但 ALiBi 的外推能力在需要极长上下文的场景中仍有优势。

## 2. 所需数学知识

| 数学知识 | 在本文中的作用 |
| --- | --- |
| 矩阵指数衰减 | 衰减斜率 $m$ 采用等比级数分配，使每个头有不同的相对敏感度 |
| Softmax 平移不变性 | 理解为什么加性偏置能改变注意力分布 |
| 等比级数 | 为不同注意力头分配不同的衰减斜率 |
| 外推性的数学证明 | 理解为什么线性偏置在任意长度上都有定义 |

### 2.1 加性偏置如何改变注意力分布

标准注意力的 Softmax 输入是 $\frac{q_i k_j^T}{\sqrt{d_k}}$。ALiBi 将其改为：

$$\frac{q_i k_j^T}{\sqrt{d_k}} - m \cdot (i - j)$$

由于 $-m \cdot (i-j)$ 对远距离的 Token 施加更大的负值，Softmax 后远距离 Token 的权重被压低。这与人类阅读的直觉一致：**越近的词越相关，越远的词越不相关**。

### 2.2 等比级数斜率分配

ALiBi 为 $H$ 个注意力头分配等比级数的斜率：

$$m_h = 2^{-\frac{8h}{H}}, \quad h = 1, 2, \dots, H$$

这形成了一个从 $2^{-8/H}$ 到 $2^{-8}$ 的等比数列。不同头因此关注不同尺度的上下文：
- 斜率大的头：强烈偏向局部（类似 n-gram 模型）
- 斜率小的头：几乎不衰减，关注全局信息

## 3. 核心公式

### 3.1 注意力分数

$$\text{Score}_{i, j} = \frac{q_i k_j^T}{\sqrt{d_k}} - m_h \cdot (i - j)$$

其中 $m_h$ 是第 $h$ 个头的斜率常数，$i - j$ 是相对距离（因果掩码下 $i \geq j$）。

### 3.2 斜率分配

如果 $H$ 是 2 的幂：

$$m_h = 2^{-\frac{8h}{H}}, \quad h = 1, 2, \dots, H$$

如果不是 2 的幂，取两组等比级数合并，控制斜率范围在 $[2^{-8}, 2^{-1}]$ 之间。

具体地，对于非 2 的幂的 $H$：
- 找到最大的 2 的幂 $n \leq H$
- 前 $n$ 个头用标准公式 $m_h = 2^{-8h/n}$
- 剩余 $H - n$ 个头用 $m_h = 2^{-8(h-n)/(2n)}$（更细粒度的插值）

### 3.3 完整注意力计算

$$\text{Attention}_h(Q, K, V) = \text{softmax}\left(\frac{Q_h K_h^T}{\sqrt{d_k}} + \text{ALiBi}_h\right) V_h$$

其中 ALiBi 偏置矩阵的第 $(i, j)$ 元素：

$$\text{ALiBi}_h[i, j] = \begin{cases} -m_h \cdot (i - j) & \text{if } i \geq j \\ -\infty & \text{if } i < j \text{ (因果掩码)} \end{cases}$$

### 3.4 外推的数学保证

对于训练时未见过的位置 $i > L_{\text{train}}$：
- 绝对位置编码：$p_i$ 是新值，模型从未见过 → 性能下降
- ALiBi：$-m_h \cdot (i - j)$ 对任意 $i, j$ 都有定义，且行为与训练时一致（线性衰减）→ 性能保持

## 4. 小例子

### 4.1 偏置矩阵手算

设 $H = 4$，$L = 5$，斜率 $m_1 = 0.25$：

ALiBi 偏置矩阵（$-m_1 \cdot (i-j)$，因果掩码下三角）：

| i\j | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | $-\infty$ | $-\infty$ | $-\infty$ | $-\infty$ |
| 1 | -0.25 | 0 | $-\infty$ | $-\infty$ | $-\infty$ |
| 2 | -0.50 | -0.25 | 0 | $-\infty$ | $-\infty$ |
| 3 | -0.75 | -0.50 | -0.25 | 0 | $-\infty$ |
| 4 | -1.00 | -0.75 | -0.50 | -0.25 | 0 |

### 4.2 不同头的感受野

以 $H = 16$ 为例，各头的斜率和距离 10 处的惩罚：

| 头 $h$ | 斜率 $m_h$ | 距离 10 惩罚 | 感受野特征 |
| --- | --- | --- | --- |
| 1 | 0.707 | -7.07 | 极短（几乎只看相邻 2-3 词） |
| 4 | 0.177 | -1.77 | 短（约 5-6 词） |
| 8 | 0.0625 | -0.625 | 中等（约 15-20 词） |
| 12 | 0.022 | -0.22 | 长（约 50 词） |
| 16 | 0.0039 | -0.039 | 极长（几乎全局） |

### 4.3 外推效果

在 1024 长度上训练，在 2048 长度上测试：

- **绝对位置编码**：困惑度（PPL）从 15.2 飙升到 45.8（3 倍恶化）
- **ALiBi**：PPL 从 15.2 仅升到 16.1（约 6% 下降），几乎无损

## 5. PyTorch 实现要点

```python
import torch

def get_alibi_slope_matrix(seq_len, num_heads):
    """计算 ALiBi 偏置矩阵"""
    # 1. 计算每个头的斜率
    if num_heads & (num_heads - 1) == 0:  # 是 2 的幂
        slopes = torch.tensor([
            2**(-8.0 * h / num_heads) 
            for h in range(1, num_heads + 1)
        ])
    else:  # 非 2 的幂，需要插值
        n = 2 ** int(math.log2(num_heads))
        slopes_base = [2**(-8.0 * h / n) for h in range(1, n + 1)]
        slopes_extra = [2**(-8.0 * h / (2*n)) for h in range(1, num_heads - n + 1)]
        slopes = torch.tensor(slopes_base + slopes_extra)
    
    # 2. 构造相对距离下三角矩阵
    pos_i = torch.arange(seq_len).unsqueeze(1)  # [seq, 1]
    pos_j = torch.arange(seq_len).unsqueeze(0)  # [1, seq]
    relative_dist = pos_i - pos_j  # [seq, seq]
    
    # 3. 仅保留下三角（因果掩码）
    relative_dist = torch.tril(relative_dist)
    
    # 4. 乘以负斜率: [num_heads, seq, seq]
    alibi = -slopes.unsqueeze(1).unsqueeze(2) * relative_dist.unsqueeze(0)
    
    # 5. 上三角设为 -inf
    alibi = alibi.masked_fill(
        relative_dist.unsqueeze(0) < 0, float('-inf')
    )
    return alibi

# 在注意力中使用
def alibi_attention(Q, K, V, alibi_bias):
    """带 ALiBi 的多头注意力"""
    # Q, K, V: [batch, heads, seq, d_k]
    # alibi_bias: [heads, seq, seq]
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)
    scores = scores + alibi_bias.unsqueeze(0)  # 广播到 batch 维
    attn = torch.softmax(scores, dim=-1)
    return torch.matmul(attn, V)
```

## 6. 看代码时重点关注什么

- **ALiBi 没有任何可学习参数**：不需要位置 Embedding 表，不需要额外的可训练 bias。所有行为由数学公式确定。
- **偏置矩阵可预计算**：对于固定序列长度，ALiBi 偏置矩阵只需计算一次，之后每次前向传播直接复用。
- **因果掩码的融合**：ALiBi 偏置和因果掩码可以合并为一个矩阵——下三角是 $-m \cdot (i-j)$，上三角是 $-\infty$。
- **与 RoPE 的本质区别**：RoPE 修改 Q 和 K 向量本身（乘旋转矩阵），ALiBi 只修改注意力分数（加偏置）。RoPE 的内积结果更复杂（多尺度三角函数），ALiBi 则是简单的线性衰减。
- **外推的代价**：ALiBi 的外推虽然好，但线性衰减过于简单，在需要精确长距离建模的任务上可能不如 RoPE。
