# 11 BLOOM (ALiBi & Multilingual Vocabulary)

## 1. 这个模块在做什么

BLOOM（BigScience Large Open-science Open-access Multilingual Language Model）是由 BigScience 项目组在 2022 年发布的 176B 参数开源多语言大语言模型。它的核心贡献在于两方面：一是**大规模多语言预训练**（覆盖 46 种自然语言和 13 种编程语言），二是**采用 ALiBi 位置编码**实现强大的上下文长度外推能力。

### 1.1 要解决的核心问题

传统大语言模型使用绝对位置编码（如可学习的位置 Embedding 或正弦位置编码），存在一个根本限制：**模型只能在训练时见过的序列长度上推理**。例如，如果训练时最大序列长度为 2048，那么推理时输入超过 2048 的文本，模型性能会急剧下降。

BLOOM 采用的 ALiBi（Attention with Linear Biases）位置编码解决了这个问题：**模型可以在比训练序列长度长得多的文本上进行推理，性能几乎不下降**。

### 1.2 ALiBi vs 传统位置编码

| 特性 | 绝对位置编码 | ALiBi |
| --- | --- | --- |
| 位置信息注入方式 | 加到 Embedding 上 | 加到注意力分数上 |
| 是否有可学习参数 | 有（或用正弦函数） | 无 |
| 上下文外推能力 | 差（超出训练长度性能骤降） | 强（可外推到数倍长度） |
| 计算开销 | 额外的 Embedding 查找 | 仅在注意力分数上加偏置 |
| 相对位置感知 | 间接 | 直接 |

### 1.3 多语言训练的挑战

| 挑战 | BLOOM 的解决方案 |
| --- | --- |
| 语言间数据量不平衡 | 按语言复杂度和资源量分配采样比例 |
| 不同语言的 Token 效率不同 | 使用多语言 BPE tokenizer（250K 词表） |
| 评估困难 | 在多语言基准（xCopal, xStoryCloze 等）上评估 |

## 2. 所需数学知识

| 数学知识 | 在本文中的作用 |
| --- | --- |
| 线性偏移惩罚 | 在注意力分数矩阵上叠加基于相对距离的负值偏置 |
| 几何级数 | 为不同注意力头分配不同的衰减斜率 |
| Softmax 的平移不变性 | 理解为什么加性偏置等价于乘性权重调整 |
| 上下文外推的数学含义 | 理解为什么线性偏置在更长序列上仍然有效 |

### 2.1 Softmax 的平移不变性

Softmax 函数具有平移不变性：对所有输入加上同一个常数 $c$，输出不变：

$$\text{softmax}(x_i + c) = \frac{e^{x_i + c}}{\sum_j e^{x_j + c}} = \frac{e^c \cdot e^{x_i}}{e^c \sum_j e^{x_j}} = \text{softmax}(x_i)$$

但 ALiBi 加的不是统一常数，而是与距离相关的差异化偏置 $-m \cdot (i-j)$，这会**改变**不同位置的相对权重：距离越远的位置，分数被减得越多，在 Softmax 后权重越低。

### 2.2 几何级数斜率分配

ALiBi 为每个注意力头分配不同的斜率 $m_h$，形成一个几何级数：

$$m_h = 2^{-\frac{8h}{H}}, \quad h = 1, 2, \dots, H$$

对于 $H = 16$ 个头：
- $m_1 = 2^{-8/16} = 2^{-0.5} \approx 0.707$（最大斜率，最强调局部）
- $m_8 = 2^{-8 \times 8/16} = 2^{-4} = 0.0625$
- $m_{16} = 2^{-8} \approx 0.0039$（最小斜率，最弱局部偏置，最关注全局）

这种设计让不同头关注不同尺度的上下文范围。

## 3. 核心公式

### 3.1 ALiBi 注意力分数

在计算第 $i$ 个 Query 和第 $j$ 个 Key 的注意力分数时，ALiBi 直接在点积结果上减去一个与相对距离成正比的线性偏置：

$$\text{Score}_{i, j} = \frac{q_i k_j^T}{\sqrt{d_k}} - m_h \cdot (i - j)$$

其中 $m_h$ 是第 $h$ 个注意力头的斜率常数。注意这里用的是 $i - j$（不是 $|i-j|$），因为在因果掩码下 $i \geq j$ 总成立。

### 3.2 斜率分配公式

对于有 $H$ 个注意力头的模型，第 $h$ 个头的衰减斜率：

$$m_h = 2^{-\frac{8h}{H}}, \quad h = 1, 2, \dots, H$$

如果 $H$ 不是 2 的幂，则取两组等比级数合并，控制斜率范围在 $[2^{-8}, 2^{-1}]$ 之间。

### 3.3 完整注意力计算

$$\text{Attention}_h(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + \text{ALiBi}_h\right) V$$

其中 ALiBi 偏置矩阵：

$$\text{ALiBi}_h[i, j] = -m_h \cdot (i - j)$$

### 3.4 外推能力的数学直觉

在标准位置编码中，位置 $i$ 的编码向量是固定的 $p_i$。当 $i$ 超出训练范围时，$p_i$ 是从未见过的值，模型无法泛化。

而 ALiBi 不引入任何可学习的位置参数。对于任意长度的新序列，偏置 $-m_h \cdot (i-j)$ 只依赖于相对距离，这个计算在任何长度下都有定义且行为一致：距离越远，惩罚越大。这就是外推能力的数学根源。

## 4. 小例子

### 4.1 ALiBi 偏置矩阵手算

设 $H = 4$ 个头，序列长度 $L = 4$：

斜率：$m_1 = 2^{-2} = 0.25$, $m_2 = 2^{-4} = 0.0625$, $m_3 = 2^{-6} \approx 0.016$, $m_4 = 2^{-8} \approx 0.004$

对于第 1 个头（$m = 0.25$），ALiBi 偏置矩阵（$-m \cdot (i-j)$）：

| i\j | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| 0 | 0 | - | - | - |
| 1 | -0.25 | 0 | - | - |
| 2 | -0.50 | -0.25 | 0 | - |
| 3 | -0.75 | -0.50 | -0.25 | 0 |

（因果掩码下，$i < j$ 的位置为 $-\infty$）

### 4.2 外推效果对比

模型在序列长度 1024 上训练：

- **绝对位置编码**：推理时输入长度 2048，位置 1025-2048 的编码向量从未见过，模型输出质量急剧下降。
- **ALiBi**：推理时输入长度 2048，偏置 $-m \cdot (i-j)$ 对所有 $i, j$ 都有定义，模型性能几乎不降。

### 4.3 不同头的感受野

以 $H = 16$ 为例：
- 头 1（$m \approx 0.707$）：距离 10 的 Token 分数被减 $7.07$，几乎只看相邻几个词。
- 头 16（$m \approx 0.004$）：距离 10 的 Token 分数仅被减 $0.04$，几乎不受距离影响，关注全局信息。

## 5. PyTorch 实现要点

```python
import torch

def get_alibi_bias(seq_len, num_heads):
    """计算 ALiBi 偏置矩阵"""
    # 1. 计算每个头的斜率
    slopes = torch.tensor(
        [2**(-8.0 * h / num_heads) for h in range(1, num_heads + 1)]
    )  # [num_heads]
    
    # 2. 构造相对距离矩阵
    context_position = torch.arange(seq_len).unsqueeze(1)  # [seq_len, 1]
    memory_position = torch.arange(seq_len).unsqueeze(0)   # [1, seq_len]
    relative_position = context_position - memory_position  # [seq_len, seq_len]
    
    # 3. 乘以负斜率得到偏置
    # [num_heads, seq_len, seq_len]
    alibi = -slopes.unsqueeze(1).unsqueeze(2) * relative_position.unsqueeze(0)
    
    # 4. 应用因果掩码（上三角设为 -inf）
    causal_mask = torch.triu(
        torch.ones(seq_len, seq_len), diagonal=1
    ).bool()
    alibi = alibi.masked_fill(causal_mask, float('-inf'))
    
    return alibi

# 在注意力计算中使用
def alibi_attention(Q, K, V, alibi_bias):
    """带 ALiBi 偏置的注意力计算"""
    scores = torch.matmul(Q, K.transpose(-2, -1)) / (Q.size(-1) ** 0.5)
    scores = scores + alibi_bias  # 加上 ALiBi 偏置
    attn_weights = torch.softmax(scores, dim=-1)
    return torch.matmul(attn_weights, V)
```

## 6. 看代码时重点关注什么

- **ALiBi 没有任何可学习参数**：它不引入位置 Embedding，只在注意力分数的计算阶段直接干预，通过纯数学公式确定。
- **偏置矩阵的构造**：`relative_position` 矩阵是 $i - j$（不是 $|i-j|$），在因果掩码下 $i \geq j$ 总成立，所以偏置值 $\leq 0$。
- **与 RoPE 的区别**：RoPE 通过旋转矩阵作用于 Q 和 K，改变它们的内积；ALiBi 直接在注意力分数上加偏置，不改变 Q 和 K 本身。
- **外推时的行为**：ALiBi 的偏置对任意序列长度都有定义，这是它外推能力的根源。而绝对位置编码在超出训练长度时遇到"未见过的位置"。
- **多语言训练**：BLOOM 的词表大小为 250K，远大于英文模型的 32K-50K，这是为了覆盖 46 种语言的字符和子词。
