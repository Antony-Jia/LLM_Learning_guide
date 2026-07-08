# 18 FlashAttention

## 1. 这个模块在做什么

### 1.1 背景与动机

标准自注意力机制的计算公式为：

$$\text{Attention}(Q, K, V) = \text{softmax}(QK^T) V$$

看似简单，但当我们深入分析其**显存访问模式**时，会发现一个严重的效率问题。设序列长度为 $N$，头维度为 $d$，则注意力分数矩阵 $S = QK^T$ 的形状为 $N \times N$。对于 $N = 8192$，$S$ 占用 $8192^2 \times 2 = 128\text{MB}$（FP16）。对于更长的序列，这个矩阵呈平方增长。

标准实现的过程是：
1. 计算 $S = QK^T$ → 写入 HBM（主显存）
2. 计算 $A = \text{softmax}(S)$ → 从 HBM 读 $S$，写入 $A$ 到 HBM
3. 计算 $O = AV$ → 从 HBM 读 $A$ 和 $V$，写入 $O$ 到 HBM

这意味着巨大的中间矩阵 $S$ 和 $A$ 被反复在 HBM 和 SRAM 之间搬运。而 GPU 的计算速度远高于显存带宽，这导致注意力计算实际上是 **IO-bound（显存读写瓶颈）**，而非计算瓶颈。

### 1.2 核心思想

FlashAttention（Dao 等人，2022）的核心洞察是：**如果我们能避免把中间矩阵 $S$ 和 $A$ 写回 HBM，就能大幅减少显存读写量**。

它通过两个关键技术实现这一目标：

1. **分块计算（Tiling）**：将 $Q$、$K$、$V$ 切分成小块，每次只加载一小块到 SRAM（片上高速缓存，约 164KB/SM）中计算，结果直接累加在 SRAM 中，最终输出 $O$ 才写回 HBM。
2. **在线 Softmax（Online Softmax）**：Softmax 需要全局最大值和全局求和才能归一化，但分块计算时我们看不到全局。FlashAttention 提出了一种**增量更新**的 Softmax 算法，在处理每个新块时动态修正之前的最大值和归一化常数，最终得到与标准 Softmax **完全一致**的结果（精确计算，非近似）。

### 1.3 在 Transformer 发展史中的位置

| 时间 | 里程碑 | 注意力效率 |
| --- | --- | --- |
| 2017 | 标准 Attention | $O(N^2)$ 显存，IO 瓶颈 |
| 2018-2020 | 稀疏/线性注意力 | 降低复杂度但牺牲精度 |
| 2022 | FlashAttention | 精确计算，IO 感知，2-4× 加速 |
| 2023 | FlashAttention-2 | 进一步优化 GPU 并行 |

FlashAttention 的重大意义在于：它没有改变注意力的数学定义（输出完全一致），纯粹通过**算法-硬件协同设计**实现了加速。这使得它可以无缝替换标准注意力，成为目前所有主流大模型的标准组件。

## 2. 所需数学知识

### 2.1 Softmax 的数值稳定性

**概念**：Softmax 公式为 $\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}$。当 $x_i$ 较大时，$e^{x_i}$ 会溢出。实际实现中引入最大值偏移：

$$\text{softmax}(x_i) = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}}, \quad m = \max_j x_j$$

**在 FlashAttention 中的作用**：在线 Softmax 的核心就是维护一个"当前已知的最大值" $m$，当处理新块时更新 $m$，并相应地重新缩放之前累加的结果。

### 2.2 分块矩阵运算（Tiling）

**概念**：将大矩阵乘法分解为小块矩阵的乘法与累加。例如 $QK^T$ 可以分解为 $\sum_j Q_i K_j^T$，其中 $Q_i$ 是 $Q$ 的一个行块，$K_j$ 是 $K$ 的一个行块。

**在 FlashAttention 中的作用**：Tiling 使得每次只需要在 SRAM 中保存一小块 $Q$ 和遍历所有 $K$、$V$ 的块，中间结果 $S$ 和 $A$ 从不写回 HBM。

### 2.3 GPU 内存层级

**概念**：GPU 有多级存储：
- **HBM（High Bandwidth Memory）**：主显存，容量大（如 80GB）但带宽相对低（约 2TB/s）
- **SRAM（Shared Memory / L1 Cache）**：片上缓存，容量小（约 164KB/SM）但带宽极高（约 19TB/s）

**在 FlashAttention 中的作用**：FlashAttention 的核心优化就是让计算尽量在 SRAM 中完成，减少 HBM 读写。IO 复杂度从 $O(N^2 d)$（标准注意力）降低到 $O(N^2 d^2 / M)$，其中 $M$ 是 SRAM 大小。

### 2.4 在线算法（Online Algorithm）

**概念**：在线算法是指数据以流式方式到达，算法在只保留有限状态的情况下逐步更新结果。经典例子是 Welford 算法（在线计算方差）。

**在 FlashAttention 中的作用**：在线 Softmax 是 FlashAttention 的数学核心——在只保留 $(m, \ell, O)$ 三个状态量的情况下，逐块处理 $K$、$V$，最终得到精确的注意力输出。

## 3. 核心公式

### 3.1 标准 Softmax 回顾

对于向量 $x = [x_1, x_2, \ldots, x_N]$，Softmax 定义为：

$$\text{softmax}(x_i) = \frac{e^{x_i - m}}{\sum_{j=1}^{N} e^{x_j - m}}, \quad m = \max_j x_j$$

我们定义：
- $m = \max_j x_j$（最大值）
- $\ell = \sum_j e^{x_j - m}$（归一化分母，即指数和）
- $a_i = \frac{e^{x_i - m}}{\ell}$（Softmax 输出）

### 3.2 分块 Softmax 的增量更新

现在假设我们将 $x$ 分成两块：$x^{(1)} = [x_1, \ldots, x_k]$ 和 $x^{(2)} = [x_{k+1}, \ldots, x_N]$。

**第一块**处理后，我们有：
- $m^{(1)} = \max(x^{(1)})$
- $\ell^{(1)} = \sum_{j=1}^{k} e^{x_j - m^{(1)}}$

**第二块**处理后，我们需要合并：

**全局最大值更新**：

$$m^{new} = \max(m^{(1)}, m^{(2)})$$

**全局分母更新**：

$$\ell^{new} = e^{m^{(1)} - m^{new}} \cdot \ell^{(1)} + e^{m^{(2)} - m^{new}} \cdot \ell^{(2)}$$

**推导**：

$$\ell^{new} = \sum_{j=1}^{N} e^{x_j - m^{new}} = \sum_{j=1}^{k} e^{x_j - m^{new}} + \sum_{j=k+1}^{N} e^{x_j - m^{new}}$$

$$= e^{-m^{new}} \sum_{j=1}^{k} e^{x_j} + e^{-m^{new}} \sum_{j=k+1}^{N} e^{x_j}$$

$$= e^{m^{(1)} - m^{new}} \cdot \underbrace{\sum_{j=1}^{k} e^{x_j - m^{(1)}}}_{\ell^{(1)}} + e^{m^{(2)} - m^{new}} \cdot \underbrace{\sum_{j=k+1}^{N} e^{x_j - m^{(2)}}}_{\ell^{(2)}}$$

### 3.3 分块注意力输出的增量更新

注意力的输出为 $O = \text{softmax}(QK^T)V$。对于 $Q$ 的第 $i$ 行：

$$O_i = \sum_{j=1}^{N} a_{ij} V_j = \frac{\sum_{j=1}^{N} e^{S_{ij} - m_i} V_j}{\ell_i}$$

其中 $S_{ij} = Q_i K_j^T$，$m_i = \max_j S_{ij}$，$\ell_i = \sum_j e^{S_{ij} - m_i}$。

定义**未归一化的输出**（numerator）：

$$\tilde{O}_i = \sum_{j=1}^{N} e^{S_{ij} - m_i} V_j$$

则 $O_i = \tilde{O}_i / \ell_i$。

**分块更新**：处理第一块后：

- $m^{(1)} = \max_j S_{ij}^{(1)}$
- $\ell^{(1)} = \sum_{j \in \text{block1}} e^{S_{ij}^{(1)} - m^{(1)}}$
- $\tilde{O}^{(1)} = \sum_{j \in \text{block1}} e^{S_{ij}^{(1)} - m^{(1)}} V_j^{(1)}$

处理第二块后，合并：

$$m^{new} = \max(m^{(1)}, m^{(2)})$$

$$\ell^{new} = e^{m^{(1)} - m^{new}} \ell^{(1)} + e^{m^{(2)} - m^{new}} \ell^{(2)}$$

$$\tilde{O}^{new} = e^{m^{(1)} - m^{new}} \tilde{O}^{(1)} + e^{m^{(2)} - m^{new}} \tilde{O}^{(2)}$$

其中 $\tilde{O}^{(2)} = \sum_{j \in \text{block2}} e^{S_{ij}^{(2)} - m^{(2)}} V_j^{(2)}$。

**最终输出**：

$$O^{new} = \frac{\tilde{O}^{new}}{\ell^{new}}$$

### 3.4 完整的 FlashAttention 算法

将上述更新规则推广到 $T$ 个块（$K$、$V$ 被分成 $T$ 块）：

```
输入: Q, K, V (在 HBM 中)
输出: O (写入 HBM)

初始化: O = 0, ℓ = 0, m = -∞ (在 SRAM 中)

for j = 1 to T:
    加载 K_j, V_j 到 SRAM
    计算 S_j = Q_i K_j^T          (在 SRAM 中)
    m_j = rowmax(S_j)
    P_j = exp(S_j - m_j)          (在 SRAM 中)
    ℓ_j = rowsum(P_j)
    
    m_new = max(m, m_j)
    ℓ_new = exp(m - m_new) * ℓ + exp(m_j - m_new) * ℓ_j
    
    O = (exp(m - m_new) * ℓ * O + exp(m_j - m_new) * P_j V_j) / ℓ_new
    (注意: 第一次迭代时 O=0, ℓ=0, 需特殊处理)
    
    m = m_new, ℓ = ℓ_new

O = O / ℓ    (最终归一化)
写入 O 到 HBM
```

### 3.5 IO 复杂度分析

标准注意力的 HBM 读写量为 $\Theta(Nd + N^2)$（读 $Q, K, V$，写 $S, A, O$）。

FlashAttention 的 HBM 读写量为 $\Theta(N^2 d^2 / M)$，其中 $M$ 是 SRAM 大小。当 $M > Nd$ 时（即 $Q$ 可以完全放入 SRAM），读写量为 $\Theta(Nd)$，与序列长度的平方无关。

## 4. 小例子

### 4.1 在线 Softmax 手算

设 $x = [1, 2, 3, 4]$，分成两块 $x^{(1)} = [1, 2]$ 和 $x^{(2)} = [3, 4]$。

**处理第一块** $x^{(1)} = [1, 2]$：

- $m^{(1)} = \max(1, 2) = 2$
- $\ell^{(1)} = e^{1-2} + e^{2-2} = e^{-1} + 1 \approx 0.368 + 1 = 1.368$

**处理第二块** $x^{(2)} = [3, 4]$：

- $m^{(2)} = \max(3, 4) = 4$
- $\ell^{(2)} = e^{3-4} + e^{4-4} = e^{-1} + 1 \approx 1.368$

**合并**：

- $m^{new} = \max(2, 4) = 4$
- $\ell^{new} = e^{2-4} \times 1.368 + e^{4-4} \times 1.368$
  $= e^{-2} \times 1.368 + 1 \times 1.368$
  $\approx 0.135 \times 1.368 + 1.368$
  $\approx 0.185 + 1.368 = 1.553$

**验证**（直接计算全局 Softmax）：

- $m = 4$
- $\ell = e^{1-4} + e^{2-4} + e^{3-4} + e^{4-4} = e^{-3} + e^{-2} + e^{-1} + 1$
  $\approx 0.050 + 0.135 + 0.368 + 1 = 1.553$ ✓

两者完全一致！

### 4.2 分块注意力输出手算

设 $Q = [2]$（标量简化），$K = [1, 2, 3, 4]$，$V = [10, 20, 30, 40]$，分成两块。

**第一块** $K^{(1)} = [1, 2]$，$V^{(1)} = [10, 20]$：

- $S^{(1)} = Q \cdot K^{(1)} = [2, 4]$
- $m^{(1)} = 4$
- $P^{(1)} = [e^{-2}, e^{0}] = [0.135, 1.0]$
- $\ell^{(1)} = 1.135$
- $\tilde{O}^{(1)} = 0.135 \times 10 + 1.0 \times 20 = 1.35 + 20 = 21.35$

**第二块** $K^{(2)} = [3, 4]$，$V^{(2)} = [30, 40]$：

- $S^{(2)} = Q \cdot K^{(2)} = [6, 8]$
- $m^{(2)} = 8$
- $P^{(2)} = [e^{-2}, e^{0}] = [0.135, 1.0]$
- $\ell^{(2)} = 1.135$
- $\tilde{O}^{(2)} = 0.135 \times 30 + 1.0 \times 40 = 4.05 + 40 = 44.05$

**合并**：

- $m^{new} = \max(4, 8) = 8$
- $\ell^{new} = e^{4-8} \times 1.135 + e^{8-8} \times 1.135 = e^{-4} \times 1.135 + 1.135$
  $\approx 0.0183 \times 1.135 + 1.135 \approx 0.0208 + 1.135 = 1.156$
- $\tilde{O}^{new} = e^{4-8} \times 21.35 + e^{8-8} \times 44.05$
  $\approx 0.0183 \times 21.35 + 44.05 \approx 0.391 + 44.05 = 44.44$
- $O = 44.44 / 1.156 \approx 38.43$

**验证**（直接计算）：

- $S = [2, 4, 6, 8]$，$m = 8$
- $P = [e^{-6}, e^{-4}, e^{-2}, e^{0}] = [0.0025, 0.0183, 0.135, 1.0]$
- $\ell = 1.156$
- $O = (0.0025 \times 10 + 0.0183 \times 20 + 0.135 \times 30 + 1.0 \times 40) / 1.156$
  $= (0.025 + 0.366 + 4.05 + 40) / 1.156 = 44.44 / 1.156 \approx 38.43$ ✓

## 5. PyTorch 实现要点

### 5.1 在线 Softmax 合并函数

```python
import torch

def online_softmax_merge(block1_out, block1_max, block1_sum, 
                          block2_out, block2_max, block2_sum):
    """合并两个块的在线 Softmax 结果
    
    参数:
        block1_out: [batch, heads, seq, dim] 第一块的未归一化输出 ℓ*O
        block1_max: [batch, heads, seq, 1]   第一块的最大值 m
        block1_sum: [batch, heads, seq, 1]   第一块的分母 ℓ
        block2_out, block2_max, block2_sum:  第二块的对应值
    
    返回:
        merged_out: 合并后的归一化输出 O
        global_max: 合并后的最大值 m
        global_sum: 合并后的分母 ℓ
    """
    # 全局最大值
    global_max = torch.maximum(block1_max, block2_max)
    
    # 重缩放因子：将旧结果从旧 max 调整到新 max
    fac1 = torch.exp(block1_max - global_max)  # e^{m1 - m_new}
    fac2 = torch.exp(block2_max - global_max)  # e^{m2 - m_new}
    
    # 融合后的分母
    global_sum = fac1 * block1_sum + fac2 * block2_sum
    
    # 融合后的输出（注意 block1_out 已经是 ℓ*O，需要乘 fac1）
    global_out = (fac1 * block1_out + fac2 * block2_out) / global_sum.clamp(min=1e-8)
    
    return global_out, global_max, global_sum
```

### 5.2 简化版 FlashAttention 前向传播

```python
import torch
import torch.nn.functional as F

def flash_attention_forward(Q, K, V, block_size=64):
    """简化版 FlashAttention 前向传播（教学用，非优化版）
    
    参数:
        Q: [batch, heads, seq_q, dim]
        K: [batch, heads, seq_k, dim]
        V: [batch, heads, seq_k, dim]
        block_size: K/V 的分块大小
    
    返回:
        O: [batch, heads, seq_q, dim] 注意力输出
    """
    batch, heads, seq_q, dim = Q.shape
    seq_k = K.shape[2]
    scale = 1.0 / (dim ** 0.5)
    
    # 初始化输出和状态
    O = torch.zeros(batch, heads, seq_q, dim, device=Q.device, dtype=Q.dtype)
    l = torch.zeros(batch, heads, seq_q, 1, device=Q.device, dtype=Q.dtype)
    m = torch.full((batch, heads, seq_q, 1), float('-inf'), 
                   device=Q.device, dtype=Q.dtype)
    
    # 遍历 K/V 的块
    for j in range(0, seq_k, block_size):
        K_j = K[:, :, j:j+block_size, :]      # [batch, heads, block, dim]
        V_j = V[:, :, j:j+block_size, :]
        
        # 在 SRAM 中计算 S_j = Q @ K_j^T * scale
        S_j = torch.matmul(Q, K_j.transpose(-1, -2)) * scale  # [batch, heads, seq_q, block]
        
        # 当前块的行最大值
        m_j = S_j.max(dim=-1, keepdim=True).values  # [batch, heads, seq_q, 1]
        
        # 当前块的 exp(S - m_j)
        P_j = torch.exp(S_j - m_j)  # [batch, heads, seq_q, block]
        
        # 当前块的分母
        l_j = P_j.sum(dim=-1, keepdim=True)  # [batch, heads, seq_q, 1]
        
        # 当前块的未归一化输出
        O_j = torch.matmul(P_j, V_j)  # [batch, heads, seq_q, dim]
        
        # 在线合并
        m_new = torch.maximum(m, m_j)
        
        # 重缩放因子
        alpha = torch.exp(m - m_new)     # 旧块因子
        beta = torch.exp(m_j - m_new)    # 新块因子
        
        l_new = alpha * l + beta * l_j
        O_new = (alpha * l * O + beta * O_j) / l_new.clamp(min=1e-8)
        
        # 更新状态
        O = O_new
        l = l_new
        m = m_new
    
    return O
```

### 5.3 实际使用：PyTorch 2.0 内置 FlashAttention

```python
import torch.nn.functional as F

# PyTorch 2.0+ 内置了 FlashAttention
# 通过 scaled_dot_product_attention (SDPA) 自动调用
output = F.scaled_dot_product_attention(
    Q, K, V, 
    attn_mask=None,
    dropout_p=0.0,
    is_causal=True,  # 因果掩码
    scale=1.0 / (dim ** 0.5)
)
# PyTorch 会自动选择 FlashAttention 后端（如果可用）

# 或者使用 context manager 强制启用
from torch.nn.attention import SDPBackend, sdpa_kernel
with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    output = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
```

## 6. 看代码时重点关注什么

### 6.1 重缩放因子 $e^{m - m^{new}}$ 的核心作用

这是 FlashAttention 数学正确性的关键。每当遇到新的块且其最大值 $m_j$ 大于当前全局最大值 $m$ 时，之前累加的所有结果都需要乘以 $e^{m - m^{new}}$（一个小于 1 的因子）来"贬值"。这保证了最终结果与全局 Softmax 完全一致。

### 6.2 第一次迭代的特殊处理

在第一次迭代时，$m = -\infty$，$\ell = 0$，$O = 0$。此时 $e^{m - m^{new}} = e^{-\infty} = 0$，所以旧块的贡献被正确地置为零。代码中需要确保数值不会出现 NaN（如 $0 \times \infty$）。

### 6.3 因果掩码（Causal Mask）的处理

在自回归模型中，注意力需要因果掩码（下三角）。FlashAttention 通过在计算 $S_j$ 时跳过被掩码的位置来实现，而不是显式地构造一个 $N \times N$ 的掩码矩阵。具体来说，对于 $Q$ 的第 $i$ 行，只计算 $j \leq i$ 的 $K_j$ 块。

### 6.4 反向传播的重计算（Recomputation）

FlashAttention 的前向传播不保存中间矩阵 $S$ 和 $A$，因此反向传播时需要**重新计算**它们。这看似浪费，但由于计算速度远快于显存读写，重计算反而比保存中间矩阵更快。这是经典的"用计算换显存"策略。

### 6.5 块大小（Block Size）的选择

块大小需要与 SRAM 容量匹配。对于 A100（SRAM 约 164KB/SM），典型块大小为 64-128。块太小则并行度不足，块太大则超出 SRAM 容量。

## 7. 论文背景与动机

### 7.1 论文出处

FlashAttention 发表于 NeurIPS 2022，论文标题为 *"FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"*，作者为 Tri Dao、Daniel Y. Fu、Stefano Ermon、Atri Rudra、Christopher Ré（斯坦福大学）。

### 7.2 时代背景

2022 年，GPT-3 等大模型已经证明了长序列能力的重要性，但标准注意力的 $O(N^2)$ 显存和计算复杂度成为瓶颈。当时的主流方向是**近似注意力**（如 Linformer、Performer、Sparse Transformer），它们通过降低复杂度来加速，但牺牲了精度。

FlashAttention 走了一条完全不同的路：**不近似，而是优化 IO**。它认识到 GPU 计算已经很快，瓶颈在显存读写。这一洞察改变了整个社区对注意力效率问题的思考方式。

### 7.3 核心贡献

1. 首次提出 IO 感知的精确注意力算法
2. 证明了"不写中间矩阵到 HBM"可以带来 2-4× 加速
3. 使更长的序列（16K-64K）成为可能
4. 完全兼容标准注意力的数学定义，可无缝替换

## 8. 工程实践与调参直觉

### 8.1 何时使用 FlashAttention

- **长序列**（$N > 2048$）：收益最显著
- **显存受限**：FlashAttention 的显存占用为 $O(N)$ 而非 $O(N^2)$
- **训练大模型**：几乎所有现代 LLM 训练都已默认使用

### 8.2 序列长度与块大小的关系

块大小主要影响 SRAM 利用率，与序列长度无直接关系。但更长的序列意味着更多的块迭代，在线 Softmax 的数值稳定性需要关注（尤其是 FP16 精度下）。

### 8.3 与 Dropout 的兼容

FlashAttention 支持注意力 Dropout，但需要在分块计算时使用相同的随机数生成器状态，以确保前向和反向传播的 Dropout 模式一致。

## 9. 常见误区与陷阱

### 9.1 误区：FlashAttention 是近似注意力

**错误**！FlashAttention 是**精确**的，输出与标准注意力完全一致（在数值精度范围内）。它不是近似方法，而是 IO 优化方法。

### 9.2 误区：FlashAttention 降低了计算量

**错误**！FlashAttention 的 FLOPS 与标准注意力相同（都是 $O(N^2 d)$）。它减少的是 **HBM 读写次数**，而非计算量。加速来自减少了显存瓶颈。

### 9.3 陷阱：FP16 下的数值稳定性

在 FP16 精度下，$e^{m - m^{new}}$ 可能下溢为零。实际实现中通常在 FP32 中维护 $m$、$\ell$ 和累加器，确保数值稳定。

### 9.4 陷阱：自定义注意力函数无法使用 FlashAttention

如果你的注意力函数有自定义逻辑（如相对位置偏置、ALiBi 等），需要确保这些偏置可以在分块计算中逐块应用，否则无法直接使用标准 FlashAttention。

## 10. 与其他方法对比

| 方法 | 类型 | 复杂度 | 精度 | 显存 | 适用场景 |
| --- | --- | --- | --- | --- | --- |
| 标准 Attention | 精确 | $O(N^2 d)$ | 精确 | $O(N^2)$ | 短序列 |
| FlashAttention | 精确 (IO优化) | $O(N^2 d)$ | 精确 | $O(N)$ | 通用 |
| Sparse Transformer | 近似 | $O(N\sqrt{N})$ | 近似 | $O(N\sqrt{N})$ | 超长序列 |
| Linformer | 近似 | $O(Nd)$ | 近似 | $O(Nd)$ | 固定长度 |
| Performer | 近似 | $O(Nd)$ | 近似 | $O(Nd)$ | 极长序列 |
| Linear Attention | 近似 | $O(Nd)$ | 近似 | $O(Nd)$ | 因果序列 |

### FlashAttention vs 近似注意力

- **近似注意力**通过降低数学复杂度来加速，但牺牲精度
- **FlashAttention**保持精确计算，通过 IO 优化加速
- 实践中，FlashAttention 几乎完全取代了近似注意力，因为"精确且更快"总是优于"近似且可能更快"

## 11. 扩展阅读

- **原始论文**：Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", NeurIPS 2022
- **在线 Softmax 理论基础**：Milakov & Gimelshein, "Online normalizer calculation for softmax", 2018
- **FlashAttention 官方实现**：https://github.com/Dao-AILab/flash-attention
- **PyTorch SDPA 文档**：https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
- **GPU 内存层级详解**：NVIDIA CUDA Programming Guide - Shared Memory
- **后续工作**：FlashAttention-2（Warp 级并行优化）、FlashAttention-3（针对 H100 架构优化）
- **相关视频**：Tri Dao 的多场技术演讲，详细解释 IO 感知算法设计
