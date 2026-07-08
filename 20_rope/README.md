# 20 RoPE (Rotary Position Embedding)

## 1. 这个模块在做什么

RoPE（Rotary Position Embedding，旋转位置编码）是苏剑明等人在 2021 年提出的位置编码方法，目前是大模型中最主流的位置编码方案（LLaMA、Qwen、Mistral、DeepSeek 等均采用）。与绝对位置编码不同，RoPE 的核心思想是：**将特征维度两两组成复数，通过旋转矩阵将位置信息"乘入"Query 和 Key 向量，使得注意力分数天然只依赖于 Token 之间的相对距离**。

### 1.1 要解决的核心问题

传统位置编码的局限：

| 位置编码类型 | 问题 |
| --- | --- |
| 绝对可学习位置编码 | 无法外推到训练长度之外 |
| 正弦位置编码 | 外推能力有限，且位置信息加在 Embedding 上容易被 LayerNorm 消除 |
| ALiBi | 外推能力强，但只做线性衰减，表达能力有限 |
| T5 相对位置编码 | 需要额外的 bias embedding 表，且实现复杂 |

RoPE 的目标：**在不引入额外可学习参数的前提下，让注意力分数自动成为相对距离的函数，同时支持良好的外推**。

### 1.2 核心思想：用旋转编码位置

将 $d$ 维特征向量看作 $d/2$ 个二维复数。对于位置 $m$，将每个复数对旋转一个与 $m$ 成正比的角度。这样：

- 位置 $m$ 的 Query $q_m$ 被旋转角度 $m\theta$
- 位置 $n$ 的 Key $k_n$ 被旋转角度 $n\theta$
- 它们的内积 $(R_m q)^T (R_n k)$ 自然只依赖于相对角度 $(m-n)\theta$

### 1.3 在大模型中的地位

- **2020**：T5 使用相对位置 bias
- **2021**：RoPE 提出，被 GPT-NeoX、PaLM 等采用
- **2023+**：LLaMA 系列全面采用 RoPE，成为事实标准
- **2024+**：出现 RoPE 的改进版本（如 NTK-aware scaling、YaRN），用于扩展上下文长度到 128K+

## 2. 所需数学知识

| 数学知识 | 在本文中的作用 |
| --- | --- |
| 复数与欧拉公式 | 将二维特征对看作复数，旋转对应乘以 $e^{i\theta}$ |
| 旋转矩阵 | 2D 旋转的矩阵表示，是 RoPE 的核心运算 |
| 内积与旋转的关系 | 证明旋转后内积只依赖相对角度 |
| 频率分配 | 不同维度对使用不同基角 $\theta_i$，类似多尺度分析 |

### 2.1 复数旋转与欧拉公式

一个二维向量 $[x, y]$ 可以看作复数 $z = x + iy$。乘以 $e^{i\theta} = \cos\theta + i\sin\theta$ 等价于在复平面上旋转角度 $\theta$：

$$z' = z \cdot e^{i\theta} = (x + iy)(\cos\theta + i\sin\theta) = (x\cos\theta - y\sin\theta) + i(x\sin\theta + y\cos\theta)$$

对应的矩阵形式：

$$\begin{pmatrix} x' \\ y' \end{pmatrix} = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix} \begin{pmatrix} x \\ y \end{pmatrix}$$

### 2.2 内积的旋转不变性

对于两个向量 $q, k$，分别旋转 $m\theta$ 和 $n\theta$：

$$(R_m q)^T (R_n k) = q^T R_m^T R_n k = q^T R_{n-m} k$$

因为 $R_m^T = R_{-m}$（旋转矩阵的转置等于反向旋转），且 $R_{-m} R_n = R_{n-m}$。这证明了**旋转后的内积只依赖于相对位置 $n - m$**。

### 2.3 多尺度频率分配

RoPE 为第 $i$ 个二维对分配不同的基角频率：

$$\theta_i = 10000^{-2i/d}, \quad i = 0, 1, \dots, d/2-1$$

- $i = 0$：$\theta_0 = 1$（最高频率，旋转最快，捕捉短距离信息）
- $i = d/2 - 1$：$\theta_{d/2-1} \approx 0.0001$（最低频率，旋转最慢，捕捉长距离信息）

这类似于多尺度分析：不同维度对关注不同尺度的位置差异。

## 3. 核心公式

### 3.1 二维旋转

将向量 $x \in \mathbb{R}^d$ 拆分为 $d/2$ 个二维分量 $[x_{2i}, x_{2i+1}]$。对于位置 $m$，第 $i$ 个二维子空间的分量乘以旋转矩阵：

$$R_{\Theta, m} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}$$

### 3.2 完整旋转矩阵

对整个 $d$ 维向量的旋转矩阵 $R_{\Theta, m} \in \mathbb{R}^{d \times d}$ 是 $d/2$ 个 2×2 旋转矩阵的块对角组合：

$$R_{\Theta, m} = \text{diag}\left(R(m\theta_0), R(m\theta_1), \dots, R(m\theta_{d/2-1})\right)$$

其中基角 $\theta_i = 10000^{-2i/d}$。

### 3.3 旋转后的注意力

Query 和 Key 分别旋转：

$$\tilde{q}_m = R_{\Theta, m} q, \quad \tilde{k}_n = R_{\Theta, n} k$$

注意力分数：

$$\text{Score}(m, n) = \tilde{q}_m^T \tilde{k}_n = (R_m q)^T (R_n k) = q^T R_{n-m} k$$

这使自注意力机制天生感知相对距离 $n - m$。

### 3.4 高效计算形式

实际实现中不需要构造完整的 $d \times d$ 稀疏矩阵，而是用逐元素运算：

$$\tilde{x}_{2i} = x_{2i} \cos(m\theta_i) - x_{2i+1} \sin(m\theta_i)$$
$$\tilde{x}_{2i+1} = x_{2i} \sin(m\theta_i) + x_{2i+1} \cos(m\theta_i)$$

等价地，用奇偶拆分：

$$\tilde{x}_{\text{even}} = x_{\text{even}} \odot \cos(m\Theta) - x_{\text{odd}} \odot \sin(m\Theta)$$
$$\tilde{x}_{\text{odd}} = x_{\text{even}} \odot \sin(m\Theta) + x_{\text{odd}} \odot \cos(m\Theta)$$

其中 $\Theta = [\theta_0, \theta_1, \dots, \theta_{d/2-1}]$，$\odot$ 为逐元素乘法。

## 4. 小例子

### 4.1 二维旋转手算

设 $x = [1.0, 0.0]$（指向正x轴的单位向量），$\theta = 30° = \pi/6$：

- 位置 $m = 0$：旋转角 $0°$，$\tilde{x} = [1.0, 0.0]$（不变）
- 位置 $m = 1$：旋转角 $30°$，$\tilde{x} = [\cos 30°, \sin 30°] = [0.866, 0.500]$
- 位置 $m = 2$：旋转角 $60°$，$\tilde{x} = [\cos 60°, \sin 60°] = [0.500, 0.866]$
- 位置 $m = 6$：旋转角 $180°$，$\tilde{x} = [-1.0, 0.0]$（指向负x轴）

### 4.2 相对距离验证

设 $q = [1, 0]$, $k = [1, 0]$, $\theta = \pi/6$：

- $m=2, n=1$（距离 1）：$\text{Score} = \cos((2-1)\theta) = \cos(30°) = 0.866$
- $m=3, n=1$（距离 2）：$\text{Score} = \cos((3-1)\theta) = \cos(60°) = 0.500$
- $m=4, n=1$（距离 3）：$\text{Score} = \cos((4-1)\theta) = \cos(90°) = 0.000$

注意力分数随距离单调递减，且只依赖 $m - n$。

### 4.3 多尺度频率

设 $d = 8$（4 个二维对），频率分配：

| 维度对 $i$ | $\theta_i$ | $m=1$ 时角度 | $m=10$ 时角度 | 捕捉尺度 |
| --- | --- | --- | --- | --- |
| 0 | 1.0 | 57.3° | 573° (2.1圈) | 极短距离 |
| 1 | 0.01 | 0.57° | 5.73° | 中等距离 |
| 2 | 0.0001 | 0.006° | 0.057° | 长距离 |
| 3 | 0.000001 | 0.00006° | 0.00057° | 极长距离 |

高频维度对快速旋转，对短距离敏感；低频维度对缓慢旋转，对长距离敏感。

## 5. PyTorch 实现要点

```python
import torch
import math

def precompute_freqs_cis(head_dim, max_seq_len, theta=10000.0):
    """预计算 RoPE 的频率矩阵"""
    # 频率: theta_i = 10000^(-2i/d)
    freqs = 1.0 / (theta ** (
        torch.arange(0, head_dim, 2).float() / head_dim
    ))  # [head_dim/2]
    # 位置索引
    t = torch.arange(max_seq_len).float()  # [max_seq_len]
    # 外积: [max_seq_len, head_dim/2]
    freqs = torch.outer(t, freqs)
    # 转为复数: cos + i*sin
    freqs_cis = torch.polar(
        torch.ones_like(freqs), freqs
    )  # [max_seq_len, head_dim/2] complex
    return freqs_cis

def apply_rotary_emb(x, freqs_cis):
    """将 RoPE 应用于输入张量
    x: [batch, seq_len, num_heads, head_dim]
    freqs_cis: [seq_len, head_dim/2] complex
    """
    # 将 x 的最后一维两两组成复数
    x_complex = torch.view_as_complex(
        x.float().reshape(*x.shape[:-1], -1, 2)
    )  # [batch, seq, heads, head_dim/2] complex
    
    # 广播乘法（复数乘法 = 旋转）
    freqs_cis = freqs_cis.unsqueeze(0).unsqueeze(2)  # [1, seq, 1, head_dim/2]
    x_rotated = x_complex * freqs_cis  # 复数乘法
    
    # 转回实数
    x_out = torch.view_as_real(x_rotated).flatten(-2)
    return x_out.type_as(x)

# 简化版（不使用复数，直接用三角函数）
def apply_rotary_emb_simple(x, cos, sin):
    """简化版 RoPE
    x: [batch, seq_len, num_heads, head_dim]
    cos, sin: [seq_len, head_dim/2]
    """
    x1 = x[..., 0::2]  # 偶数维 [batch, seq, heads, head_dim/2]
    x2 = x[..., 1::2]  # 奇数维
    
    x_rot = torch.zeros_like(x)
    x_rot[..., 0::2] = x1 * cos - x2 * sin
    x_rot[..., 1::2] = x1 * sin + x2 * cos
    return x_rot
```

## 6. 看代码时重点关注什么

- **成对旋转**：旋转是在特征维度上**成对（Pairwise）**进行的。维度 $0$ 和 $1$ 组成复数旋转，维度 $2$ 和 $3$ 组成复数旋转，以此类推。
- **只作用于 Q 和 K**：RoPE 只旋转 Query 和 Key，**不旋转 Value**。因为注意力分数 $Q^T K$ 需要包含位置信息，而 Value 只是加权求和的内容。
- **预计算优化**：$\cos$ 和 $\sin$ 值可以预计算并缓存，推理时只需查表，开销极小。
- **复数乘法的高效实现**：PyTorch 的 `torch.view_as_complex` + `torch.polar` 可以利用 GPU 的复数运算加速。
- **上下文长度扩展**：RoPE 的外推能力可以通过 NTK-aware scaling 或 YaRN 等方法进一步增强，将训练长度 4K 扩展到推理长度 128K+。
- **与 ALiBi 的区别**：ALiBi 在注意力分数上加线性偏置，RoPE 在 Q/K 上乘旋转矩阵。RoPE 的优势是更灵活的多尺度建模，ALiBi 的优势是更简单且外推更稳定。
