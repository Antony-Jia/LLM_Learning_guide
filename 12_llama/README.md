# 12 LLaMA

## 1. 这个模块在做什么

LLaMA（Large Language Model Meta AI）是 Meta AI 于 2023 年 2 月发布的开源大语言模型系列，它并非某一项单一技术的发明，而是将近年来 Transformer 架构改进的"集大成者"。它的出现标志着开源大模型生态的真正起飞——此后 Alpaca、Vicuna、CodeLlama、Chinese-LLaMA 等数十个衍生模型几乎都建立在 LLaMA 架构之上。

LLaMA 的核心贡献不在于提出全新结构，而在于**把三大已知的改进点融合进一个干净、可复现、训练稳定的现代 Transformer 架构**中，这三大改进分别是：

1. **RMSNorm（Root Mean Square Normalization，均方根归一化）**：替代传统的 LayerNorm，去掉"减均值"步骤，只做方差归一化，从而减少约 $7\%\sim64\%$ 的归一化计算时间，同时保持甚至略优于 LayerNorm 的精度。
2. **SwiGLU（Swish-Gated Linear Unit）激活函数**：替代传统的 ReLU/GELU，在 FFN（前馈网络）中引入门控机制。配合将隐藏层维度从 $4d$ 调整为 $\frac{2}{3} \times 4d$ 以保持参数量相当。
3. **RoPE（Rotary Position Embedding，旋转位置编码）**：替代绝对位置编码或可学习位置编码，将位置信息以旋转矩阵的方式注入到 Query 和 Key 向量中，使得相对位置关系天然蕴含在注意力内积中，并具备良好的长度外推能力。

此外，LLaMA 还采用了 **Pre-Norm** 结构（归一化在注意力/FFN 之前而非之后）、**PaLM 风格的 FFN**、使用 **AdamW 优化器** 与 **cosine 学习率调度**、训练上下文长度 2048（LLaMA-1）/4096（LLaMA-2）等工程细节。

在 Transformer 发展史中，LLaMA 的位置可以概括为：**GPT 系列证明了"Decoder-only + 大数据 + 大算力"的路线可行，而 LLaMA 则把这条路线的工程细节开源化、标准化，成为后续几乎所有开源模型的事实基线**。理解 LLaMA 的每一个组件，就等于理解了 2023 年以后主流大模型的标准架构。

## 2. 所需数学知识

| 数学知识 | 在本文中的作用 |
| --- | --- |
| 均方根 (RMS, Root Mean Square) | 用于 RMSNorm，对特征维度做缩放标准化，省去减均值步骤 |
| 期望与方差 | 理解为什么 RMSNorm 可以省略均值中心化而仍能稳定训练 |
| Swish 激活函数 $\text{swish}(x) = x \cdot \sigma(\beta x)$ | 构成 SwiGLU 的非线性部分 |
| 门控线性单元 (GLU) | 理解 FFN 中"门控"如何动态调节信息通过比例 |
| 复数与欧拉公式 $e^{i\theta} = \cos\theta + i\sin\theta$ | 理解 RoPE 将位置编码为旋转角的核心数学工具 |
| 旋转矩阵 | RoPE 在二维平面上的几何表示，推广到高维即分块对角旋转 |
| 内积与正交变换不变性 | 证明 RoPE 下 $q_m^T k_n$ 只依赖相对位置 $m-n$ |
| 矩阵分块对角 | 将二维旋转推广到 $d$ 维向量的分块旋转实现 |

### 2.1 均方根 (RMS) 的直觉

给定向量 $x \in \mathbb{R}^d$，其 RMS 定义为：

$$\text{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2}$$

它衡量的是向量的"平均能量"（二次度量）。在 RMSNorm 中，我们用 RMS 作为归一化分母，将向量缩放到单位能量尺度，再用可学习参数 $\gamma$ 恢复尺度。与 LayerNorm 相比，它省去了 $\mu = \frac{1}{d}\sum x_i$ 的计算和减法，在硬件上更友好。

### 2.2 Swish 与 GLU 的组合

Swish 是一个光滑非单调函数：$\text{swish}(x) = x \cdot \sigma(\beta x)$，当 $\beta=1$ 时即 $\text{SiLU}(x) = x\sigma(x)$。GLU 的思想是用一个分支的 sigmoid 输出作为"门"来控制另一个分支的通过量。SwiGLU 就是把 GLU 中的 sigmoid 替换为 Swish。

### 2.3 复数旋转与 RoPE

在复平面上，乘以 $e^{i\theta}$ 等价于将向量逆时针旋转 $\theta$ 角度。RoPE 正是利用这一点：把 Query/Key 向量两两分组视为复数，对第 $m$ 个位置的向量乘以 $e^{im\theta_i}$（$\theta_i$ 是该维度对的位置频率），从而把"绝对位置 $m$"编码为"旋转角度 $m\theta_i$"。两个旋转后的复数内积只与角度差 $(m-n)\theta_i$ 有关，因此注意力分数天然只依赖相对位置。

## 3. 核心公式

### 3.1 RMSNorm

RMSNorm 的计算分为两步。第一步计算均方根：

$$\text{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}$$

其中 $\epsilon$ 是防止除零的小常数（通常 $10^{-6}$）。第二步做归一化并施加可学习缩放：

$$\bar{x}_i = \frac{x_i}{\text{RMS}(x)}, \qquad y_i = \gamma_i \bar{x}_i$$

**与 LayerNorm 的对比**：LayerNorm 先减均值再除标准差：

$$\text{LN}(x)_i = \gamma_i \frac{x_i - \mu}{\sqrt{\frac{1}{d}\sum_j (x_j-\mu)^2 + \epsilon}} + \beta_i$$

RMSNorm 去掉了 $\mu$ 和 $\beta$（偏移项）。论文作者 Zhang & Sennrich（2019）通过实验证明：**归一化的核心作用在于稳定方尺度，而非中心化**，因此去掉均值项几乎不影响效果，但显著降低计算量。

### 3.2 SwiGLU 前馈网络

传统 FFN 为 $\text{FFN}(x) = W_2 \cdot \text{ReLU}(W_1 x)$。LLaMA 采用 SwiGLU：

$$\text{FFN}_{\text{SwiGLU}}(x) = W_2 \cdot \big( \text{SiLU}(W_1 x) \otimes (W_3 x) \big)$$

其中 $\otimes$ 为逐元素乘法，$\text{SiLU}(x) = x\sigma(x)$。这里有三个权重矩阵 $W_1, W_2, W_3$（比传统多一个门控矩阵 $W_3$）。为了保持总参数量与标准 FFN 相当，LLaMA 将中间维度设为 $\frac{2}{3} \times 4d$（并取 256 的倍数）。

**直觉**：$W_3 x$ 产生一个"门控信号"，$W_1 x$ 经过 SiLU 非线性后再与门控相乘，模型可以动态决定哪些特征通道被放大、哪些被抑制。

### 3.3 RoPE 旋转位置编码

设 Query/Key 向量维度为 $d$（偶数），将其分为 $d/2$ 个二维子空间。对位置 $m$，定义频率向量：

$$\theta_i = 10000^{-2i/d}, \quad i = 0, 1, \dots, d/2-1$$

对第 $m$ 个位置的向量 $x \in \mathbb{R}^d$，RoPE 将其第 $(2i, 2i+1)$ 维视为一个二维平面，施加旋转角 $m\theta_i$：

$$\begin{pmatrix} x_{2i}' \\ x_{2i+1}' \end{pmatrix} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}$$

等价的复数形式为：$x_{2i}' + i\,x_{2i+1}' = (x_{2i} + i\,x_{2i+1}) \cdot e^{im\theta_i}$。

**关键性质证明**：设 $q_m, k_n$ 分别为位置 $m, n$ 的 Query 和 Key，经 RoPE 旋转后为 $\tilde{q}_m, \tilde{k}_n$。其内积：

$$\tilde{q}_m^T \tilde{k}_n = \text{Re}\left( \sum_i (q_{2i}+iq_{2i+1})(k_{2i}+ik_{2i+1})^* e^{i(m-n)\theta_i} \right)$$

可见内积只依赖相对位置 $m-n$，这正是 RoPE 相对位置编码能力的数学根源。

### 3.4 整体前向流程

LLaMA 一个 Decoder 层的前向传播（Pre-Norm）：

$$h = x + \text{Attn}(\text{RMSNorm}(x))$$
$$out = h + \text{FFN}_{\text{SwiGLU}}(\text{RMSNorm}(h))$$

其中 Attn 使用 RoPE 编码的 Q/K 和 causal mask。

## 4. 小例子

### 4.1 RMSNorm 手算

设某 token 的表征向量 $x = [3.0, 4.0]$，$d=2$，$\epsilon=0$，$\gamma=[1.0, 1.0]$：

1. 均方和：$3^2 + 4^2 = 9 + 16 = 25$
2. 均值平方：$25 / 2 = 12.5$
3. 均方根：$\text{RMS} = \sqrt{12.5} \approx 3.5355$
4. 归一化：$\bar{x} = [3.0/3.5355, 4.0/3.5355] \approx [0.8486, 1.1314]$
5. 缩放（$\gamma=1$）：$y \approx [0.8486, 1.1314]$

验证：归一化后向量的 RMS 应为 1：$\sqrt{(0.8486^2 + 1.1314^2)/2} = \sqrt{(0.720+1.280)/2} = \sqrt{1.0} = 1$ ✓

### 4.2 SwiGLU 手算

设 $x = [1.0, 2.0]$，$W_1 = \begin{pmatrix}1 & 0\\0 & 1\end{pmatrix}$，$W_3 = \begin{pmatrix}1 & 0\\0 & 1\end{pmatrix}$，$W_2 = \begin{pmatrix}1 & 1\end{pmatrix}$：

1. $W_1 x = [1.0, 2.0]$，$\text{SiLU}([1, 2]) = [1\cdot\sigma(1), 2\cdot\sigma(2)] \approx [0.731, 1.762]$
2. $W_3 x = [1.0, 2.0]$（门控信号）
3. 逐元素乘：$[0.731 \times 1.0, 1.762 \times 2.0] = [0.731, 3.524]$
4. $W_2$ 投影：$0.731 + 3.524 = 4.255$

对比 ReLU FFN：$\text{ReLU}([1,2]) = [1,2]$，$W_2[1,2]=3$。SwiGLU 通过门控让输出更大且更平滑。

### 4.3 RoPE 手算

设 $d=2$（仅一对），$\theta_0 = 1$（简化），位置 $m=2$ 的 Query $q = [1, 0]$：

旋转角 $\phi = m\theta = 2 \text{ rad} \approx 114.59°$：
- $\cos(2) \approx -0.416$，$\sin(2) \approx 0.909$
- $\tilde{q} = [1 \times (-0.416) - 0 \times 0.909, \; 1 \times 0.909 + 0 \times (-0.416)] = [-0.416, 0.909]$

位置 $n=0$ 的 Key $k=[1,0]$，旋转角 $0$，$\tilde{k}=[1,0]$。

注意力分数：$\tilde{q}^T \tilde{k} = -0.416 \times 1 + 0.909 \times 0 = -0.416$。

若 $n=1$，$\tilde{k} = [\cos 1, \sin 1] \approx [0.540, 0.841]$，分数 $= -0.416\times0.540 + 0.909\times0.841 \approx -0.225 + 0.765 = 0.540 = \cos(2-1) = \cos 1$ ✓

这验证了注意力分数 $= \cos(m-n)$，只依赖相对位置。

## 5. PyTorch 实现要点

### 5.1 RMSNorm

```python
import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))  # gamma, 初始化为1

    def forward(self, x):
        # x: (batch, seq, dim)
        # 计算均方：沿最后一维取均值
        variance = x.pow(2).mean(-1, keepdim=True)       # (batch, seq, 1)
        # 归一化：x / sqrt(var + eps)，用 rsqrt 加速
        x_normed = x * torch.rsqrt(variance + self.eps)  # (batch, seq, dim)
        # 施加可学习缩放
        return x_normed * self.weight                     # (batch, seq, dim)
```

逐行解释：
- `x.pow(2)`：对每个元素平方，即 $x_i^2$。
- `.mean(-1, keepdim=True)`：沿特征维取均值，得到 $\frac{1}{d}\sum x_i^2$。
- `torch.rsqrt`：计算 $1/\sqrt{\cdot}$，比先 `sqrt` 再除法更快。
- `self.weight`：即 $\gamma$，形状 `(dim,)`，广播到 `(batch, seq, dim)`。

### 5.2 SwiGLU FFN

```python
class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        # hidden_dim 通常取 (2/3)*4*dim 并对齐到 256 的倍数
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)  # gate projection
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)  # down projection
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)  # up projection
        self.swish = nn.SiLU()  # SiLU(x) = x * sigmoid(x)

    def forward(self, x):
        # x: (batch, seq, dim) -> (batch, seq, hidden)
        return self.w2(self.swish(self.w1(x)) * self.w3(x))
```

### 5.3 RoPE

```python
def precompute_freqs_cis(dim, max_seq_len, theta=10000.0):
    # 频率向量 theta_i = 10000^(-2i/d), i=0..d/2-1
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[:dim//2].float() / dim))
    t = torch.arange(max_seq_len).float()          # 位置 m
    freqs = torch.outer(t, freqs)                  # (max_seq_len, d/2)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # 复数 e^{i*m*theta}
    return freqs_cis

def apply_rotary_emb(x, freqs_cis):
    # x: (batch, seq, dim) -> 视为复数 (batch, seq, d/2)
    x_ = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    # 旋转：逐元素复数乘法
    x_out = torch.view_as_real(x_ * freqs_cis).flatten(-2)
    return x_out.type_as(x)
```

### 5.4 完整 Decoder 层组装

```python
class LlamaDecoderLayer(nn.Module):
    def __init__(self, dim, n_heads, hidden_dim, max_seq_len):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        # 实际中 attn 内部会注入 RoPE
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, hidden_dim)

    def forward(self, x, freqs_cis):
        h = x + self.attn(self.norm1(x), ..., RoPE=freqs_cis)[0]
        out = h + self.ffn(self.norm2(h))
        return out
```

## 6. 看代码时重点关注什么

1. **`torch.rsqrt` 的使用**：它是计算 $1/\sqrt{x}$ 的专用算子，底层融合了平方根与除法，比分开调用快得多。在 RMSNorm 这种高频调用的模块中，这种优化能带来可观加速。
2. **RMSNorm 没有 bias（$\beta$）**：与 LayerNorm 不同，RMSNorm 只有 `weight`（$\gamma$），没有 `bias`。如果你看到某实现里 RMSNorm 有 bias，那不是标准实现。
3. **Pre-Norm 而非 Post-Norm**：LLaMA 在残差连接内部做归一化（`x + Sublayer(Norm(x))`），而非原始 Transformer 的 `Norm(x + Sublayer(x))`。Pre-Norm 训练更稳定，尤其对大模型。
4. **SwiGLU 的三个矩阵**：注意 $W_1, W_2, W_3$ 的维度。$W_1, W_3: d \to h$，$W_2: h \to d$。隐藏维度 $h$ 不是 $4d$ 而是 $\frac{2}{3}\cdot 4d$，因为多了一个矩阵。
5. **RoPE 的实现方式**：官方实现用复数乘法（`torch.view_as_complex`），但很多社区实现用实数三角函数直接构造旋转矩阵。两者数学等价，但复数版本更简洁。
6. **RoPE 的频率预计算**：`freqs_cis` 是预计算的，形状 `(max_seq_len, d/2)`，它与 batch 无关，只需计算一次并缓存。推理时若序列长度超过 `max_seq_len` 需要重新计算或做长度外推（如 NTK-aware scaling）。
7. **无 bias 的 Linear 层**：LLaMA 的所有 `nn.Linear`（包括 Q/K/V/O 投影和 FFN）都不使用 bias，这与原始 Transformer 不同，减少了少量参数且对大模型无明显负面影响。
8. **因果掩码（Causal Mask）**：Decoder-only 模型必须使用下三角掩码，确保位置 $m$ 只能注意到 $\le m$ 的位置。RoPE 不改变这一点，掩码仍需显式施加。

## 7. 论文背景与动机

**论文**：Touvron et al., "LLaMA: Open and Efficient Foundation Language Models", Meta AI, 2023.

**时代背景**：2022 年 GPT-3/3.5 已证明大模型路线可行，但权重闭源、细节不公开。学术界急需一个"可复现的基线"。Meta 的核心观点是：**在足够多的高质量数据上训练（而非单纯追求参数量），较小的模型也能达到顶尖性能**。LLaMA-13B 在多数基准上超过 GPT-3 (175B)，LLaMA-65B 接近 PaLM-540B。

**三大改进的来源**：
- RMSNorm 来自 Zhang & Sennrich (2019) 的 NeurIPS 论文，证明去均值不影响效果。
- SwiGLU 来自 Shazeer (2020) 的 "GLU Variants Improve Transformer"。
- RoPE 来自 Su et al. (2021) 的 RoFormer 论文，由苏剑林提出。

LLaMA 的贡献在于**整合与验证**：在一个统一的开源框架中证明这些改进的组合确实优于传统 GPT 架构。

## 8. 工程实践与调参直觉

1. **RMSNorm 的 $\epsilon$ 选择**：通常用 $10^{-6}$。如果训练中出现 NaN，可以尝试 $10^{-5}$。过大的 $\epsilon$ 会削弱归一化效果。
2. **SwiGLU 隐藏维度计算**：`hidden_dim = int(2/3 * 4 * dim)`，然后向上取整到 256 的倍数。例如 $d=4096$ 时，$4d=16384$，$\frac{2}{3}\times 16384 \approx 10923$，取整到 $11008$。
3. **RoPE 的 $\theta$ 基底**：默认 10000。LLaMA-2 长上下文版本会调整基底（如改为 1000000）以支持更长序列。基底越大，低频维度旋转越慢，长距离衰减更平缓。
4. **上下文长度外推**：RoPE 本身有一定外推能力，但超过训练长度后注意力分数会退化。常见对策：**NTK-aware scaling**（调整频率基底）、**Linear scaling**（将位置缩放因子 $s$ 引入 $\theta_i \to \theta_i/s$）、**YaRN** 等。
5. **学习率与调度**：LLaMA 使用 cosine 衰减，warmup 约 2000 步，峰值学习率 $\sim 3\times 10^{-4}$（7B/13B）或 $1.5\times 10^{-4}$（65B）。
6. **训练稳定性**：Pre-Norm + RMSNorm 组合在大模型训练中非常稳定，很少需要 gradient clipping 之外的技巧。

## 9. 常见误区与陷阱

1. **"RMSNorm 就是 LayerNorm 去掉均值"**——方向对但不完整。RMSNorm 同时去掉了偏移项 $\beta$，且理论上动机不同：RMSNorm 强调"能量归一化"而非"标准化"。
2. **"RoPE 是绝对位置编码"**——错误。RoPE 编码的是绝对位置（通过旋转角 $m\theta$），但其效果是相对的（内积只依赖 $m-n$）。它常被归类为"相对位置编码"。
3. **"SwiGLU 就是 GLU 换激活"**——基本正确，但要注意 SwiGLU 用的是 SiLU 而非 Swish（$\beta=1$ 的 Swish）。论文中两者混用，但实现里都是 SiLU。
4. **"LLaMA 没有位置编码"**——错误。LLaMA 用 RoPE，它是位置编码，只是以旋转方式注入而非加法方式。
5. **"RMSNorm 省了计算所以精度低"**——实验表明 RMSNorm 精度与 LayerNorm 相当甚至略优，因为减少了均值估计的噪声。
6. **RoPE 应用对象搞错**：RoPE 只施加于 Q 和 K，不施加于 V。施加于 V 会导致输出值随位置旋转，破坏信息内容。

## 10. 与其他方法对比

| 特性 | 原始 Transformer | GPT-2/3 | LLaMA |
| --- | --- | --- | --- |
| 归一化 | LayerNorm (Post-Norm) | LayerNorm (Pre-Norm) | RMSNorm (Pre-Norm) |
| 激活函数 | ReLU | GELU | SwiGLU |
| 位置编码 | 正弦绝对 | 可学习绝对 | RoPE 旋转 |
| FFN 矩阵数 | 2 | 2 | 3 |
| Linear bias | 有 | 有 | 无 |
| 上下文长度 | 512 | 1024/2048 | 2048/4096+ |

**与 LLaMA-2 的区别**：LLaMA-2 主要变化是上下文长度增至 4096、使用 GQA（Grouped-Query Attention）减少 KV cache 显存、训练数据更多更干净、引入 RLHF（对话版）。架构层面变化不大。

**与 Mistral/Mixtral 的区别**：Mistral 在 LLaMA 基础上加入 SWA（Sliding Window Attention）和 GQA；Mixtral 进一步引入 MoE（Mixture of Experts）。

## 11. 扩展阅读

- **LLaMA 论文**：Touvron et al., "LLaMA: Open and Efficient Foundation Language Models", 2023.
- **LLaMA-2 技术报告**：Touvron et al., "Llama 2: Open Foundation and Fine-Tuned Chat Models", 2023.
- **RMSNorm**：Zhang & Sennrich, "Root Mean Square Layer Normalization", NeurIPS 2019.
- **SwiGLU**：Shazeer, "GLU Variants Improve Transformer", 2020.
- **RoPE**：Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding", 2021. 博客原文见苏剑林科学空间。
- **长度外推**：NTK-aware scaling, YaRN, LongRoPE 等后续工作。
- **代码参考**：Meta 官方 `llama` 仓库、HuggingFace `transformers` 中 `LlamaModel` 实现。
