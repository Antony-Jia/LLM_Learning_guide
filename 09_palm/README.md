# 09 PaLM (SwiGLU 与并行 Transformer Block)

## 1. 这个模块在做什么

PaLM（Pathways Language Model）是 Google 于 2022 年发布的 **540B 参数**大语言模型。它在标准 Transformer Decoder 架构上做了两项核心架构改动，并依赖 Google 的 Pathways 系统在 6144 块 TPU 上高效训练。本章节聚焦其中两个最具教学价值的架构创新：

1. **SwiGLU 激活函数**：用门控线性单元（Gated Linear Unit, GLU）结合 Swish 激活，替代传统 FFN 中的 GELU/ReLU。它在几乎不增加推理成本的情况下显著提升了模型表现，此后成为 LLaMA、Mistral、PaLM 等几乎所有现代大模型的 FFN 默认激活。

2. **并行 Transformer Block（Parallel Transformer Block）**：将 Self-Attention 子层与 Feed-Forward 子层从传统的**串行**改为**并行**——两者共享同一个 LayerNorm 输出，各自计算后把残差相加。这减少了流水线气泡、提升了 TPU/TPU-pod 的并行效率，在大规模分布式训练中显著加速。

PaLM 要解决的问题：
- **激活函数的表达力与平滑性**：ReLU 稀疏但不平滑，GELU 平滑但无门控选择性。SwiGLU 引入"门控"机制，让网络能动态选择哪些特征通过，提升表达力。
- **大规模训练的通信与流水线效率**：传统串行 Block 中，FFN 必须等 Attention 算完才能开始，造成流水线等待。并行 Block 让两者同时进行，减少气泡。

在 Transformer 发展史中的位置：
- PaLM 是**现代 FFN 架构的定型者之一**：SwiGLU + RMSNorm + RoPE 这套组合（LLaMA 架构）的 FFN 部分直接来自 PaLM 推广的 SwiGLU。
- 并行 Block 的思想后被 GPT-J、PaLM、Grok 等采用，是"为硬件设计架构"的典范——架构创新不只是数学，还要匹配底层硬件拓扑。

核心思想一句话：**用门控激活（SwiGLU）提升 FFN 的选择性表达，用并行残差（Parallel Block）匹配大规模张量并行的硬件特性，二者共同把 Transformer 的"性价比"推向新高度。**

## 2. 所需数学知识

| 数学概念 | 在本文中的作用 |
| --- | --- |
| 门控线性单元（GLU） | SwiGLU 的基础：用两个线性投影之一作为"门"乘以另一个，实现特征选择 |
| Swish / SiLU 激活 | 平滑、非单调、有下界无上界的激活函数，作为 GLU 的门控非线性 |
| Sigmoid 函数 | Swish 的组成部分 $\sigma(\beta x)$，提供平滑的 0-1 门控 |
| 逐元素乘积（Hadamard 积） | GLU 中门控向量与值向量的逐元素相乘 $\otimes$ |
| 残差连接 | 并行 Block 用 $y=x+\text{Attn}(\text{LN}(x))+\text{FFN}(\text{LN}(x))$，理解残差是理解并行的前提 |
| LayerNorm | 并行 Block 中 Attn 与 FFN 共享同一个 LN(x)，理解归一化位置对梯度的影响 |
| 矩阵串行 vs 并行加法 | 串行 $y=x+\text{FFN}(x+\text{Attn}(x))$ vs 并行 $y=x+\text{Attn}(x)+\text{FFN}(x)$，理解计算图差异 |

**逐一解释**：

- **GLU**：传统 FFN 是 $x\mapsto \sigma(xW_1)W_2$（先投影、激活、再投影）。GLU 改为 $x\mapsto (\sigma(xW)\otimes xV)W_2$，其中 $W$ 和 $V$ 是两个独立投影。$\sigma(xW)$ 是"门"，值在 0~1（若 $\sigma$ 是 sigmoid）或可正可负（若用 Swish），逐元素乘以 $xV$ 决定哪些特征通过。这给网络一个**动态选择**的能力。
- **Swish / SiLU**：$\text{Swish}_\beta(x)=x\sigma(\beta x)$。当 $\beta=1$ 时即 SiLU（Sigmoid Linear Unit），PyTorch 中为 `F.silu`。它平滑、非单调、对负值有小幅负输出（非完全截断），梯度处处非零，优于 ReLU 的"硬截断"。
- **Sigmoid**：$\sigma(z)=1/(1+e^{-z})$，把任意实数压到 (0,1)，是门控的原型。Swish 用它构造平滑门。
- **Hadamard 积 $\otimes$**：两个同形状向量的逐元素相乘。门控的本质就是逐元素调制。
- **残差连接**：$y=x+f(x)$ 让梯度直通，是深层 Transformer 可训练的关键。并行 Block 把两个残差支路合并为一路相加。
- **LayerNorm**：归一化激活的均值方差，稳定训练。并行 Block 中 Attn 和 FFN 共享一个 LN，意味着它们看到相同的归一化输入，互不依赖对方的输出。
- **计算图串行 vs 并行**：串行有数据依赖（FFN 依赖 Attn 输出），并行无依赖（两者都只依赖 LN(x)），因此可同时计算。

## 3. 核心公式

### 3.1 Swish 激活函数

$$
\text{Swish}_\beta(x)=x\cdot\sigma(\beta x)=\frac{x}{1+e^{-\beta x}}
$$

- $\beta$：可学习或固定的缩放参数。$\beta\to\infty$ 时退化为 ReLU；$\beta=0$ 时退化为 $x/2$（线性）。
- PaLM / LLaMA 中通常取 $\beta=1$，即 SiLU：$\text{SiLU}(x)=x\sigma(x)$。

**性质**：
- 平滑（处处可导），梯度处处非零，优于 ReLU 的零梯度区。
- 非单调：对负 $x$ 有小幅负输出（如 $x=-1$ 时 $\text{SiLU}(-1)\approx-0.279$），保留部分负信息。
- 有下界（约 $-0.278$ when $\beta=1$）、无上界。

### 3.2 GLU（门控线性单元）

原始 GLU（Dauphin et al., 2017）：

$$
\text{GLU}(x)=\left(\sigma(xW)\otimes xV\right)
$$

- $W,V\in\mathbb{R}^{d\times d_{\text{ff}}}$：两个独立的第一层投影矩阵。
- $\sigma$：门控非线性（原论文用 sigmoid）。
- $\otimes$：逐元素乘。
- **直觉**：$xV$ 是"值"通道，$xW$ 经 $\sigma$ 后是"门"通道（0~1），逐元素相乘决定每个维度是否通过。相比普通 FFN 的"先激活再投影"，GLU 多了一个**动态选择**维度。

### 3.3 SwiGLU

SwiGLU 把 GLU 的门控非线性从 sigmoid 换成 Swish：

$$
\boxed{\;\text{SwiGLU}(x)=\left(\text{Swish}_1(xW)\otimes xV\right)W_2\;}
$$

- $W,V\in\mathbb{R}^{d_{\text{model}}\times d_{\text{ff}}}$：第一层的两个投影。
- $W_2\in\mathbb{R}^{d_{\text{ff}}\times d_{\text{model}}}$：第二层投影，把中间维度映回 $d_{\text{model}}$。
- $\text{Swish}_1(xW)=xW\otimes\sigma(xW)$。

展开后 SwiGLU 的门控是**双重 Swish**：

$$
\text{SwiGLU}(x)=\Big((xW)\otimes\sigma(xW)\Big)\otimes(xV)\,W_2
$$

即先对 $xW$ 做 Swish（得到一个可正可负的门），再与 $xV$ 逐元素乘，最后投影回。门值不再限于 (0,1)，而是可正可负，表达力更强。

**参数量对比**：
- 传统 FFN：$W_1\in\mathbb{R}^{d\times d_{\text{ff}}}$，$W_2\in\mathbb{R}^{d_{\text{ff}}\times d}$，参数量 $2\,d\,d_{\text{ff}}$。
- SwiGLU：$W,V\in\mathbb{R}^{d\times d_{\text{ff}}}$，$W_2\in\mathbb{R}^{d_{\text{ff}}\times d}$，参数量 $3\,d\,d_{\text{ff}}$——多了一个投影 $V$。

为保持总参数量与传统 FFN 相当，通常把 $d_{\text{ff}}$ 缩小为原来的 $\frac{2}{3}$：

$$
d_{\text{ff}}^{\text{SwiGLU}}=\frac{2}{3}d_{\text{ff}}^{\text{传统}}
$$

这样 $3d\cdot\frac{2}{3}d_{\text{ff}}=2d\,d_{\text{ff}}$，参数量持平。LLaMA 等即采用此约定（且常取整到 256 的倍数）。

### 3.4 并行 Transformer Block

**传统串行 Block（Pre-LN）**：

$$
y=x+\text{FFN}\Big(\text{LN}\big(x+\text{Attn}(\text{LN}(x))\big)\Big)
$$

展开看，FFN 的输入依赖 Attn 的输出，存在数据依赖，必须串行计算。

**PaLM 并行 Block**：

$$
\boxed{\;y=x+\text{Attn}\big(\text{LN}(x)\big)+\text{FFN}\big(\text{LN}(x)\big)\;}
$$

- Attn 和 FFN 都以 $\text{LN}(x)$ 为输入，**互不依赖**，可同时计算。
- 两个支路输出直接相加到残差流 $x$。

**直觉**：把残差流想象成一条"总线"，传统 Block 是"先经 Attn 模块写入总线，再经 FFN 模块读取-写入总线"；并行 Block 是"Attn 和 FFN 同时从总线读取、同时写入总线"。后者减少了一级串行依赖。

**代价**：并行 Block 在小规模或某些任务上可能略损精度（因为 Attn 和 FFN 不再级联精炼），但在大规模（如 540B）下实验显示精度几乎无损，而训练效率显著提升。

### 3.5 计算量与通信分析

设 Attn 与 FFN 的 FLOPs 分别为 $F_{\text{attn}}$、$F_{\text{ffn}}$。
- 串行：墙钟时间 $\propto F_{\text{attn}}+F_{\text{ffn}}$（必须顺序执行）。
- 并行：若硬件能同时跑两者，墙钟时间 $\propto\max(F_{\text{attn}},F_{\text{ffn}})$。由于 FFN 通常占 ~2/3 FLOPs，并行后墙钟约降至原来的 $\max(1/3,2/3)=2/3$，即**理论加速 ~1.5×**（在流水线/张量并行充分填充时）。

## 4. 小例子

### 4.1 SwiGLU 手算

设 $d_{\text{model}}=4$，$d_{\text{ff}}=4$（为手算方便，实际会缩小），输入 $x=\begin{bmatrix}1&-2&0&3\end{bmatrix}$。

简化设 $W=V=I$（单位阵），$W_2=I$，则：

$$
xW=x=\begin{bmatrix}1&-2&0&3\end{bmatrix}
$$

Swish（$\beta=1$）逐元素：

- $\text{SiLU}(1)=1\cdot\sigma(1)=1\cdot0.731=0.731$
- $\text{SiLU}(-2)=-2\cdot\sigma(-2)=-2\cdot0.119=-0.238$
- $\text{SiLU}(0)=0\cdot\sigma(0)=0$
- $\text{SiLU}(3)=3\cdot\sigma(3)=3\cdot0.953=2.858$

门控向量 $\text{Swish}(xW)=\begin{bmatrix}0.731&-0.238&0&2.858\end{bmatrix}$。

值向量 $xV=x=\begin{bmatrix}1&-2&0&3\end{bmatrix}$。

逐元素乘（Hadamard 积）：

$$
\text{Swish}(xW)\otimes xV=\begin{bmatrix}0.731\times1&(-0.238)\times(-2)&0\times0&2.858\times3\end{bmatrix}
=\begin{bmatrix}0.731&0.476&0&8.574\end{bmatrix}
$$

最后 $W_2=I$，输出即上式。

**解读**：
- 第 2 维 $x=-2$（负值），传统 ReLU 会直接截断为 0；SwiGLU 中门 $=-0.238$（小幅负），乘以值 $-2$ 得 $+0.476$——保留了负值信息并翻转符号，体现门控的动态选择性。
- 第 4 维 $x=3$（强正值），门 $=2.858$（接近通过），乘以值 3 得 8.574——强特征被放大。
- 第 3 维 $x=0$，门=0，输出 0——零输入自然被屏蔽。

### 4.2 并行 Block 手算

设 $x=\begin{bmatrix}1&1\end{bmatrix}$，$\text{LN}(x)\approx x$（简化），$\text{Attn}(x)=\begin{bmatrix}0.5&-0.5\end{bmatrix}$，$\text{FFN}(x)=\begin{bmatrix}0.2&0.3\end{bmatrix}$。

**串行**：
$$
x_1=x+\text{Attn}(x)=\begin{bmatrix}1.5&0.5\end{bmatrix}
$$
$$
y=x_1+\text{FFN}(\text{LN}(x_1))\approx\begin{bmatrix}1.5&0.5\end{bmatrix}+\begin{bmatrix}0.2&0.3\end{bmatrix}=\begin{bmatrix}1.7&0.8\end{bmatrix}
$$
（注意 FFN 的输入是 $x_1$，不是 $x$。）

**并行**：
$$
y=x+\text{Attn}(x)+\text{FFN}(x)=\begin{bmatrix}1&1\end{bmatrix}+\begin{bmatrix}0.5&-0.5\end{bmatrix}+\begin{bmatrix}0.2&0.3\end{bmatrix}=\begin{bmatrix}1.7&0.8\end{bmatrix}
$$
（这里 FFN 的输入是 $x$，不是 $x_1$。）

**对比**：本例中两者数值恰好相同（因为 FFN 在 $x$ 和 $x_1$ 上输出巧合相同），但**计算依赖不同**：串行中 FFN 必须等 Attn 完成，并行中两者可同时跑。在大规模分布式训练中，这种依赖差异决定了流水线效率。

## 5. PyTorch 实现要点

### 5.1 SwiGLU 实现

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    """
    SwiGLU FFN:
      out = (SiLU(x @ W1) * (x @ V1)) @ W2
    为保持参数量与传统 FFN 相当，d_ff 取传统的 2/3。
    """
    def __init__(self, d_model, d_ff, bias=False):
        super().__init__()
        # 注意：把两个投影合并到一个 Linear(d_model, 2*d_ff) 可提升效率
        self.wv = nn.Linear(d_model, 2 * d_ff, bias=bias)  # 一次性算出 xW 和 xV
        self.w2 = nn.Linear(d_ff, d_model, bias=bias)

    def forward(self, x):
        # x: [batch, seq, d_model]
        wv = self.wv(x)                       # [batch, seq, 2*d_ff]
        w, v = wv.chunk(2, dim=-1)            # 各 [batch, seq, d_ff]
        gate = F.silu(w)                      # SiLU(w) = w * sigmoid(w)
        h = gate * v                          # 逐元素门控
        return self.w2(h)                     # [batch, seq, d_model]
```

**逐行解释**：
- 把 $W$ 和 $V$ 合并到单个 `Linear(d_model, 2*d_ff)` 是常见优化：一次矩阵乘比两次更高效（尤其在大维度下），再 `chunk` 拆分。
- `F.silu` 即 $\text{SiLU}(x)=x\sigma(x)$，等价于 $\text{Swish}_1$。
- `gate * v` 是 Hadamard 积，PyTorch 中 `*` 即逐元素乘。
- `bias=False` 是现代大模型惯例（LLaMA 等），略省参数与计算。

### 5.2 并行 Transformer Block 实现

```python
class ParallelTransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x):
        # 并行：Attn 和 FFN 共享同一个 LN(x)
        h = self.ln(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        ffn_out = self.ffn(h)
        return x + attn_out + ffn_out   # 两个支路相加到残差流
```

**对比串行实现**：

```python
class SerialTransformerBlock(nn.Module):
    # ... 同上 __init__ ...
    def forward(self, x):
        h1 = self.ln(x)
        attn_out, _ = self.attn(h1, h1, h1, need_weights=False)
        x = x + attn_out                      # 先写回残差流
        h2 = self.ln(x)                       # FFN 的 LN 依赖更新后的 x
        ffn_out = self.ffn(h2)
        return x + ffn_out
```

**关键差异**：串行中 `self.ln(x)` 调用了两次（分别在 Attn 前和 FFN 前），且第二次的输入是 Attn 更新后的 $x$；并行中只调用一次 `self.ln(x)`，Attn 和 FFN 共享其输出。

### 5.3 d_ff 缩放约定

```python
def swiglu_d_ff(traditional_d_ff):
    # 保持参数量持平：3 * d * d_ff_new = 2 * d * d_ff_old
    d_ff_new = int(2 / 3 * traditional_d_ff)
    # 向上取整到 64 或 256 的倍数（硬件友好）
    multiple = 256
    d_ff_new = ((d_ff_new + multiple - 1) // multiple) * multiple
    return d_ff_new
```

## 6. 看代码时重点关注什么

1. **两个投影是否合并**：高效实现把 $W,V$ 合并为一个 `Linear(2*d_ff)`，看代码时注意 `chunk` 拆分的位置。
2. **d_ff 是否缩小到 2/3**：若 SwiGLU 的 $d_{\text{ff}}$ 仍用传统值，参数量会比普通 FFN 多 50%，需确认是否刻意为之。
3. **bias 是否关闭**：现代大模型 FFN/投影常 `bias=False`，减少参数与同步开销。
4. **并行 Block 的 LN 共享**：确认 Attn 和 FFN 用的是**同一个** `ln(x)` 输出，而非各自独立的 LN。
5. **并行 Block 的精度影响**：在小模型/小数据上并行可能略损精度，需实验验证；大规模下通常无损。
6. **SwiGLU 的门控方向**：是 `silu(w) * v` 还是 `silu(v) * w`？两者数学等价（对称），但实现要一致。
7. **激活函数命名**：`F.silu` = `F.swish`（PyTorch 中 `silu` 是 `swish` 的别名，$\beta=1$）。不要与 `mish`、`gelu` 混淆。
8. **并行 Block 与张量并行的交互**：并行 Block 特别适合 TPU/GPU 的张量并行（TP），因为 Attn 和 FFN 可分别切分到不同设备同时计算。

## 7. 论文背景与动机

- **PaLM 论文**：Chowdhery et al., *PaLM: Scaling Language Modeling with Pathways*, Google, 2022. https://arxiv.org/abs/2204.02311
- **SwiGLU 出处**：Shazeer, *GLU Variants Improve Transformer*, 2020. https://arxiv.org/abs/2002.05202 （Noam Shazeer 同时是 RMSNorm 的作者，影响深远）。
- **并行 Block 出处**：GPT-J（EleutherAI, 2021）较早采用并行 Block；PaLM 在 540B 规模上验证其有效。
- **时代背景**：2022 年，模型规模迈向千亿，TPU-pod/GPU 集群的通信与流水线成为瓶颈。架构设计开始"为硬件定制"。
- **动机**：
  1. SwiGLU：寻求比 GELU/ReLU 更强的 FFN 激活，门控机制已在 LSTM、Highway Networks 中验证有效。
  2. 并行 Block：减少串行依赖，让 6144 块 TPU 的流水线气泡最小化。
- **结果**：PaLM 540B 在 BIG-bench 等基准上达 SOTA；SwiGLU 被后续 LLaMA、Mistral、Falcon 等普遍采用，成为事实标准。

## 8. 工程实践与调参直觉

- **SwiGLU 几乎总是优于 GELU**：在同等参数量下，SwiGLU 的验证损失通常更低。若无特殊原因，新模型默认用 SwiGLU。
- **d_ff 缩放**：换 SwiGLU 时务必把 $d_{\text{ff}}$ 缩到 2/3 并取整到硬件友好倍数（如 256），否则参数量与基线不可比。
- **并行 Block 的适用规模**：在 >1B 或分布式训练中收益明显；在单卡小模型上收益有限甚至略损，需权衡。
- **并行 Block 与 RoPE/RMSNorm 搭配**：现代架构（LLaMA 系）常用 RMSNorm + RoPE + SwiGLU，但 LLaMA 用串行 Block；GPT-J、PaLM、Grok 用并行 Block。选择取决于硬件与精度权衡。
- **门控激活的数值稳定性**：SwiGLU 的门可负，乘积可能放大数值范围，需配合合理的初始化与可选的 RMSNorm 稳定。
- **合并投影提升效率**：把 $W,V$ 合并为一次 `Linear(2*d_ff)` 在大维度下可显著减少 kernel 启动开销。
- **推理时 SwiGLU 可融合**：将 `silu + 乘 + 投影` 融合为单个 CUDA kernel（如 FlashLinearAttention 中的做法），进一步加速。

## 9. 常见误区与陷阱

1. **"SwiGLU 就是 Swish"**——错。SwiGLU = Swish 门控的 GLU，多了 $xV$ 投影和门控乘法，参数量是 Swish FFN 的 1.5 倍（若不缩 d_ff）。
2. **"用了 SwiGLU 就不用缩 d_ff"**——会导致参数量比基线多 50%，对比不公平。除非刻意增加容量，否则应缩到 2/3。
3. **"并行 Block 一定更快"**——仅在硬件能真正并行 Attn 与 FFN 时成立；单卡或未充分并行时可能无收益。
4. **"并行 Block 一定无损精度"**——小规模下可能略损，需实验验证。PaLM 在 540B 上验证无损，不代表所有规模都无损。
5. **"门控向量必须在 (0,1)"**——SwiGLU 用 Swish（可负），不是 sigmoid。门可负是其表达力更强的原因。
6. **"SiLU 和 Swish 是不同函数"**——SiLU 是 Swish 在 $\beta=1$ 的特例，PyTorch `F.silu` 即此。
7. **"并行 Block 的两个 LN 是独立的"**——错，标准实现共享一个 LN(x)。
8. **"SwiGLU 的两个投影 W 和 V 可以共享"**——若共享则退化为普通 Swish FFN，失去门控意义。必须独立。

## 10. 与其他方法对比

| 维度 | ReLU FFN | GELU FFN | SwiGLU FFN | GeGLU | ReGLU |
| --- | --- | --- | --- | --- | --- |
| 激活 | ReLU（硬截断） | GELU（平滑） | Swish 门控 | GELU 门控 | ReLU 门控 |
| 第一层投影数 | 1 ($W_1$) | 1 | 2 ($W,V$) | 2 | 2 |
| 门控 | 无 | 无 | Swish | GELU | ReLU |
| 门值范围 | — | — | 可正可负 | 可正可负 | $\ge 0$ |
| 平滑性 | 不平滑 | 平滑 | 平滑 | 平滑 | 不平滑 |
| 参数量（不缩 d_ff） | $2d\,d_{\text{ff}}$ | $2d\,d_{\text{ff}}$ | $3d\,d_{\text{ff}}$ | $3d\,d_{\text{ff}}$ | $3d\,d_{\text{ff}}$ |
| 经验表现 | 基线 | 略优于 ReLU | 通常最优 | 接近 SwiGLU | 略逊于 SwiGLU |
| 采用模型 | 早期 BERT/GPT | BERT/GPT-2 | LLaMA/PaLM/Mistral | 部分实验 | 少见 |

**Block 结构对比**：

| 维度 | 串行 Pre-LN Block | 并行 Block (PaLM/GPT-J) |
| --- | --- | --- |
| 公式 | $x+\text{FFN}(\text{LN}(x+\text{Attn}(\text{LN}(x))))$ | $x+\text{Attn}(\text{LN}(x))+\text{FFN}(\text{LN}(x))$ |
| 数据依赖 | FFN 依赖 Attn 输出 | 无依赖，可并行 |
| LN 调用次数 | 2 | 1 |
| 墙钟效率 | 基线 | ~1.5×（硬件并行时） |
| 精度 | 基线 | 大规模下几乎无损 |
| 采用模型 | LLaMA、GPT-2/3 | PaLM、GPT-J、Grok |

**要点**：SwiGLU 在激活函数维度胜出；并行 Block 在结构维度胜出。二者可同时使用（PaLM 即如此），但 LLaMA 选择了 SwiGLU + 串行 Block，说明并非所有组合都最优，需结合硬件与任务验证。

## 11. 扩展阅读

- **PaLM 论文**：Chowdhery et al., 2022. https://arxiv.org/abs/2204.02311
- **SwiGLU 出处**：Shazeer, *GLU Variants Improve Transformer*, 2020. https://arxiv.org/abs/2002.05202
- **GLU 原始论文**：Dauphin et al., *Language Modeling with Gated Convolutional Networks*, 2017.
- **Swish 论文**：Ramachandran et al., *Searching for Activation Functions*, 2017.
- **GPT-J 并行 Block**：EleutherAI GPT-J 技术报告，较早采用并行结构。
- **LLaMA 架构**：Touvron et al., 2023. 采用 SwiGLU + RMSNorm + RoPE，是理解 SwiGLU 工程影响的最佳配套。
- **FlashLinearAttention / FLA**：现代 SwiGLU 融合 kernel 实现，展示推理优化。
