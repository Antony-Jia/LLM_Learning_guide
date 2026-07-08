# 22 MQA (Multi-Query Attention)

## 1. 这个模块在做什么

### 1.1 背景与动机

在标准的 Transformer 解码器中，**多头注意力（Multi-Head Attention, MHA）** 是核心组件。每个注意力头都拥有自己独立的 Query、Key、Value 投影矩阵，这意味着在自回归生成（Autoregressive Decoding）过程中，模型需要为每一个头都缓存对应的 Key 和 Value 向量，即所谓的 **KV Cache**。

随着模型规模和上下文长度的增长，KV Cache 的显存占用成为推理瓶颈。例如，一个 175B 参数的模型，在 batch size 为 1、序列长度为 2048 时，KV Cache 就要占用数 GB 显存；当 batch size 增大或序列更长时，显存压力急剧上升。更关键的是，**自回归解码是内存带宽受限（Memory-Bandwidth Bound）的**：每生成一个 token，都要把整个 KV Cache 从 HBM 读进 SRAM 做点积，而实际算力（FLOPS）往往没用满。KV Cache 越大，每步的读写开销越大，生成速度越慢。

### 1.2 核心思想

**Multi-Query Attention (MQA)** 由 Noam Shazeer 于 2019 年提出。其核心思想极其简洁：

> **所有 Query 头共享同一组 Key 和 Value 投影，只保留 Query 的多头性。**

也就是说，模型仍然有 $H$ 个 Query 头，但只有 **1 个** Key 头和 **1 个** Value 头。这样 KV Cache 的体积直接缩减为原来的 $1/H$，极大降低了显存读写量，从而加速自回归生成。

### 1.3 在 Transformer 发展史中的位置

- **MHA (2017)**：标准多头注意力，精度最高但 KV Cache 最大。
- **MQA (2019)**：首次提出共享 KV 以加速推理，但质量有所下降。
- **GQA (2023)**：分组查询注意力，在 MHA 与 MQA 之间取得平衡，成为当前主流（LLaMA 2/3、Mistral 等均采用）。

MQA 是"用精度换速度"的先驱，揭示了 **推理阶段 KV Cache 才是瓶颈** 这一关键洞察，为后续 GQA 奠定了基础。

## 2. 所需数学知识

| 数学知识 | 用途 |
| --- | --- |
| 张量广播 (Broadcasting) | 将单一通道的 Key/Value 沿 Head 轴隐式复制，与多头 Query 完成批内积 |
| 矩阵分块乘法 | 理解多头注意力中每个头独立做 $QK^T$ 的分块计算结构 |
| softmax 归一化 | 注意力权重的归一化，使权重和为 1 |
| 缩放点积 (Scaled Dot-Product) | 除以 $\sqrt{d_k}$ 控制点积方差，防止 softmax 饱和 |
| KV Cache 显存建模 | 量化分析 KV Cache 大小随头数、序列长度、batch 的变化 |

### 2.1 张量广播在 MQA 中的作用

在 MHA 中，$Q, K, V$ 的头维度 $H$ 完全一致，可以直接做批矩阵乘法。在 MQA 中，$K, V$ 的头维度为 1，而 $Q$ 的头维度为 $H$。计算时不需要真正复制 $K, V$，而是利用广播规则：在 Head 维度上，大小为 1 的张量会自动扩展为 $H$，从而与每个 Query 头分别做点积。这种"逻辑复制"避免了物理拷贝的开销。

### 2.2 KV Cache 显存建模

设模型有 $L$ 层，每层 $H$ 个头，头维度 $d_k$，batch size 为 $B$，序列长度为 $S$，每个元素占 $b$ 字节（如 fp16 则 $b=2$）。

MHA 的 KV Cache 大小：
$$\text{Mem}_{\text{MHA}} = 2 \times L \times H \times d_k \times B \times S \times b$$

MQA 的 KV Cache 大小（KV 头数降为 1）：
$$\text{Mem}_{\text{MQA}} = 2 \times L \times 1 \times d_k \times B \times S \times b$$

加速比（显存层面）：
$$\frac{\text{Mem}_{\text{MHA}}}{\text{Mem}_{\text{MQA}}} = H$$

即 KV Cache 缩减为 $1/H$。对于 $H=32$ 的模型，这意味着 32 倍的 KV Cache 压缩。

## 3. 核心公式

### 3.1 MHA 回顾

在标准 MHA 中，输入 $X \in \mathbb{R}^{B \times S \times d_{\text{model}}}$ 经过投影得到：
$$Q = X W_Q \in \mathbb{R}^{B \times S \times d_{\text{model}}}, \quad K = X W_K, \quad V = X W_V$$

然后重塑为多头形式：
$$Q \in \mathbb{R}^{B \times H \times S \times d_k}, \quad K, V \in \mathbb{R}^{B \times H \times S \times d_k}$$

其中 $d_{\text{model}} = H \times d_k$。每个头独立计算注意力：
$$\text{head}_h = \text{softmax}\left(\frac{Q_h K_h^T}{\sqrt{d_k}}\right) V_h$$

拼接后经输出投影：
$$\text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_H) W_O$$

### 3.2 MQA 的公式

MQA 的关键改变：$W_K$ 和 $W_V$ 的输出维度从 $d_{\text{model}}$ 降为 $d_k$（即只投影到 1 个头）。

$$Q = X W_Q \in \mathbb{R}^{B \times S \times d_{\text{model}}}, \quad K = X W_K \in \mathbb{R}^{B \times S \times d_k}, \quad V = X W_V \in \mathbb{R}^{B \times S \times d_k}$$

重塑为多头形式：
$$Q \in \mathbb{R}^{B \times H \times S \times d_k}, \quad K, V \in \mathbb{R}^{B \times 1 \times S \times d_k}$$

注意力计算时，$K, V$ 沿 Head 轴广播为 $H$：
$$\text{head}_h = \text{softmax}\left(\frac{Q_h K^T}{\sqrt{d_k}}\right) V, \quad h = 1, 2, \dots, H$$

注意这里所有头使用的 $K, V$ 是**同一个**。输出投影不变：
$$\text{MQA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_H) W_O$$

### 3.3 参数量对比

| 组件 | MHA 参数量 | MQA 参数量 |
| --- | --- | --- |
| $W_Q$ | $d_{\text{model}} \times d_{\text{model}}$ | $d_{\text{model}} \times d_{\text{model}}$ |
| $W_K$ | $d_{\text{model}} \times d_{\text{model}}$ | $d_{\text{model}} \times d_k$ |
| $W_V$ | $d_{\text{model}} \times d_{\text{model}}$ | $d_{\text{model}} \times d_k$ |
| $W_O$ | $d_{\text{model}} \times d_{\text{model}}$ | $d_{\text{model}} \times d_{\text{model}}$ |
| 总计 | $4 d_{\text{model}}^2$ | $2 d_{\text{model}}^2 + 2 d_{\text{model}} d_k$ |

由于 $d_k = d_{\text{model}} / H$，MQA 的注意力参数量约为 MHA 的 $1/2 + 1/H$，也有一定节省。

### 3.4 为什么共享 KV 仍然有效？

直觉解释：Key 和 Value 的作用是提供"被检索的内容"和"检索到的信息"。多个 Query 头从不同子空间提出问题，但它们检索的"知识库"（Key/Value）可以是共享的——不同的头只是用不同的视角去查询同一份记忆。实验表明，共享 KV 对质量的影响远小于共享 Q 的影响。

## 4. 小例子

设模型配置：$d_{\text{model}} = 512$，$H = 8$，$d_k = 64$，$L = 6$ 层，$B = 1$，$S = 128$，fp16（$b=2$ 字节）。

### 4.1 KV Cache 显存对比

**MHA：**
$$\text{Mem} = 2 \times 6 \times 8 \times 64 \times 1 \times 128 \times 2 = 1{,}572{,}864 \text{ 字节} \approx 1.5 \text{ MB}$$

**MQA：**
$$\text{Mem} = 2 \times 6 \times 1 \times 64 \times 1 \times 128 \times 2 = 196{,}608 \text{ 字节} \approx 0.19 \text{ MB}$$

节省约 $1.5 / 0.19 \approx 8$ 倍，正好等于头数 $H = 8$。

### 4.2 注意力计算手算

假设 $d_k = 2$，某位置 Query 头 1 为 $Q_1 = [1.0, 0.5]$，共享 Key 为 $K = [[1.0, 0.0], [0.0, 1.0]]$，共享 Value 为 $V = [[2.0], [3.0]]$。

点积：$Q_1 K^T = [1.0 \times 1.0 + 0.5 \times 0.0, \; 1.0 \times 0.0 + 0.5 \times 1.0] = [1.0, 0.5]$

缩放（$\sqrt{d_k} = \sqrt{2} \approx 1.414$）：$[1.0/1.414, 0.5/1.414] \approx [0.707, 0.354]$

softmax：$\text{exp}(0.707) \approx 2.028$，$\text{exp}(0.354) \approx 1.425$，总和 $3.453$。

权重：$[2.028/3.453, 1.425/3.453] \approx [0.587, 0.413]$

输出：$0.587 \times 2.0 + 0.413 \times 3.0 \approx 1.174 + 1.239 = 2.413$

关键点：**所有 8 个头都用这同一个 $K$ 和 $V$**，只是各自的 $Q_h$ 不同，因此输出不同。

## 5. PyTorch 实现要点

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiQueryAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.d_model = d_model

        # Query 依旧保持多头投影：输出维度 = d_model = num_heads * head_dim
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        # Key 和 Value 只投影到 1 个头维度：输出维度 = head_dim
        self.k_proj = nn.Linear(d_model, self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.head_dim, bias=False)
        # 输出投影：把拼接后的多头结果映射回 d_model
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, kv_cache: tuple = None, use_cache: bool = False):
        """
        x: [batch, seq_len, d_model]
        kv_cache: (past_k, past_v) 可选，用于自回归解码
        返回: output [batch, seq_len, d_model], new_kv_cache
        """
        B, S, _ = x.shape

        # 1. 投影
        q = self.q_proj(x)                                    # [B, S, d_model]
        k = self.k_proj(x)                                    # [B, S, head_dim]
        v = self.v_proj(x)                                    # [B, S, head_dim]

        # 2. 重塑为多头形状
        # Query: 分成 H 个头
        q = q.view(B, S, self.num_heads, self.head_dim)       # [B, S, H, d_k]
        q = q.transpose(1, 2)                                 # [B, H, S, d_k]
        # Key/Value: 只有 1 个头，但加一个 head 维度方便广播
        k = k.view(B, S, 1, self.head_dim)                    # [B, S, 1, d_k]
        k = k.transpose(1, 2)                                 # [B, 1, S, d_k]
        v = v.view(B, S, 1, self.head_dim)                    # [B, S, 1, d_k]
        v = v.transpose(1, 2)                                 # [B, 1, S, d_k]

        # 3. KV Cache 拼接（自回归解码时）
        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat([past_k, k], dim=2)                 # [B, 1, S_total, d_k]
            v = torch.cat([past_v, v], dim=2)                 # [B, 1, S_total, d_k]

        # 4. 广播：k, v 的 head 维度为 1，会自动广播到 H
        #    torch.matmul / F.scaled_dot_product_attention 都支持广播
        # q: [B, H, S, d_k], k: [B, 1, S_total, d_k] -> 广播为 [B, H, S_total, d_k]
        attn = F.scaled_dot_product_attention(q, k, v)        # [B, H, S, d_k]

        # 5. 合并多头
        attn = attn.transpose(1, 2).contiguous()              # [B, S, H, d_k]
        attn = attn.view(B, S, self.d_model)                  # [B, S, d_model]

        # 6. 输出投影
        out = self.o_proj(attn)                               # [B, S, d_model]

        if use_cache:
            return out, (k, v)
        return out
```

### 逐行解释要点

1. **`q_proj` 输出 `d_model`**：Query 仍需多头化，所以投影到完整维度。
2. **`k_proj` / `v_proj` 输出 `head_dim`**：这是 MQA 的核心——KV 只有一个头，参数量和缓存量都降为 $1/H$。
3. **`view(B, S, 1, head_dim)`**：给 KV 显式加一个大小为 1 的 Head 维度，使其形状为 `[B, 1, S, d_k]`，便于广播。
4. **`F.scaled_dot_product_attention`**：PyTorch 2.0+ 的融合算子，内部自动处理广播，且支持 FlashAttention 优化。
5. **KV Cache 拼接**：解码时把历史 KV 和当前步 KV 在序列维度拼接，注意 KV 的序列维度增长但 Head 维度始终为 1。

## 6. 看代码时重点关注什么

### 6.1 投影维度

```python
self.k_proj = nn.Linear(d_model, self.head_dim, bias=False)  # 不是 d_model！
```
这是 MQA 最显眼的特征。如果看到 `k_proj` 输出维度是 `head_dim` 而非 `d_model`，基本可以判定是 MQA 或 GQA。GQA 则是 `num_kv_groups * head_dim`。

### 6.2 广播 vs 物理复制

有些实现会显式用 `expand` 或 `repeat` 把 KV 复制到 $H$ 份：
```python
k = k.expand(-1, self.num_heads, -1, -1)  # 广播，不占额外显存
```
而 `repeat` 会真正分配显存复制数据。高性能实现应避免 `repeat`，利用广播或融合 kernel。

### 6.3 KV Cache 的 Head 维度

在 MHA 中，KV Cache 形状为 `[B, H, S, d_k]`；在 MQA 中为 `[B, 1, S, d_k]`。推理框架（如 vLLM、TensorRT-LLM）会根据这个维度差异分配显存，这是 MQA 加速的物理来源。

### 6.4 输出投影不变

`o_proj` 仍然是 `d_model -> d_model`，因为多头输出拼接后维度仍是 $H \times d_k = d_{\text{model}}$。不要误以为输出投影也要缩小。

### 6.5 训练 vs 推理的差异

MQA 的加速主要体现在**推理（自回归解码）**阶段，因为此时 KV Cache 是瓶颈。训练阶段（prefill）通常序列并行度高，算力受限而非带宽受限，MQA 的加速效果不明显，甚至可能因表征能力下降而降低质量。

## 7. 论文背景与动机

- **论文**：Noam Shazeer, *"Fast Transformer Decoding: One Write-Cache is All You Need"*, 2019 (Google)。
- **时代背景**：2019 年，Transformer 在机器翻译中已占主流，但自回归解码速度慢。Shazeer 发现解码阶段的瓶颈不在计算而在显存带宽——每步都要搬运整个 KV Cache。他提出一个大胆假设：**共享一份 KV 不会严重损害质量**，并验证了这一假设。
- **为什么提出这个方法**：为了在不大幅牺牲模型质量的前提下，显著降低 KV Cache 的显存读写量，从而加速自回归生成。论文标题"One Write-Cache is All You Need"直接点明了核心：只需写一份 KV Cache。

## 8. 工程实践与调参直觉

### 8.1 何时使用 MQA

- **推理优先**的场景：对延迟敏感的在线服务，且可以接受轻微质量下降。
- **长上下文**场景：KV Cache 随序列长度线性增长，MQA 的收益更显著。
- **边缘部署**：显存极其有限的设备上，MQA 能让更多请求并发。

### 8.2 质量损失的直觉

MQA 的质量下降主要来自 KV 表征能力减弱。实验显示：
- 小模型（<1B）质量下降较明显。
- 大模型（>10B）质量下降较小，因为大模型本身冗余度高，共享 KV 的影响被稀释。
- 这也是为什么 GQA 更受欢迎——它可以在质量与速度间灵活调节。

### 8.3 与 FlashAttention 的配合

FlashAttention 对 KV Cache 的访问模式有优化。MQA 减少了 KV 的体积，使得 FlashAttention 的 KV 分块可以加载更多 token，减少外层循环次数，进一步加速。

## 9. 常见误区与陷阱

### 9.1 "MQA 减少了计算量"

**部分正确**。MQA 减少了投影阶段的计算量（$W_K, W_V$ 变小），但注意力核心的 $QK^T$ 计算量不变（因为 $Q$ 仍是多头，每个头都要和 $K$ 做点积）。真正的收益来自**减少了 KV Cache 的显存读写量**，这是带宽瓶颈场景下的关键。

### 9.2 "MQA 和 GQA 是一回事"

不是。MQA 是 GQA 的极端特例（分组数 $G = 1$，即所有头共享一份 KV）。GQA 允许 $G$ 在 $1$ 到 $H$ 之间取值，$G = H$ 时退化为 MHA。MQA 是 $G = 1$ 的特例。

### 9.3 "共享 KV 意味着所有头输出相同"

错误。虽然 $K, V$ 相同，但每个头的 $Q_h$ 不同，因此 $Q_h K^T$ 不同，注意力权重不同，输出也不同。共享的是"被查询的知识库"，不是"查询的结果"。

### 9.4 忽略 bias 的处理

有些实现保留 `bias=True`，有些设为 `False`。MQA 原论文和多数大模型实现使用 `bias=False`。检查代码时注意 `k_proj` 和 `v_proj` 的 bias 维度也应为 `head_dim` 而非 `d_model`。

## 10. 与其他方法对比

| 方法 | KV 头数 | KV Cache 大小 | 质量 | 速度 | 代表模型 |
| --- | --- | --- | --- | --- | --- |
| MHA | $H$ | $2LHd_kBSb$ | 最高 | 最慢 | GPT-2, BERT |
| MQA | $1$ | $2Ld_kBSb$ | 略低 | 最快 | PaLM, Falcon |
| GQA | $G$ | $2LGd_kBSb$ | 接近 MHA | 接近 MQA | LLaMA 2/3, Mistral |
| MLA | — | 压缩表示 | 接近 MHA | 快 | DeepSeek-V2 |

### MQA vs GQA

GQA 是 MQA 和 MHA 的插值。当 $G = 1$ 时 GQA 等价于 MQA，当 $G = H$ 时等价于 MHA。实践中 $G$ 通常取 $H/8$ 到 $H/4$，在质量几乎无损的情况下获得大部分加速。

### MQA vs MLA (Multi-head Latent Attention)

DeepSeek-V2 提出的 MLA 不直接共享 KV，而是把 KV 压缩到一个低维潜在向量，推理时再解压。MLA 在质量上更接近 MHA，但实现更复杂。

## 11. 扩展阅读

- **原论文**：Shazeer, N. (2019). *Fast Transformer Decoding: One Write-Cache is All You Need*. arXiv:1911.02150.
- **GQA 论文**：Ainslie, J. et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. arXiv:2305.13245.
- **FlashAttention**：Dao, T. et al. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. arXiv:2205.14135.
- **vLLM**：Kwon, W. et al. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention*. arXiv:2309.06180.
- **MLA**：DeepSeek-AI. (2024). *DeepSeek-V2 Technical Report*. arXiv:2405.04434.
- **实践参考**：HuggingFace Transformers 中 `LlamaAttention` 的 `num_key_value_heads` 参数即 GQA/MQA 的控制开关，设为 1 即为 MQA。
