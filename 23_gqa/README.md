# 23 GQA (Grouped-Query Attention)

## 1. 这个模块在做什么

### 1.1 背景与动机

在 Transformer 推理优化的发展中，出现了两个极端：

- **MHA（Multi-Head Attention）**：每个头有独立 KV，表征能力最强，但 KV Cache 显存大、解码慢。
- **MQA（Multi-Query Attention）**：所有头共享一份 KV，KV Cache 缩减为 $1/H$，速度极快，但质量有明显下降（尤其在中小模型上）。

业界需要一个"中间方案"：既能大幅压缩 KV Cache 加速推理，又不显著损害模型质量。**Grouped-Query Attention (GQA)** 应运而生。

### 1.2 核心思想

GQA 将 $H$ 个 Query 头划分为 $G$ 个组，**每组内的 Query 头共享同一份 Key 和 Value**。于是 KV 头的数量从 MHA 的 $H$ 降为 $G$，但不像 MQA 那样降到 1。

- 当 $G = H$：每个组只有 1 个 Query 头，等价于 **MHA**。
- 当 $G = 1$：所有 Query 头在一组，共享一份 KV，等价于 **MQA**。
- 当 $1 < G < H$：**GQA**，在质量与速度间取得平衡。

GQA 的关键贡献不仅是提出结构，还提出了**从已有 MHA 模型 checkpoint 高效转换为 GQA 模型**的方法（通过平均合并同组的 KV 头权重），省去从头预训练的巨大成本。

### 1.3 在 Transformer 发展史中的位置

```
MHA (2017) ──► MQA (2019) ──► GQA (2023) ──► MLA (2024)
 高质量/慢      极速/低质量    平衡/主流      高质量/快/复杂
```

GQA 是当前大模型推理优化的**事实标准**。LLaMA 2（70B）、LLaMeta 3、Mistral 7B、Gemini 等均采用 GQA。它证明了"不需要走到 MQA 的极端，只需适度分组即可获得大部分加速"。

## 2. 所需数学知识

| 数学知识 | 用途 |
| --- | --- |
| 均匀分组映射 | 将 $H$ 个 Query 头整除为 $G$ 组，建立头到组的索引映射 |
| 张量广播 / repeat_interleave | 将 $G$ 份 KV 在 Head 维度复制为 $H$ 份以对齐 Query |
| 矩阵分块与拼接 | 理解多头注意力的分块计算及输出 Concat |
| softmax 归一化 | 注意力权重的概率化 |
| KV Cache 显存建模 | 量化 GQA 下 KV Cache 随 $G$ 的线性缩减 |
| 权重平均（均值池化） | MHA→GQA 转换时，同组 KV 头权重取平均 |

### 2.1 均匀分组映射

设 Query 头数 $H$，分组数 $G$，要求 $H$ 能被 $G$ 整除（否则需要 padding 或非均匀分组）。每组 Query 头数 $r = H / G$。第 $h$ 个 Query 头（$0 \le h < H$）所属组号：
$$\text{group}(h) = \left\lfloor \frac{h}{r} \right\rfloor = \left\lfloor \frac{h \cdot G}{H} \right\rfloor$$

该组对应的 KV 头索引即 $\text{group}(h)$，取值范围 $0 \le \text{group}(h) < G$。

### 2.2 repeat_interleave 的作用

计算注意力时，KV 头只有 $G$ 份，而 Query 有 $H$ 份。需要对 KV 在 Head 维度做"分组重复"：每个 KV 头重复 $r$ 次，得到 $H$ 份对齐的 KV。这正是 `torch.repeat_interleave` 的语义（沿某维度按重复因子展开），区别于 `repeat`（整体平铺）。

### 2.3 MHA→GQA 的权重平均

将 MHA 的 $H$ 个 KV 头合并为 $G$ 个，最简单的方法是对同组的 $r$ 个 KV 头权重取平均：
$$W_K^{(g)} = \frac{1}{r} \sum_{h: \text{group}(h)=g} W_K^{(h)}$$

这相当于对同组 KV 头做均值池化，保留组间差异、消除组内冗余。

## 3. 核心公式

### 3.1 GQA 的注意力计算

输入 $X \in \mathbb{R}^{B \times S \times d_{\text{model}}}$，投影：
$$Q = X W_Q \in \mathbb{R}^{B \times S \times d_{\text{model}}}, \quad K = X W_K \in \mathbb{R}^{B \times S \times G \cdot d_k}, \quad V = X W_V \in \mathbb{R}^{B \times S \times G \cdot d_k}$$

重塑为多头形式：
$$Q \in \mathbb{R}^{B \times H \times S \times d_k}, \quad K, V \in \mathbb{R}^{B \times G \times S \times d_k}$$

对于第 $h$ 个 Query 头，令 $g = \lfloor h / r \rfloor$，其中 $r = H/G$：
$$\text{head}_h = \text{softmax}\left(\frac{Q_h K_g^T}{\sqrt{d_k}}\right) V_g$$

等价地，将 $K, V$ 沿 Head 维度 repeat_interleave 为 $H$ 份后，按标准 MHA 计算：
$$\tilde{K}, \tilde{V} = \text{repeat\_interleave}(K, V, \text{dim}=\text{head}, \text{repeats}=r) \in \mathbb{R}^{B \times H \times S \times d_k}$$
$$\text{head}_h = \text{softmax}\left(\frac{Q_h \tilde{K}_h^T}{\sqrt{d_k}}\right) \tilde{V}_h$$

输出拼接：
$$\text{GQA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_H) W_O$$

### 3.2 KV Cache 显存

GQA 的 KV Cache 大小：
$$\text{Mem}_{\text{GQA}} = 2 \times L \times G \times d_k \times B \times S \times b$$

与 MHA 的比值：
$$\frac{\text{Mem}_{\text{GQA}}}{\text{Mem}_{\text{MHA}}} = \frac{G}{H} = \frac{1}{r}$$

- $G = H$（MHA）：比值为 1，无节省。
- $G = 1$（MQA）：比值为 $1/H$，最大节省。
- $G = H/8$：节省 8 倍。

### 3.3 参数量

| 组件 | 维度 | 参数量 |
| --- | --- | --- |
| $W_Q$ | $d_{\text{model}} \times d_{\text{model}}$ | $d_{\text{model}}^2$ |
| $W_K$ | $d_{\text{model}} \times (G \cdot d_k)$ | $d_{\text{model}} \cdot G \cdot d_k$ |
| $W_V$ | $d_{\text{model}} \times (G \cdot d_k)$ | $d_{\text{model}} \cdot G \cdot d_k$ |
| $W_O$ | $d_{\text{model}} \times d_{\text{model}}$ | $d_{\text{model}}^2$ |
| 总计 | — | $2d_{\text{model}}^2 + 2 d_{\text{model}} G d_k$ |

由于 $G d_k = G \cdot d_{\text{model}}/H = d_{\text{model}} \cdot G/H$，参数量随 $G$ 线性变化。

### 3.4 MHA→GQA 上转换（Uptraining）

GQA 论文提出从 MHA checkpoint 生成 GQA 模型的流程：
1. **分组**：将 $H$ 个 KV 头分为 $G$ 组。
2. **合并权重**：同组 KV 头权重取平均，得到 $G$ 个新 KV 头。
3. **微调（Uptraining）**：用少量原始预训练数据微调几万步，恢复质量。

实验表明，合并后直接评测质量已接近 MHA，微调后几乎无损。这使 GQA 可以"免费"应用于已训练好的大模型。

## 4. 小例子

设 $d_{\text{model}} = 512$，$H = 8$，$d_k = 64$，$G = 2$，则 $r = H/G = 4$。

### 4.1 分组映射

| Query 头 $h$ | 组号 $g = \lfloor h/4 \rfloor$ | 对应 KV 头 |
| --- | --- | --- |
| 0, 1, 2, 3 | 0 | $K_0, V_0$ |
| 4, 5, 6, 7 | 1 | $K_1, V_1$ |

即前 4 个 Query 头共享 KV 头 0，后 4 个共享 KV 头 1。

### 4.2 KV Cache 对比

设 $L = 6$，$B = 1$，$S = 128$，fp16：

- **MHA**（$G = 8$）：$2 \times 6 \times 8 \times 64 \times 1 \times 128 \times 2 = 1{,}572{,}864$ 字节 $\approx 1.5$ MB
- **GQA**（$G = 2$）：$2 \times 6 \times 2 \times 64 \times 1 \times 128 \times 2 = 393{,}216$ 字节 $\approx 0.375$ MB
- **MQA**（$G = 1$）：$2 \times 6 \times 1 \times 64 \times 1 \times 128 \times 2 = 196{,}608$ 字节 $\approx 0.19$ MB

GQA 比 MHA 节省 4 倍，比 MQA 多用 2 倍显存，但质量更接近 MHA。

### 4.3 注意力手算

设 $d_k = 2$，$G = 2$，$r = 2$（简化为 $H = 4$ 个 Query 头）。

- $K_0 = [[1.0, 0.0]]$，$K_1 = [[0.0, 1.0]]$
- $V_0 = [[2.0]]$，$V_1 = [[3.0]]$
- $Q_0 = [1.0, 0.5]$（属组 0，用 $K_0, V_0$）
- $Q_2 = [0.3, 0.7]$（属组 1，用 $K_1, V_1$）

**头 0**（用 $K_0$）：$Q_0 K_0^T = 1.0$，softmax 单点为 1.0，输出 $1.0 \times 2.0 = 2.0$。

**头 2**（用 $K_1$）：$Q_2 K_1^T = 0.7$，softmax 单点为 1.0，输出 $1.0 \times 3.0 = 3.0$。

可见不同组用不同 KV，组内头共享 KV 但 Q 不同，输出仍不同。

## 5. PyTorch 实现要点

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int):
        """
        num_heads: Query 头数 H
        num_kv_heads: KV 头数 G（即分组数）
        要求 num_heads % num_kv_heads == 0
        """
        super().__init__()
        assert num_heads % num_kv_heads == 0
        self.num_heads = num_heads                  # H
        self.num_kv_heads = num_kv_heads            # G
        self.head_dim = d_model // num_heads        # d_k
        self.num_queries_per_kv = num_heads // num_kv_heads  # r = H/G

        # Query 投影：输出 H 个头
        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        # KV 投影：输出 G 个头（关键区别！）
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, kv_cache: tuple = None):
        B, S, _ = x.shape

        # 1. 投影
        q = self.q_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        # q: [B, H, S, d_k]
        k = self.k_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        # k: [B, G, S, d_k]
        v = self.v_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        # v: [B, G, S, d_k]

        # 2. KV Cache 拼接
        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        # 3. 将 KV 从 G 个头扩展为 H 个头（repeat_interleave）
        # 方式一：显式复制（占用额外显存，但兼容性好）
        if self.num_kv_heads != self.num_heads:
            k = k.repeat_interleave(self.num_queries_per_kv, dim=1)
            v = v.repeat_interleave(self.num_queries_per_kv, dim=1)
        # 现在 k, v: [B, H, S_total, d_k]

        # 方式二（更高效）：利用广播，不复制
        # F.scaled_dot_product_attention 支持 kv head 维度为 G 时广播到 H
        # 但需确保 q: [B, H, S, d_k], k: [B, G, S, d_k] 且 H % G == 0
        # PyTorch 2.5+ 的 SDPA 已原生支持 GQA 广播

        # 4. 注意力计算
        attn = F.scaled_dot_product_attention(q, k, v)  # [B, H, S, d_k]

        # 5. 合并多头
        attn = attn.transpose(1, 2).contiguous().view(B, S, -1)
        out = self.o_proj(attn)
        return out, (k, v) if kv_cache is not None else (k, v)
```

### 逐行解释要点

1. **`num_kv_heads`**：这是 GQA 的核心超参，等于分组数 $G$。设为 1 即 MQA，设为 `num_heads` 即 MHA。
2. **`k_proj` 输出 `num_kv_heads * head_dim`**：不是 `d_model`，而是 $G \cdot d_k$。
3. **`repeat_interleave(dim=1, repeats=r)`**：沿 Head 维度，每个 KV 头重复 $r$ 次。注意是 interleave（交错重复），不是整体 tile。这保证第 $h$ 个 Query 头对齐到第 $\lfloor h/r \rfloor$ 个 KV 头。
4. **广播优化**：新版 PyTorch SDPA 支持 GQA 广播，无需物理复制，省显存省时间。

## 6. 看代码时重点关注什么

### 6.1 `repeat_interleave` vs `repeat`

```python
# 正确：interleave，[K0,K0,K1,K1,...]
k = k.repeat_interleave(r, dim=1)
# 错误：tile，[K0,K1,...,K0,K1,...]
k = k.repeat(1, r, 1, 1)
```

用错会导致 Query 头与 KV 头错配，模型输出完全错误但不会报错（形状对得上），极难调试。

### 6.2 `num_kv_heads` 的配置

在 HuggingFace 配置中，`num_key_value_heads` 控制 GQA。检查：
```python
config.num_key_value_heads  # G
config.num_attention_heads  # H
```
两者比值 $H/G$ 必须为整数。LLaMA 3 8B：$H=32, G=8$，$r=4$。

### 6.3 KV Cache 形状

GQA 的 KV Cache 形状为 `[B, G, S, d_k]`，而非 `[B, H, S, d_k]`。推理框架据此分配显存。如果框架误按 MHA 分配，GQA 的加速优势消失。

### 6.4 从 MHA checkpoint 加载

加载预训练权重时，若原模型是 MHA（$G=H$）而新模型是 GQA（$G < H$），需要做权重合并：
```python
# 将 H 个 KV 头按组平均为 G 个
new_k_weight = old_k_weight.view(G, r, ...).mean(dim=1)
```
HuggingFace 的 `LlamaConverter` 等工具内置了此逻辑。

### 6.5 广播路径与复制路径的性能差异

在 CUDA 上，`repeat_interleave` 会触发显存拷贝；而 SDPA 的原生 GQA 广播路径避免拷贝，直接在 kernel 内处理映射。生产环境优先用原生广播。

## 7. 论文背景与动机

- **论文**：Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. arXiv:2305.13245.
- **时代背景**：2023 年，大模型推理成本成为部署痛点。MQA 虽快但质量下降，业界不愿牺牲质量。Google 和 LLaMA 团队都需要一个"两全其美"的方案。
- **核心动机**：
  1. 发现 MQA 的质量下降主要因为 KV 头数太少（只有 1），而非共享本身有问题。
  2. 适度分组（如 $G=8$）即可保留大部分质量。
  3. 已有 MHA 模型可通过权重合并 + 少量微调转为 GQA，无需重训。
- **实验结论**：GQA 在质量上接近 MHA，在速度上接近 MQA，是最佳折中。

## 8. 工程实践与调参直觉

### 8.1 如何选择 $G$

经验法则：
- **$G = H/8$ 或 $G = H/4$**：质量几乎无损，加速明显，最常用。
- **$G = 8$**：LLaMA 3 系列的典型选择（无论 $H$ 多大），兼顾跨模型规模的一致性。
- **$G = 1$（MQA）**：仅在对延迟极致敏感、可接受质量下降时使用。
- **$G = H$（MHA）**：训练质量最优但推理慢，适合小模型或非推理密集场景。

### 8.2 $G$ 对质量的影响曲线

实验显示，质量随 $G$ 下降呈"阶梯式"而非线性：
- $G \ge 8$ 时质量几乎与 MHA 持平。
- $G$ 在 2~8 之间质量缓慢下降。
- $G = 1$（MQA）时质量有明显跳水。

因此 $G=8$ 是"边际收益递减"的拐点。

### 8.3 与长上下文的关系

上下文越长，KV Cache 越大，GQA 收益越显著。对于 128K 上下文模型，GQA 几乎是必需的——MHA 的 KV Cache 会大到不可行。

### 8.4 训练时的 GQA

从零训练 GQA 模型时，直接设置 `num_kv_heads=G` 即可，无需特殊处理。GQA 的训练稳定性与 MHA 相当。

## 9. 常见误区与陷阱

### 9.1 "GQA 就是把头数减少"

不完全。GQA 减少的是 **KV 头数**，Query 头数不变。如果误把 Query 头也减少，就变成了小 MHA，表征能力会大幅下降。

### 9.2 `repeat` 和 `repeat_interleave` 混淆

这是最常见的实现 bug。`repeat` 是整体平铺，`repeat_interleave` 是逐元素重复。对于 GQA 必须用 interleave，否则头映射错乱。

### 9.3 "GQA 训练和推理的分组必须一致"

是的，必须一致。训练时 $G$ 决定了权重形状，推理时必须用相同的 $G$。不能训练用 $G=8$ 推理用 $G=4$（除非重新做权重合并转换）。

### 9.4 忽略 $H$ 必须被 $G$ 整除

如果 $H = 28$、$G = 8$，则 $H/G = 3.5$ 非整数，无法均匀分组。设计模型时需确保 $H \mod G = 0$。部分框架会报错，部分静默 padding 导致微妙 bug。

### 9.5 认为 GQA 总是比 MQA 快

在 prefill（首 token 计算）阶段，算力受限，GQA 的加速有限甚至可忽略（因为 $QK^T$ 计算量不变）。GQA 的加速主要在 decode 阶段（带宽受限）。

## 10. 与其他方法对比

| 维度 | MHA | MQA | GQA | MLA |
| --- | --- | --- | --- | --- |
| KV 头数 | $H$ | $1$ | $G$ | 压缩 |
| KV Cache | 最大 | 最小 | 中等 | 很小 |
| 质量 | 最高 | 较低 | 接近 MHA | 接近 MHA |
| 推理速度 | 最慢 | 最快 | 接近 MQA | 快 |
| 实现复杂度 | 低 | 低 | 低 | 高 |
| 从 MHA 转换 | — | 难（质量损失大） | 易（合并+微调） | 难 |
| 代表模型 | GPT-2/BERT | PaLM/Falcon | LLaMA 2/3/Mistral | DeepSeek-V2 |

### GQA vs MQA 的关键差异

GQA 保留了组间 KV 的多样性，不同组的 Query 检索不同的"知识子库"，而 MQA 所有头检索同一份。这种适度多样性是 GQA 质量优于 MQA 的根本原因。

### GQA vs MLA

MLA 通过低秩压缩 KV（存压缩向量，用时解压），在 KV Cache 上比 GQA 更激进，且质量更好，但需要专门的解压投影和 RoPE 兼容处理，实现复杂度高。GQA 则"简单即美"，工程友好。

## 11. 扩展阅读

- **GQA 原论文**：Ainslie et al. (2023). arXiv:2305.13245.
- **MQA 原论文**：Shazeer (2019). arXiv:1911.02150.
- **LLaMA 2 技术报告**：Touvron et al. (2023). *Llama 2: Open Foundation and Fine-Tuned Chat Models*.（采用 GQA）
- **LLaMA 3 技术报告**：Meta AI (2024). *The Llama 3 Herd of Models*.（GQA, $G=8$）
- **Mistral 7B**：Jiang et al. (2023). arXiv:2310.06825.（GQA + Sliding Window）
- **MLA**：DeepSeek-AI (2024). arXiv:2405.04434.
- **HuggingFace 实现**：`transformers/models/llama/modeling_llama.py` 中 `LlamaAttention` 的 `num_key_value_heads` 参数。
- **PyTorch SDPA GQA 支持**：PyTorch 2.5+ 的 `scaled_dot_product_attention` 原生支持 GQA 广播，无需手动 repeat。
