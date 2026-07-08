# 35 KV Cache Compression

## 1. 这个模块在做什么

### 1.1 背景与动机

在现代大语言模型（LLM）的自回归生成中，**KV Cache（键值缓存）**是加速推理的核心机制。每生成一个新 Token，模型需要用当前 Query 与所有历史 Token 的 Key 计算注意力。如果不缓存历史 Key/Value，每步都要重新计算所有历史 Token 的表示，复杂度为 $O(n^2)$。KV Cache 将历史 Key/Value 存储在显存中，使每步只需计算 $O(n)$，极大加速推理。

然而，KV Cache 的**显存占用随上下文长度线性增长**：

$$\text{KV Cache 显存} = 2 \times n_{\text{layer}} \times n_{\text{seq}} \times d_{\text{head}} \times n_{\text{head}} \times \text{bytes\_per\_element}$$

以 LLaMA-2-70B 为例：80 层、64 个头、128 维头、FP16（2 字节），上下文 32K Token：

$$2 \times 80 \times 32768 \times 128 \times 64 \times 2 \approx 10.7 \text{ GB}$$

这还只是 KV Cache，加上模型参数（约 140GB FP16），单卡根本无法承载。当上下文扩展到 128K 甚至 1M Token 时，KV Cache 显存成为推理系统的**头号瓶颈**。

### 1.2 核心发现：注意力稀疏性

H2O（Heavy Hitter Oracle，Zhang et al., 2023）的关键观察是：**注意力分布高度稀疏**。在生成过程中，绝大部分注意力权重集中在极少数 Token 上——这些 Token 被称为 **Heavy Hitters（重度关注词）**。而大量 Token（如介词、冠词、填充词）获得的注意力权重微乎其微。

这意味着：那些低注意力 Token 的 Key/Value 缓存实际上对生成结果几乎没有贡献，但它们却占用了大量显存。**如果能识别并淘汰这些无用 Token 的 KV 缓存，就能在几乎不损失生成质量的前提下大幅压缩显存。**

### 1.3 H2O 算法的核心思想

H2O 提出了一种**动态 KV Cache 驱逐策略**：

1. 在生成过程中持续累积每个历史 Token 的注意力得分
2. 当缓存超过容量阈值时，保留两类 Token：
   - **Recent Window**：最近 $W$ 个 Token（保证局部流畅性）
   - **Heavy Hitters**：历史累积注意力得分最高的 $K-W$ 个 Token
3. 其余低分 Token 的 KV 缓存被**永久驱逐（Evict）**

实验表明，H2O 能实现 **50%-80% 的 KV Cache 压缩**，且生成质量几乎无损。

### 1.4 在 Transformer 发展史中的位置

KV Cache 压缩是长上下文推理的关键技术。它处于"推理优化"技术线的核心位置：

| 技术方向 | 代表方法 | 解决的问题 |
| --- | --- | --- |
| KV Cache 机制 | 基础 KV Cache | 避免重复计算 |
| KV Cache 压缩 | H2O, Scissorhands | 减少显存占用 |
| KV Cache 量化 | KIVI, KVQuant | 减少每个元素的存储位数 |
| KV Cache 架构优化 | MQA, GQA, MLA | 减少头数/维度 |
| 注意力计算优化 | FlashAttention, PagedAttention | 减少计算/显存碎片 |

H2O 属于"压缩"方向，与量化、架构优化正交，可以组合使用。

## 2. 所需数学知识

| 数学知识 | 在本文中的作用 |
| --- | --- |
| 注意力权重矩阵 $A$ | 理解 Token 间注意力分布，识别 Heavy Hitters |
| 累积求和 | 计算每个历史 Token 的累积注意力得分 $S(t)$ |
| Top-K 选择 | 从候选 Token 中选出累积得分最高的 Heavy Hitters |
| 滑动窗口 | Recent Window 保留最近 $W$ 个 Token 的数学描述 |
| 缓存替换策略 | 类似 LRU 的淘汰逻辑，但基于注意力得分而非时间 |
| 注意力掩码 | 驱逐 Token 后需要在 Attention Mask 中屏蔽对应位置 |

### 2.1 注意力权重矩阵

在多头注意力中，第 $h$ 个头的注意力权重为：

$$A^{(h)} = \text{softmax}\left(\frac{Q^{(h)} (K^{(h)})^T}{\sqrt{d_k}}\right)$$

其中 $A^{(h)} \in \mathbb{R}^{n \times n}$，$A^{(h)}_{i,j}$ 表示第 $i$ 个 Query Token 对第 $j$ 个 Key Token 的注意力权重。在自回归生成中，$A$ 是下三角矩阵（因果掩码）。

### 2.2 累积注意力得分

对于历史 Token $t$，其累积注意力得分定义为所有后续 Token 对它的注意力权重之和：

$$S(t) = \sum_{\tau > t} A_{\tau, t}$$

$S(t)$ 越大，说明 Token $t$ 被后续 Token 频繁关注，是 Heavy Hitter。

## 3. 核心公式

### 3.1 KV Cache 的基本结构

在生成第 $t$ 个 Token 时，KV Cache 存储所有历史 Token 的 Key 和 Value：

$$K_{\text{cache}} = [k_1, k_2, \dots, k_{t-1}] \in \mathbb{R}^{(t-1) \times d_k}$$

$$V_{\text{cache}} = [v_1, v_2, \dots, v_{t-1}] \in \mathbb{R}^{(t-1) \times d_v}$$

当前 Token 的注意力输出：

$$\text{Attn}(q_t) = \text{softmax}\left(\frac{q_t K_{\text{cache}}^T}{\sqrt{d_k}}\right) V_{\text{cache}}$$

### 3.2 累积注意力得分

设当前生成了 $T$ 个 Token，历史 Token $t$（$1 \leq t \leq T$）的累积注意力得分为：

$$\boxed{S(t) = \sum_{\tau=t+1}^{T} \bar{A}_{\tau, t}}$$

其中 $\bar{A}_{\tau, t}$ 是所有注意力头上 $A^{(h)}_{\tau, t}$ 的平均（或某种聚合）：

$$\bar{A}_{\tau, t} = \frac{1}{H} \sum_{h=1}^{H} A^{(h)}_{\tau, t}$$

### 3.3 H2O 驱逐策略

设缓存容量上限为 $K$，Recent Window 大小为 $W$（$W < K$）。当缓存中的 Token 数超过 $K$ 时：

**保留集合**：

$$\text{Keep} = \underbrace{\{T-W+1, \dots, T\}}_{\text{Recent Window}} \cup \underbrace{\text{TopK}_{K-W}\left(\{S(t) \mid 1 \leq t \leq T-W\}\right)}_{\text{Heavy Hitters}}$$

**驱逐集合**：

$$\text{Evict} = \{1, 2, \dots, T-W\} \setminus \text{Heavy Hitters}$$

被驱逐 Token 的 Key 和 Value 从缓存中删除。

### 3.4 驱逐后的注意力计算

驱逐后，$K_{\text{cache}}$ 和 $V_{\text{cache}}$ 只包含 Keep 集合中的 Token。注意力计算变为：

$$\text{Attn}(q_t) = \text{softmax}\left(\frac{q_t K_{\text{keep}}^T}{\sqrt{d_k}}\right) V_{\text{keep}}$$

其中 $K_{\text{keep}}, V_{\text{keep}}$ 只包含保留的 Token。被驱逐的位置在注意力计算中**完全消失**——不是被 mask 为 $-\infty$（那仍占计算量），而是物理上从缓存中删除。

### 3.5 显存节省分析

原始 KV Cache 显存（单层单头）：

$$M_{\text{full}} = 2 \times T \times d \times \text{bytes}$$

H2O 压缩后：

$$M_{\text{H2O}} = 2 \times K \times d \times \text{bytes}$$

压缩率：

$$\text{Compression Ratio} = \frac{M_{\text{H2O}}}{M_{\text{full}}} = \frac{K}{T}$$

例如 $T=32768$，$K=4096$（保留 12.5%），压缩率为 12.5%，即节省 87.5% 显存。

### 3.6 多头累积得分的聚合

不同注意力头可能关注不同的 Token。H2O 的实现中，累积得分可以按两种方式聚合：

1. **平均聚合**：$S(t) = \sum_\tau \frac{1}{H}\sum_h A^{(h)}_{\tau,t}$（所有头平均后累加）
2. **最大聚合**：$S(t) = \sum_\tau \max_h A^{(h)}_{\tau,t}$（取所有头中最大注意力后累加）

平均聚合更稳定，最大聚合更激进（倾向于保留至少有一个头强烈关注的 Token）。

## 4. 小例子

### 4.1 设定

生成句子：`"Apple is a great company and it produces excellent phones"`

缓存容量 $K=5$，Recent Window $W=2$。

### 4.2 累积注意力得分

假设在生成完 `"phones"` 后，各 Token 的累积注意力得分如下：

| Token | 位置 | 累积得分 $S(t)$ | 判定 |
| --- | --- | --- | --- |
| Apple | 1 | 2.41 | Heavy Hitter |
| is | 2 | 0.12 | 低分 |
| a | 3 | 0.05 | 低分 |
| great | 4 | 0.87 | Heavy Hitter |
| company | 5 | 1.23 | Heavy Hitter |
| and | 6 | 0.08 | 低分 |
| it | 7 | 0.15 | 低分 |
| produces | 8 | 0.31 | 低分 |
| excellent | 9 | 0.44 | 边界 |
| phones | 10 | — | Recent |

### 4.3 执行驱逐

当前缓存有 10 个 Token，超过容量 $K=5$。

1. **保留 Recent Window**：最近 $W=2$ 个 Token → `excellent`(9), `phones`(10)
2. **从剩余 Token 中选 Heavy Hitters**：需要选 $K-W=3$ 个
   - 候选：位置 1-8（排除 Recent）
   - 按累积得分排序：`Apple`(2.41) > `company`(1.23) > `great`(0.87) > `produces`(0.31) > `it`(0.15) > `is`(0.12) > `and`(0.08) > `a`(0.05)
   - Top-3：`Apple`(1), `company`(5), `great`(4)
3. **最终保留**：{1, 4, 5, 9, 10} = `Apple, great, company, excellent, phones`
4. **驱逐**：{2, 3, 6, 7, 8} = `is, a, and, it, produces`

### 4.4 驱逐后的注意力计算

下一个 Token 生成时，$K_{\text{cache}}$ 和 $V_{\text{cache}}$ 只包含 5 个 Token 的 Key/Value：

$$K_{\text{keep}} = [k_1, k_4, k_5, k_9, k_{10}]$$

注意力计算只在这 5 个 Key 上进行，而非原始的 10 个。计算量和显存都减半。

### 4.5 直觉解释

- `Apple` 被反复关注（2.41 分），因为后续 Token 经常需要回指主语
- `is, a, and` 等功能词几乎不被关注（<0.15 分），它们的作用是局部的，过了就不再需要
- `great, company` 获得中等关注，因为它们携带语义信息，后续推理可能需要回看

## 5. PyTorch 实现要点

### 5.1 H2O 驱逐核心逻辑

```python
import torch

def h2o_eviction_step(kv_cache, accum_scores, capacity=4, window=2):
    """
    kv_cache:     [seq_len, dim]  当前 KV 缓存
    accum_scores: [seq_len]       各 Token 的累积注意力得分
    capacity:     int             缓存容量上限 K
    window:       int             Recent Window 大小 W
    """
    seq_len = kv_cache.shape[0]

    # 如果未超容量，无需驱逐
    if seq_len <= capacity:
        return kv_cache, torch.arange(seq_len)

    # 1. 保留最近的 window 个 Token
    recent_indices = list(range(seq_len - window, seq_len))

    # 2. 从前面的 Token 中选 Heavy Hitters
    candidate_indices = list(range(0, seq_len - window))
    candidate_scores = accum_scores[candidate_indices]

    # 选出得分最高的 (capacity - window) 个
    n_heavy = capacity - window
    topk_vals, topk_sub_idx = torch.topk(candidate_scores, n_heavy)
    heavy_hitter_indices = [candidate_indices[i] for i in topk_sub_idx.tolist()]

    # 3. 合并保留索引并排序
    keep_indices = sorted(heavy_hitter_indices + recent_indices)

    # 4. 重构缓存（物理删除被驱逐的 Token）
    new_kv_cache = kv_cache[keep_indices]

    return new_kv_cache, torch.tensor(keep_indices)
```

### 5.2 累积注意力得分更新

```python
def update_accum_scores(accum_scores, attention_weights, current_pos):
    """
    accum_scores:     [seq_len]       历史累积得分
    attention_weights:[seq_len]       当前 Token 对所有历史 Token 的注意力
    current_pos:      int             当前 Token 位置
    """
    # 将当前 Token 的注意力权重累加到历史得分上
    accum_scores[:current_pos] += attention_weights[:current_pos]
    return accum_scores
```

### 5.3 完整生成循环（简化版）

```python
def generate_with_h2o(model, prompt, max_new_tokens, capacity=64, window=16):
    # 初始化
    kv_cache = None
    accum_scores = torch.zeros(2048)  # 预分配最大长度

    # Prefill 阶段：处理 prompt
    output = model(prompt, use_cache=True)
    kv_cache = output.past_key_values  # [prompt_len, dim]
    logits = output.logits[:, -1, :]
    next_token = logits.argmax(dim=-1)

    generated = [next_token]

    for step in range(max_new_tokens):
        # 1. 计算当前 Token 的注意力权重（用于更新累积得分）
        attn_weights = model.get_last_attention_weights()  # [seq_len]
        accum_scores[:len(attn_weights)] += attn_weights

        # 2. 生成下一个 Token
        output = model(next_token, past_key_values=kv_cache, use_cache=True)
        kv_cache = output.past_key_values
        logits = output.logits[:, -1, :]
        next_token = logits.argmax(dim=-1)
        generated.append(next_token)

        # 3. 检查是否需要驱逐
        cur_len = kv_cache[0].shape[1]  # 假设 [batch, heads, seq_len, dim]
        if cur_len > capacity:
            # 对每一层每一头执行 H2O 驱逐
            kv_cache = evict_kv_cache(kv_cache, accum_scores, capacity, window)

    return generated
```

### 5.4 逐行解释

- `if seq_len <= capacity: return`：未超容量时不驱逐，避免不必要的开销。
- `recent_indices = list(range(seq_len - window, seq_len))`：Recent Window 始终保留，保证局部连贯性。
- `torch.topk(candidate_scores, n_heavy)`：从候选 Token 中选出累积得分最高的 Heavy Hitters。
- `keep_indices = sorted(...)`：排序保证缓存中 Token 顺序与原始序列一致，位置编码正确。
- `new_kv_cache = kv_cache[keep_indices]`：物理删除被驱逐 Token，释放显存。
- `accum_scores[:current_pos] += attention_weights`：每步更新累积得分，这是 H2O 的核心统计量。

## 6. 看代码时重点关注什么

### 6.1 被驱逐 Token 的 Mask 处理

被驱逐的 Token **物理上从缓存中删除**，而非用 $-\infty$ mask。这意味着：
- Attention 计算的维度变小了（不是 $T$ 而是 $K$）
- 不能用传统的 causal mask，需要根据 `keep_indices` 重新构建位置映射
- 位置编码需要特殊处理：被驱逐后，剩余 Token 的"逻辑位置"与"物理位置"不再一致

### 6.2 多层一致性

KV Cache 是每层独立的。H2O 驱逐时，**所有层必须驱逐相同的 Token 索引**，否则不同层的序列长度不一致，会导致后续层计算出错。累积得分通常在最后一层或所有层平均后计算，然后统一应用到所有层。

### 6.3 累积得分的衰减

有些实现引入得分衰减（exponential decay），让较早的注意力贡献逐渐淡出：

$$S(t) \leftarrow \lambda \cdot S(t) + A_{\text{current}, t}$$

其中 $\lambda \in (0,1)$ 是衰减因子。这使策略更关注近期注意力模式，适应生成过程中注意力焦点的转移。

### 6.4 Recent Window 的必要性

为什么需要 Recent Window？因为最新生成的 Token 还没有机会积累注意力得分——它们只被当前 Token 关注了一次，累积得分必然很低。如果不强制保留它们，它们会立即被驱逐，导致生成不连贯。Recent Window 保证了"刚生成的 Token 至少存活 $W$ 步"。

### 6.5 容量 $K$ 与 Window $W$ 的关系

必须满足 $W < K$，否则没有空间留给 Heavy Hitters。通常 $W$ 占 $K$ 的 25%-50%。

## 7. 论文背景与动机

### 7.1 H2O 论文（Zhang et al., 2023）

论文《H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models》由 MIT-IBM Watson AI Lab 发表。论文的核心洞察来自对注意力分布的实证分析：在生成式推理中，少量"Heavy Hitter" Token 贡献了绝大部分注意力权重，而大量 Token 的注意力贡献可忽略。

### 7.2 时代背景

2023 年，LLM 上下文窗口从 4K 快速扩展到 32K、128K（如 GPT-4-32K、Claude-100K）。KV Cache 显存成为推理部署的最大障碍。H2O 提供了一种无需修改模型结构、无需重训练的纯推理时优化方案，极具工程价值。

### 7.3 相关工作：Scissorhands

Scissorhands（Liu et al., 2023）与 H2O 几乎同时提出，核心思想类似：基于注意力得分保留重要 Token。不同之处在于 Scissorhands 引入了"持久性"概念，将 Token 分为不同保留优先级。

## 8. 工程实践与调参直觉

### 8.1 容量 $K$ 的选择

- $K$ 太小：信息损失大，生成质量下降
- $K$ 太大：压缩效果不明显
- 经验值：$K$ 设为原始上下文长度的 10%-20% 通常能保持较好质量

### 8.2 Recent Window $W$ 的选择

- $W$ 太小：局部连贯性受损，可能出现语法错误
- $W$ 太大：挤占 Heavy Hitters 的空间
- 经验值：$W$ 设为 $K$ 的 25%-50%

### 8.3 驱逐频率

不需要每生成一个 Token 就执行一次驱逐（开销大）。可以每生成 $K-W$ 个 Token 执行一次批量驱逐，减少开销。

### 8.4 与其他技术组合

H2O 可以与以下技术正交组合：
- **KV 量化**（如 KIVI）：先压缩 Token 数，再降低每个元素的精度
- **GQA/MQA**：先减少头数，再压缩每头的缓存
- **PagedAttention**：在分页管理基础上执行驱逐

## 9. 常见误区与陷阱

### 9.1 "驱逐 = Attention Mask"

不是。驱逐是**物理删除** KV 缓存中的条目，而非在 Attention Mask 中置 $-\infty$。后者仍占用显存和计算量，只是将注意力权重置零；前者真正释放了显存。

### 9.2 "所有层可以独立驱逐"

错误。所有层必须驱逐**相同的 Token 索引**，否则不同层序列长度不一致。累积得分通常在所有层间共享或聚合后统一决策。

### 9.3 "Recent Window 可以省略"

危险。省略 Recent Window 会导致刚生成的 Token 因累积得分低而立即被驱逐，造成生成不连贯。Recent Window 是保证流畅性的安全网。

### 9.4 "驱逐后位置编码不变"

驱逐后，缓存的物理长度变短，但 Token 的逻辑位置（在原始序列中的位置）不变。需要维护一个"物理索引 → 逻辑位置"的映射，确保 RoPE 等位置编码正确应用。

### 9.5 忽视累积得分的初始化

新 Token 加入缓存时，其累积得分应初始化为 0（或一个小值）。如果初始化为高值，会错误地将其识别为 Heavy Hitter。

## 10. 与其他方法对比

| 方法 | 压缩方式 | 需要重训练？ | 压缩率 | 质量损失 |
| --- | --- | --- | --- | --- |
| H2O | 驱逐低注意力 Token | 否 | 50-80% | 小 |
| Scissorhands | 类似 H2O + 持久性 | 否 | 50-70% | 小 |
| StreamingLLM | 保留首尾 Token | 否 | 任意 | 中（丢失中间信息） |
| KIVI（量化） | KV 元素 INT2/INT4 量化 | 否/轻量 | 2-4x | 极小 |
| H2O + 量化 | 驱逐 + 量化 | 否 | 10-20x | 小 |
| GQA/MQA | 减少头数 | 是 | 4-8x | 极小 |
| MLA（DeepSeek） | 低秩压缩 KV | 是 | 10x+ | 极小 |

### 10.1 H2O vs StreamingLLM

StreamingLLM 的策略更简单：保留序列开头的几个 Token（Attention Sink）+ 最近 $W$ 个 Token，驱逐所有中间 Token。它不需要计算累积注意力得分，但会丢失中间的重要信息。H2O 更智能，但需要维护累积得分。

### 10.2 H2O vs 量化

H2O 减少 Token 数量（行压缩），量化减少每个元素的精度（列压缩）。两者正交，可组合使用达到更高压缩率。

## 11. 扩展阅读

- **H2O 论文**（Zhang et al., 2023）：《H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models》
- **Scissorhands**（Liu et al., 2023）：类似的注意力得分驱逐策略
- **StreamingLLM**（Xiao et al., 2023）：Attention Sink + Recent Window 的极简方案
- **KIVI**（Liu et al., 2024）：KV Cache 的 2-bit 量化
- **KVQuant**（Hooper et al., 2024）：KV Cache 量化综述
- **SnapKV**（Li et al., 2024）：基于注意力模式的更精细 KV 压缩
- **DeepSeek-V2 MLA**：通过低秩压缩从架构层面减少 KV Cache 大小
