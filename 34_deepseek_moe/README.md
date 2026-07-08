# 34 DeepSeekMoE

## 1. 这个模块在做什么

### 1.1 背景与动机

传统 Mixture of Experts（MoE）虽然通过稀疏激活实现了"大参数量、小计算量"的解耦，但在实际应用中暴露出一个根本性问题：**专家的知识划分过于粗糙**。

在标准 MoE 中（如 GShard、Mixtral），通常有 8-16 个"大专家"，每个专家的 FFN 隐藏维度很大（如 2048-14336）。问题在于：

1. **知识重叠（Knowledge Overlap）**：不同专家可能学到相似的知识，造成参数冗余。例如专家 1 和专家 2 都学到了"数学知识"，它们的参数有大量重叠。
2. **知识混杂（Knowledge Hybridity）**：一个专家内部可能混合了多个不相关的知识领域，因为路由器把不同类型的 Token 都分给了它。
3. **路由冗余**：由于专家粒度粗，路由器的选择空间有限，难以实现精确的知识分工。

DeepSeekMoE（DeepSeek-AI, 2024）针对这三个问题提出了系统性的解决方案，核心包含两大创新：

### 1.2 核心思想一：细粒度专家（Fine-Grained Experts）

将传统的一个"大专家"拆分成 $m$ 个"小专家"。例如，原本 8 个大专家（每个隐藏维度 2048），拆成 64 个小专家（每个隐藏维度 256）。在保持**总参数量和激活参数量不变**的前提下：

- 原本激活 Top-2（从 8 个中选 2 个）→ 现在激活 Top-16（从 64 个中选 16 个）
- 路由组合数从 $\binom{8}{2}=28$ 暴增到 $\binom{64}{16} \approx 10^{14}$
- 每个小专家更专注于一个细分知识片段，知识隔离更精确

### 1.3 核心思想二：共享专家（Shared Experts）

设置 $N_s$ 个**始终被激活**的共享专家，专门负责吸纳跨领域、跨 Token 的**共性通用知识**（如语法结构、常见搭配、通用推理模式）。这样：

- 路由专家（Routed Experts）不再需要重复学习通用知识，可以专注于垂直领域知识
- 共享专家的输出**不乘路由权重**，直接累加，形成稳定的"知识基座"
- 减少了路由专家间的知识冗余

### 1.4 在 Transformer 发展史中的位置

DeepSeekMoE 是 MoE 架构的一次重要进化。它在 DeepSeek-V2 和 DeepSeek-V3 中被实际采用，使得 DeepSeek-V3 以仅 37B 的激活参数实现了媲美 70B+ Dense 模型的性能，训练成本仅约 557 万美元。这证明了细粒度 MoE 在"效率-性能"权衡上的巨大优势。

| 演进阶段 | 代表 | 专家粒度 | 共享专家 | 路由组合 |
| --- | --- | --- | --- | --- |
| 标准 MoE | GShard, Mixtral | 粗（8-16个大专家） | 无 | 少 |
| 细粒度 MoE | DeepSeekMoE | 细（64-256个小专家） | 有 | 极多 |
| 无辅助损失 MoE | DeepSeek-V3 | 细 + 共享 | 有 | 极多 + 偏置补偿 |

## 2. 所需数学知识

| 数学知识 | 在本文中的作用 |
| --- | --- |
| 矩阵分块 / 参数划分 | 将一个大 FFN 的权重矩阵切分为多个小矩阵，实现细粒度专家 |
| 组合数 $\binom{n}{k}$ | 量化细粒度专家带来的路由组合空间扩展 |
| 加权求和 vs 直接累加 | 区分路由专家（乘权重）与共享专家（不乘权重）的输出合并方式 |
| Softmax + Top-K | 路由器的核心机制，从细粒度专家中选 Top-K |
| 偏置项补偿（Bias Compensation） | DeepSeek-V3 提出的无辅助损失负载均衡方法 |
| 知识分解假设 | 理论基础：复杂知识可分解为"共性知识" + "领域专属知识"的叠加 |

### 2.1 组合数与路由空间

标准 MoE：$E=8, k=2$，组合数为 $\binom{8}{2} = 28$。

细粒度 MoE：$E=64, k=16$（保持 $k/E$ 比例不变），组合数为 $\binom{64}{16} \approx 4.9 \times 10^{14}$。

路由组合空间扩大了约 $10^{13}$ 倍，这意味着模型能以极高的精度组合不同知识片段。

### 2.2 知识分解假设

DeepSeekMoE 的理论前提是：一个 Token 所需的知识可以分解为

$$\text{Knowledge}(x) = \text{Shared}(x) + \sum_{j} \text{Domain}_j(x)$$

其中 $\text{Shared}$ 是通用知识（所有 Token 都需要），$\text{Domain}_j$ 是领域专属知识（仅特定 Token 需要）。共享专家学习 $\text{Shared}$，路由专家学习 $\text{Domain}_j$。

## 3. 核心公式

### 3.1 标准 MoE 回顾

标准 MoE 的输出：

$$y_{\text{standard}} = \sum_{i \in \text{TopK}} g_i \cdot FFN_i(x)$$

其中 $g_i$ 是路由权重，$FFN_i$ 是大专家。

### 3.2 细粒度专家划分

将一个标准大专家 $FFN_i$（隐藏维度 $d_{ff}$）拆分为 $m$ 个小专家：

$$FFN_i(x) = \sum_{j=1}^{m} FFN_{i,j}^{\text{small}}(x)$$

每个小专家的隐藏维度为 $d_{ff}/m$。拆分后，总专家数从 $E$ 变为 $N_r = m \cdot E$，激活专家数从 $k$ 变为 $K_r = m \cdot k$。

### 3.3 DeepSeekMoE 完整公式

设有 $N_s$ 个共享专家 $\{FFN_1^{(s)}, \dots, FFN_{N_s}^{(s)}\}$ 和 $N_r$ 个路由专家 $\{FFN_1^{(r)}, \dots, FFN_{N_r}^{(r)}\}$。

门控路由器只对路由专家打分：

$$G(x) = \text{softmax}(x W_g), \quad W_g \in \mathbb{R}^{d \times N_r}$$

选出 Top-$K_r$ 个路由专家，归一化权重 $\tilde{g}_j$。

最终输出：

$$\boxed{y = \underbrace{\sum_{i=1}^{N_s} FFN_i^{(s)}(x)}_{\text{共享专家（无权重累加）}} + \underbrace{\sum_{j \in \text{TopK}} \tilde{g}_j \cdot FFN_j^{(r)}(x)}_{\text{路由专家（加权求和）}}}$$

### 3.4 关键区别：共享专家不乘路由权重

注意公式中共享专家部分是**直接累加**，没有乘以任何权重。这是因为：

1. 共享专家始终激活，不需要路由决策
2. 共性知识对所有 Token 都是等量需要的，不需要加权
3. 如果乘权重，会引入额外的尺度变化，破坏知识基座的稳定性

### 3.5 参数量分析

设原始标准 MoE 有 $E$ 个专家，每个专家 FFN 参数量为 $P_{\text{expert}} = 2 \times d \times d_{ff}$（两层线性变换）。

DeepSeekMoE 细粒度化后：
- 每个小路由专家参数量：$P_{\text{small}} = 2 \times d \times (d_{ff}/m) = P_{\text{expert}}/m$
- $N_r = mE$ 个小专家总参数：$mE \times P_{\text{expert}}/m = E \times P_{\text{expert}}$（与原来相同）
- 共享专家额外参数：$N_s \times P_{\text{small}}$

因此细粒度化本身不增加参数量，共享专家引入少量额外参数。

### 3.6 DeepSeek-V3 的无辅助损失负载均衡

DeepSeek-V3 提出了一种创新的负载均衡方法，**不使用辅助损失**，而是在路由 logits 上加一个偏置项 $b_i$：

$$z_i = (x W_g)_i + b_i$$

偏置 $b_i$ 是一个**不可学习**的动态调整量：
- 如果专家 $i$ 负载过重（被选次数多），则减小 $b_i$，降低其被选概率
- 如果专家 $i$ 负载过轻，则增大 $b_i$，提高其被选概率

$$b_i \leftarrow b_i + \gamma \cdot (\text{target\_load}_i - \text{actual\_load}_i)$$

其中 $\gamma$ 是更新速率。这种方法不引入梯度干扰，比辅助损失更优雅。

## 4. 小例子

### 4.1 设定

原始标准 MoE：$E=4$ 个大专家，每个隐藏维度 $d_{ff}=512$，Top-$k=2$。

DeepSeekMoE 细粒度化：$m=4$（每个大专家拆成 4 个小专家），$N_s=1$ 个共享专家。

拆分后：
- 路由专家数 $N_r = m \times E = 16$，每个隐藏维度 $d_{ff}/m = 128$
- 激活路由专家数 $K_r = m \times k = 8$
- 共享专家 1 个，隐藏维度 128

### 4.2 参数量对比

| 项目 | 标准 MoE | DeepSeekMoE |
| --- | --- | --- |
| 路由专家总参数 | $4 \times 2 \times d \times 512$ | $16 \times 2 \times d \times 128 = 4 \times 2 \times d \times 512$ |
| 共享专家参数 | 0 | $1 \times 2 \times d \times 128$ |
| 激活参数（不含共享） | $2 \times 2 \times d \times 512$ | $8 \times 2 \times d \times 128 = 2 \times 2 \times d \times 512$ |
| 路由组合数 | $\binom{4}{2}=6$ | $\binom{16}{8}=12870$ |

路由组合数从 6 暴增到 12870，知识组合能力提升约 2000 倍！

### 4.3 前向计算示例

输入 $x$，路由器对 16 个路由专家打分：

$$G(x) = \text{softmax}(xW_g) \in \mathbb{R}^{16}$$

假设 Top-8 选中的是专家 $\{2, 5, 7, 8, 10, 12, 14, 16\}$，归一化权重分别为 $\tilde{g}_j$。

共享专家 $FFN_1^{(s)}(x)$ 始终计算。

最终输出：

$$y = FFN_1^{(s)}(x) + \tilde{g}_2 FFN_2^{(r)}(x) + \tilde{g}_5 FFN_5^{(r)}(x) + \dots + \tilde{g}_{16} FFN_{16}^{(r)}(x)$$

### 4.4 知识分工的直觉

- 共享专家学到了："英语句子的主语通常在谓语前"这类通用语法知识
- 路由专家 2 可能学到了："数学公式中的变量符号处理"
- 路由专家 5 可能学到了："代码中的缩进处理"
- 路由专家 7 可能学到了："中文成语的语义"

由于共享专家已经处理了通用知识，路由专家不需要在每个专家中重复学习语法，可以更专注于细分领域。

## 5. PyTorch 实现要点

### 5.1 DeepSeekMoE 层实现

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class DeepSeekMoELayer(nn.Module):
    def __init__(self, d_model, d_ff, n_shared, n_routed, k_routed):
        """
        d_model:    输入维度
        d_ff:       每个小专家的隐藏维度（细粒度，较小）
        n_shared:   共享专家数量
        n_routed:   路由专家数量（细粒度，较多）
        k_routed:   每次激活的路由专家数
        """
        super().__init__()
        self.k_routed = k_routed
        self.n_routed = n_routed

        # 共享专家：始终激活，不经过路由
        self.shared_experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Linear(d_ff, d_model),
            )
            for _ in range(n_shared)
        ])

        # 路由专家：细粒度，数量多，每个较小
        self.routed_experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Linear(d_ff, d_model),
            )
            for _ in range(n_routed)
        ])

        # 路由器：只对路由专家打分
        self.router = nn.Linear(d_model, n_routed, bias=False)

    def forward(self, x):
        # x: [batch, seq_len, d_model]
        B, S, D = x.shape
        x_flat = x.view(B * S, D)

        # 1. 共享专家：直接累加，不乘权重
        shared_out = torch.zeros_like(x_flat)
        for exp in self.shared_experts:
            shared_out = shared_out + exp(x_flat)  # 直接累加，无路由权重

        # 2. 路由专家：Top-K 选通
        logits = self.router(x_flat)                    # [B*S, n_routed]
        probs = F.softmax(logits, dim=-1)               # [B*S, n_routed]
        topk_probs, topk_indices = torch.topk(
            probs, self.k_routed, dim=-1
        )                                                # [B*S, k_routed]
        # 重新归一化
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)

        # 3. 分发到路由专家计算并加权合并
        routed_out = torch.zeros_like(x_flat)
        for i in range(self.k_routed):
            expert_idx = topk_indices[:, i]  # 每个 token 的第 i 个选中专家
            for e in range(self.n_routed):
                mask = (expert_idx == e)
                if mask.any():
                    expert_out = self.routed_experts[e](x_flat[mask])
                    routed_out[mask] += topk_probs[mask, i].unsqueeze(-1) * expert_out

        # 4. 合并共享 + 路由
        return (shared_out + routed_out).view(B, S, D)
```

### 5.2 DeepSeek-V3 偏置补偿负载均衡

```python
class BiasBasedLoadBalancer:
    def __init__(self, num_experts, update_rate=0.0001):
        self.bias = torch.zeros(num_experts)
        self.update_rate = update_rate

    def update_bias(self, expert_counts, total_tokens):
        """
        expert_counts: [num_experts] 每个专家本步被选中的次数
        total_tokens:  本步总 token 数
        """
        target = total_tokens / num_experts  # 均匀目标
        # 负载过重的专家减小 bias，过轻的增大 bias
        self.bias += self.update_rate * (target - expert_counts.float())

    def apply_bias(self, logits):
        return logits + self.bias.to(logits.device)
```

### 5.3 逐行解释

- `self.shared_experts`：共享专家列表，每个是一个完整的 FFN。注意它们的隐藏维度 `d_ff` 与路由专家相同（都是细粒度的小维度）。
- `shared_out = shared_out + exp(x_flat)`：**关键——直接累加，不乘路由权重**。这与路由专家的加权求和形成对比。
- `self.router = nn.Linear(d_model, n_routed, bias=False)`：路由器只对路由专家打分，维度为 $n_routed$（数量多）。
- `torch.topk(probs, self.k_routed, ...)`：从大量细粒度专家中选出 $k_{routed}$ 个，这是细粒度路由的核心。
- `BiasBasedLoadBalancer`：DeepSeek-V3 的创新——用动态偏置代替辅助损失，不干扰主损失梯度。

## 6. 看代码时重点关注什么

### 6.1 共享专家的输出不乘权重

这是 DeepSeekMoE 最容易被忽略的细节。共享专家的输出是**直接累加**的：

```python
shared_out = shared_out + exp(x_flat)  # 正确：无权重
# 而不是
# shared_out = shared_out + gate * exp(x_flat)  # 错误
```

如果错误地给共享专家加了权重，会破坏共性知识基座的稳定性。

### 6.2 细粒度专家的维度计算

拆分时必须保证：$m \times (d_{ff}/m) = d_{ff}$，即小专家隐藏维度之和等于原大专家隐藏维度。否则会改变参数量或表达能力。

### 6.3 共享专家与路由专家的维度

在 DeepSeek 的实现中，共享专家的隐藏维度通常与单个路由专家相同（都是 $d_{ff}/m$），而不是与大专家相同。共享专家的数量 $N_s$ 通常很少（1-2 个）。

### 6.4 路由器只对路由专家打分

路由器的输出维度是 $N_r$（路由专家数），**不包括共享专家**。共享专家不参与路由决策。

### 6.5 偏置补偿 vs 辅助损失

DeepSeek-V3 用偏置补偿替代辅助损失，需要注意：
- 偏置 $b_i$ 不是可学习参数，不参与梯度回传
- 偏置的更新基于运行时统计，是一种控制论式的反馈调节
- 这种方法不干扰主损失梯度，训练更稳定

### 6.6 专家并行的分组

细粒度 MoE 的专家数量多（如 256），在多 GPU 分布式训练中需要更精细的 Expert Parallelism 分组。每个 GPU 负责一部分专家，All-to-All 通信量随专家数增加。

## 7. 论文背景与动机

### 7.1 DeepSeekMoE 论文（2024）

论文《DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models》由 DeepSeek-AI 团队发表。论文的出发点是：**如何让 MoE 中的专家实现"极致的专业化"（Ultimate Expert Specialization）**。

论文通过分析标准 MoE 的知识冗余和知识混杂问题，提出了细粒度专家 + 共享专家的双轨设计，并在 2B 到 16B 参数规模上验证了有效性。

### 7.2 时代背景

2023-2024 年，MoE 成为大模型架构的主流选择。但标准 MoE（如 Mixtral 8x7B）存在效率瓶颈：8 个专家中只激活 2 个，路由组合有限，专家间知识重叠严重。DeepSeek 团队需要在有限算力下追求极致效率，因此提出了更精细的 MoE 设计。

### 7.3 DeepSeek-V2 / V3 的实践

DeepSeek-V2 采用了 160 个路由专家 + 2 个共享专家的设计，每次激活 6 个路由专家。DeepSeek-V3 进一步扩展到 256 个路由专家 + 1 个共享专家，每次激活 8 个路由专家，并引入了无辅助损失的偏置补偿均衡策略。

## 8. 工程实践与调参直觉

### 8.1 拆分粒度 $m$ 的选择

- $m$ 太小（如 2）：细粒度效果不明显
- $m$ 太大（如 16+）：每个小专家太小，单专家表达能力不足
- 经验值：$m=4\sim8$ 是常见范围

### 8.2 共享专家数量 $N_s$

- $N_s=1\sim2$ 通常足够
- $N_s$ 太多会增加固定计算开销（共享专家始终激活），削弱稀疏性优势
- $N_s$ 太少可能无法充分覆盖共性知识

### 8.3 路由专家数与激活数的比例

保持 $K_r / N_r$ 与标准 MoE 的 $k/E$ 相同，以维持相同的激活参数比例。例如标准 MoE 是 $2/8 = 25\%$，细粒度 MoE 也应保持约 $25\%$ 的激活比例。

### 8.4 偏置更新速率 $\gamma$

DeepSeek-V3 中 $\gamma$ 设为很小的值（如 $10^{-4}$），使偏置调整缓慢而稳定。太快会导致路由振荡，太慢则无法及时纠正不均衡。

## 9. 常见误区与陷阱

### 9.1 "细粒度专家 = 更小模型"

错误。细粒度化保持总参数量和激活参数量不变，只是改变了专家的划分方式。它不是"缩小模型"，而是"重新切分知识空间"。

### 9.2 "共享专家也需要路由"

错误。共享专家的定义就是"始终激活、不经过路由"。如果给共享专家加了路由，它就变成了普通路由专家，失去了"共性知识基座"的作用。

### 9.3 "共享专家输出要乘权重"

常见实现错误。共享专家的输出直接累加，不乘任何权重。乘权重会引入不必要的尺度变化。

### 9.4 混淆 $K_r$ 和 $k$

细粒度化后，激活专家数从 $k$ 变为 $K_r = m \times k$。不要错误地仍用 $k$ 作为激活数，否则激活参数量会缩小 $m$ 倍。

### 9.5 忽视偏置补偿的初始化

偏置 $b_i$ 初始化为零。如果初始化为非零值，会在训练初期引入人为的路由偏好，破坏均衡。

## 10. 与其他方法对比

| 特性 | 标准 MoE | Switch (Top-1) | DeepSeekMoE | DeepSeek-V3 MoE |
| --- | --- | --- | --- | --- |
| 专家粒度 | 粗 | 粗 | 细 | 细 |
| 共享专家 | 无 | 无 | 有 | 有 |
| 负载均衡 | 辅助损失 | 辅助损失 | 辅助损失 | 偏置补偿（无辅助损失） |
| 知识隔离 | 弱 | 弱 | 强 | 强 |
| 路由组合 | 少 | 极少 | 极多 | 极多 |
| 训练稳定性 | 一般 | 一般 | 较好 | 好 |

### 10.1 DeepSeekMoE vs 标准 MoE 的核心优势

1. **知识隔离更精确**：细粒度专家各司其职，减少冗余
2. **路由组合更丰富**：组合数指数级增长，知识表达更灵活
3. **共性知识复用**：共享专家避免每个路由专家重复学习通用知识
4. **训练效率更高**：相同参数预算下，收敛更快、性能更好

### 10.2 偏置补偿 vs 辅助损失

| 方面 | 辅助损失 | 偏置补偿 |
| --- | --- | --- |
| 梯度干扰 | 有（附加损失项影响主损失梯度） | 无（不参与梯度回传） |
| 调参难度 | 需调 $\alpha$ 权重 | 需调 $\gamma$ 更新速率 |
| 均衡效果 | 间接（通过梯度引导） | 直接（通过运行时反馈） |
| 训练稳定性 | 可能波动 | 更平滑 |

## 11. 扩展阅读

- **DeepSeekMoE 论文**（DeepSeek-AI, 2024）：《DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models》
- **DeepSeek-V2 论文**（2024）：细粒度 MoE 的大规模实践，含 MLA + MoE 联合设计
- **DeepSeek-V3 Technical Report**（2024）：无辅助损失的偏置补偿策略、FP8 训练
- **Switch Transformer**（Fedus et al., 2021）：对比理解粗粒度路由的局限
- **Qwen-MoE**（Alibaba, 2023）：另一种细粒度 MoE 的实现思路
- **Expert Choice Routing**（Zhou et al., 2022）：让专家选择 Token（而非 Token 选择专家）的创新路由
