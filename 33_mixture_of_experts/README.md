# 33 Mixture of Experts

## 1. 这个模块在做什么

### 1.1 背景与动机

在 Transformer 的发展历程中，一个核心矛盾始终困扰着研究者：**模型的参数容量与计算成本之间的矛盾**。Dense（稠密）模型如 GPT-3、LLaMA 等，其所有参数在每一次前向传播中都会被激活。这意味着如果你想翻倍模型的知识容量，就必须翻倍计算量（FLOPs），推理延迟和训练成本也随之翻倍。

Scaling Laws（缩放定律）告诉我们，模型性能随参数量呈幂律增长。但算力是有限的——单卡显存、集群通信带宽、训练时间都有硬约束。于是问题变成：**能否在不增加每次前向计算量的前提下，大幅增加模型的总参数量？**

### 1.2 核心思想：稀疏激活

Mixture of Experts（MoE，专家混合）的回答是：**稀疏激活**。MoE 保留了极大的总参数量（例如 1 万亿参数），但在每次前向传播中，只激活其中一小部分参数（例如 200 亿参数）来处理当前 Token。这样：

- **总参数量**决定模型的知识容量上限（"脑容量"大）
- **激活参数量**决定实际计算成本（"动用的脑细胞"少）

这就实现了"参数容量"与"计算成本"的解耦。

### 1.3 门控路由器

实现稀疏激活的关键组件是**门控路由器（Gating Router / Gate Network）**。对于每个输入 Token，路由器计算该 Token 应该分配给哪些"专家"（Expert）处理，以及各专家的权重。每个专家本质上是一个独立的 FFN（前馈神经网络）。只有被路由器选中的专家才会被激活计算，其余专家处于"休眠"状态。

### 1.4 在 Transformer 发展史中的位置

| 时间节点 | 里程碑 | 意义 |
| --- | --- | --- |
| 1991 | Adaptive Mixture of Local Experts（Jacobs et al.） | MoE 的原始思想，用于多任务学习 |
| 2017 | Sparsely-Gated MoE Layer（Shazeer et al., Google） | 首次将 MoE 引入 LSTM，提出 Top-K 路由 |
| 2021 | Switch Transformer（Fedus et al., Google） | Top-1 路由，将 MoE 与 Transformer 深度结合 |
| 2024 | DeepSeek-V3 / Mixtral 8x7B | MoE 成为主流大模型架构选择 |

如今，几乎所有前沿大模型（DeepSeek-V3、Mixtral、Qwen-MoE、GPT-4 据传也是 MoE）都采用了 MoE 架构。MoE 已从"可选优化"变为"必选架构"。

## 2. 所需数学知识

| 数学知识 | 在本文中的作用 |
| --- | --- |
| Softmax 函数 | 将路由器原始 logits 转换为概率分布，表示各专家被选中的倾向性 |
| Top-K 选择 | 从 $E$ 个专家中选出概率最大的 $k$ 个，实现稀疏激活 |
| 线性变换 $xW_g$ | 门控路由器的核心计算，将 $d$ 维输入映射到 $E$ 维专家打分空间 |
| 加权求和 | 将被选中专家的输出按路由权重加权合并 |
| 负载均衡约束 | 约束 Token 在各专家间的分配均匀，防止"赢者通吃" |
| 辅助损失函数 | 通过额外的损失项引导路由均衡，保证所有专家都能获得梯度更新 |
| 条件计算（Conditional Computation） | MoE 的理论基础：计算图结构随输入动态变化 |

### 2.1 Softmax 的回顾

$$\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=1}^{E} e^{z_j}}$$

在路由器中，$z = xW_g$ 是一个 $E$ 维向量，$\text{softmax}(z)_i$ 表示输入 $x$ 被分配给第 $i$ 个专家的概率。Softmax 保证所有概率之和为 1，且每个概率非负。

### 2.2 Top-K 操作的数学含义

Top-K 不是连续可微的操作。它返回概率向量中最大的 $k$ 个分量及其索引，其余分量置零。这引入了一个关键问题：**梯度只能通过被选中的 $k$ 个专家回传**，未被选中的专家在该步得不到任何梯度更新。这也是为什么需要辅助损失的原因。

## 3. 核心公式

### 3.1 门控路由

设有 $E$ 个专家网络 $\{FFN_1, FFN_2, \dots, FFN_E\}$，每个专家是一个独立的 FFN。输入 Token 的隐藏状态为 $x \in \mathbb{R}^d$。

门控网络首先计算各专家的原始打分（logits）：

$$z = x W_g, \quad W_g \in \mathbb{R}^{d \times E}$$

然后通过 Softmax 转换为概率分布：

$$G(x) = \text{softmax}(z) = \text{softmax}(x W_g)$$

其中 $G(x) \in \mathbb{R}^E$，$G(x)_i$ 表示第 $i$ 个专家被选中的概率。

### 3.2 Top-K 稀疏选择

只保留概率最大的前 $k$ 个专家（通常 $k=1$ 称为 Switch / Top-1 路由，$k=2$ 称为 Top-2 路由）：

$$\text{TopK}(G(x), k)_i = \begin{cases} G(x)_i & \text{若 } i \in \text{TopK 索引集合} \\ 0 & \text{否则} \end{cases}$$

### 3.3 加权混合输出

最终输出为被选中专家输出的加权和：

$$y = \sum_{i=1}^{E} \text{TopK}(G(x), k)_i \cdot FFN_i(x)$$

由于只有 $k$ 个分量非零，实际只需计算 $k$ 个专家的 FFN 前向，而非全部 $E$ 个。

### 3.4 归一化路由权重（重要变体）

在很多实现中（如 Mixtral、DeepSeek），选出的 Top-K 概率会重新归一化：

$$\tilde{g}_i = \frac{G(x)_i}{\sum_{j \in \text{TopK}} G(x)_j}, \quad i \in \text{TopK}$$

这样保证被选中专家的权重之和为 1，避免因丢弃其他专家导致输出尺度缩小。最终输出变为：

$$y = \sum_{i \in \text{TopK}} \tilde{g}_i \cdot FFN_i(x)$$

### 3.5 辅助负载均衡损失

如果不加约束，路由器可能陷入"赢者通吃"：少数专家被反复选中，其余专家因得不到梯度而无法学习。Switch Transformer 提出的辅助损失为：

$$L_{\text{aux}} = \alpha \cdot E \cdot \sum_{i=1}^{E} f_i \cdot P_i$$

其中：
- $f_i = \frac{\text{被路由到专家 } i \text{ 的 Token 数}}{\text{总 Token 数}}$，即专家 $i$ 的**实际负载频率**
- $P_i = \frac{1}{T}\sum_{t=1}^{T} G(x_t)_i$，即专家 $i$ 的**平均路由概率**
- $E$ 是专家总数，$\alpha$ 是损失权重（通常很小，如 $0.01$）

当所有专家均匀负载时，$f_i = P_i = \frac{1}{E}$，此时 $L_{\text{aux}} = E \cdot E \cdot \frac{1}{E^2} = 1$，达到最小值。任何不均衡都会使 $L_{\text{aux}} > 1$，从而产生梯度推动路由器均衡分配。

### 3.6 容量因子（Capacity Factor）

为了在分布式训练中高效处理 MoE，每个专家被分配一个固定大小的缓冲区（容量）：

$$\text{Capacity}_i = \left\lceil \frac{T}{E} \cdot \text{capacity\_factor} \right\rceil$$

其中 $T$ 是 Token 总数，$T/E$ 是均匀分配下每个专家应处理的 Token 数。`capacity_factor`（通常 1.0-1.5）是冗余系数。当路由到某专家的 Token 超过其容量时，多余 Token 被丢弃（Token Dropping），其 FFN 输出直接为零。

## 4. 小例子

### 4.1 设定

假设有 $E=4$ 个专家，$k=2$，输入维度 $d=4$。

输入向量 $x = [1.0, 0.5, -0.3, 0.8]$，门控权重矩阵：

$$W_g = \begin{bmatrix} 0.2 & 0.1 & 0.0 & 0.3 \\ 0.1 & 0.3 & 0.2 & 0.1 \\ 0.0 & 0.2 & 0.5 & 0.1 \\ 0.3 & 0.1 & 0.1 & 0.2 \end{bmatrix}$$

### 4.2 计算路由 logits

$$z = x W_g = [1.0 \times 0.2 + 0.5 \times 0.1 + (-0.3) \times 0.0 + 0.8 \times 0.3, \dots]$$

逐元素计算：

- $z_1 = 0.2 + 0.05 + 0 + 0.24 = 0.49$
- $z_2 = 0.1 + 0.15 - 0.06 + 0.08 = 0.27$
- $z_3 = 0.0 + 0.10 - 0.15 + 0.08 = 0.03$
- $z_4 = 0.3 + 0.05 - 0.03 + 0.16 = 0.48$

$$z = [0.49, 0.27, 0.03, 0.48]$$

### 4.3 Softmax 归一化

$$e^{z} = [e^{0.49}, e^{0.27}, e^{0.03}, e^{0.48}] \approx [1.632, 1.310, 1.030, 1.616]$$

$$\sum e^{z_i} \approx 5.588$$

$$G(x) \approx [0.292, 0.234, 0.184, 0.289]$$

### 4.4 Top-2 选择

最大的两个概率为 $G(x)_1 = 0.292$ 和 $G(x)_4 = 0.289$，对应专家 1 和专家 4。

### 4.5 归一化权重

$$\tilde{g}_1 = \frac{0.292}{0.292 + 0.289} = \frac{0.292}{0.581} \approx 0.503$$

$$\tilde{g}_4 = \frac{0.289}{0.581} \approx 0.497$$

### 4.6 最终输出

假设 $FFN_1(x) = [2.0, -1.0]$，$FFN_4(x) = [0.5, 3.0]$：

$$y = 0.503 \times [2.0, -1.0] + 0.497 \times [0.5, 3.0]$$

$$y = [1.006, -0.503] + [0.249, 1.490] = [1.255, 0.987]$$

专家 2 和专家 3 完全没有被激活——它们的参数不参与本次前向计算，也不产生梯度。

## 5. PyTorch 实现要点

### 5.1 基础版 SparseMoE

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SparseMoE(nn.Module):
    def __init__(self, d_model, d_ff, num_experts=8, k=2):
        super().__init__()
        self.k = k
        self.num_experts = num_experts
        # 门控路由器：将 d_model 维输入映射到 num_experts 维打分
        self.router = nn.Linear(d_model, num_experts, bias=False)
        # 专家列表：每个专家是一个独立的 FFN
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Linear(d_ff, d_model),
            )
            for _ in range(num_experts)
        ])

    def forward(self, x):
        # x: [batch, seq_len, d_model]
        B, S, D = x.shape
        x_flat = x.view(B * S, D)  # [B*S, D]

        # 1. 路由器打分
        logits = self.router(x_flat)            # [B*S, num_experts]
        probs = F.softmax(logits, dim=-1)       # [B*S, num_experts]

        # 2. 选出 Top-K 专家
        topk_probs, topk_indices = torch.topk(probs, self.k, dim=-1)
        # topk_probs: [B*S, k], topk_indices: [B*S, k]

        # 3. 重新归一化 Top-K 权重，使其和为 1
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)

        # 4. 分发到各专家计算（简单循环版，实际用分组批量处理）
        output = torch.zeros_like(x_flat)
        for i in range(self.k):
            expert_idx = topk_indices[:, i]  # 每个 token 选的第 i 个专家
            for e in range(self.num_experts):
                mask = (expert_idx == e)
                if mask.any():
                    expert_out = self.experts[e](x_flat[mask])
                    output[mask] += topk_probs[mask, i].unsqueeze(-1) * expert_out

        return output.view(B, S, D)
```

### 5.2 辅助负载均衡损失

```python
def load_balancing_loss(router_probs, topk_indices, num_experts):
    """
    router_probs: [B*S, E]  路由器输出的 softmax 概率
    topk_indices: [B*S, k]  每个token选中的专家索引
    """
    T = router_probs.shape[0]
    # f_i: 每个专家实际被选中的频率
    expert_mask = F.one_hot(topk_indices, num_experts).sum(dim=1)  # [T, E]
    f = expert_mask.float().mean(dim=0)  # [E]
    # P_i: 每个专家的平均路由概率
    P = router_probs.mean(dim=0)  # [E]
    # 辅助损失
    aux_loss = num_experts * (f * P).sum()
    return aux_loss
```

### 5.3 逐行解释

- `self.router = nn.Linear(d_model, num_experts, bias=False)`：门控路由器是一个无偏置的线性层，输出维度等于专家数。不加 bias 是因为 bias 会让某些专家天然获得加分，破坏均衡。
- `F.softmax(logits, dim=-1)`：将 logits 转为概率分布。
- `torch.topk(probs, self.k, dim=-1)`：返回概率最大的 $k$ 个值及其索引，这是稀疏激活的核心。
- `topk_probs / topk_probs.sum(...)`：重新归一化，保证被选中专家权重之和为 1。
- 循环分发部分是教学简化版，实际工程中用 `torch.scatter` 或 Expert Parallelism（专家并行）高效实现。
- `load_balancing_loss` 中的 `f` 是离散的选中频率，`P` 是连续的平均概率，二者乘积在均匀分布时最小。

## 6. 看代码时重点关注什么

### 6.1 路由器的 bias

大多数实现中路由器**不加 bias**。如果加了 bias，某些专家会获得恒定的加分，导致路由不均衡加剧。

### 6.2 Top-K 后是否重新归一化

不同框架处理不同：
- **Switch Transformer（Top-1）**：不重新归一化，直接用 softmax 概率作为权重
- **Mixtral / DeepSeek（Top-2）**：重新归一化，使权重和为 1

这个细节直接影响输出尺度，看代码时务必确认。

### 6.3 Token Dropping 与容量因子

在分布式训练中，每个专家被分配固定容量缓冲区。超出容量的 Token 被丢弃（输出直接为零）。这会导致信息损失，`capacity_factor` 需要权衡：太小丢 Token 多，太大浪费显存。

### 6.4 辅助损失的权重 $\alpha$

$\alpha$ 太大（如 0.1）会过度强制均衡，损害模型性能；太小（如 0.001）则无法有效防止路由崩塌。常用值为 $0.01$。

### 6.5 梯度传播路径

只有被选中的专家在该步获得梯度。这意味着：
- 如果某专家长期不被选中，它的参数永远不会更新（"死专家"问题）
- 辅助损失通过 $P_i$ 项为路由器提供连续梯度，即使某专家未被选中，路由器对其的打分也会被调整

### 6.6 Expert Parallelism（专家并行）

当专家数量很多（如 64、256）时，单个 GPU 放不下所有专家。实际工程中采用 Expert Parallelism：将不同专家分布到不同 GPU 上，通过 All-to-All 通信将 Token 路由到对应 GPU。这是 MoE 工程实现的核心难点。

## 7. 论文背景与动机

### 7.1 Sparsely-Gated MoE Layer（Shazeer et al., 2017）

Google 的 Shazeer 等人首次将 MoE 引入大规模深度学习。他们在 LSTM 中插入 MoE 层，使用 Top-2 路由 + 软性负载均衡损失，在机器翻译任务上实现了 1000 倍参数容量提升，但计算量仅增加约 2 倍。这篇论文奠定了现代 MoE 的基本范式。

### 7.2 Switch Transformer（Fedus et al., 2021）

Switch Transformer 将 Top-2 简化为 **Top-1 路由**（即"Switch"，每个 Token 只路由到 1 个专家），大幅简化了路由逻辑和通信开销。论文证明 Top-1 在相同计算预算下比 Top-2 更高效，并在 T5 基础上实现了 4-7 倍训练加速。

### 7.3 GShard（Lepikhin et al., 2020）

GShard 将 MoE 扩展到 6000 亿参数，首次系统性地解决了 MoE 在大规模分布式训练中的工程问题，包括 Expert Parallelism、容量因子、Top-2 路由的负载均衡等。

### 7.4 Mixtral 8x7B（Mistral AI, 2023）

Mixtral 是第一个被广泛使用的开源 MoE 大模型。它有 8 个专家，每次激活 2 个，总参数 46.7B，激活参数 12.9B。Mixtral 证明了 MoE 在开源生态中的可行性，性能媲美 LLaMA 2 70B 但推理速度快数倍。

## 8. 工程实践与调参直觉

### 8.1 专家数量 $E$ 的选择

- $E$ 太少（如 2-4）：稀疏性不足，MoE 优势不明显
- $E$ 太多（如 256+）：路由器学习难度增大，通信开销剧增
- 经验值：8-64 个专家是常见范围。DeepSeek-V3 用了 256 个细粒度专家（配合共享专家）

### 8.2 Top-K 中 $k$ 的选择

- $k=1$（Switch）：最稀疏，计算最省，但路由敏感性强
- $k=2$：最常见，兼顾稀疏性和鲁棒性
- $k$ 越大，越接近 Dense 模型，MoE 优势递减

### 8.3 粒度与专家大小

每个专家的 FFN 隐藏维度 $d_{ff}$ 决定了单个专家的容量。在总参数预算固定时：
- 专家多 + 每个专家小：路由更灵活，但单专家表达能力弱
- 专家少 + 每个专家大：单专家强，但路由组合少

DeepSeekMoE 的创新正是将专家做细粒度化（更多更小的专家），见下一章。

### 8.4 路由器噪声

部分实现（如 Shazeer 2017）在路由 logits 上加入高斯噪声：

$$z = xW_g + \epsilon, \quad \epsilon \sim \mathcal{N}(0, \text{softplus}(x W_{\text{noise}}))$$

噪声帮助探索更多路由组合，防止路由器过早收敛到固定模式。

## 9. 常见误区与陷阱

### 9.1 "MoE 等于模型集成"

不是。模型集成（Ensemble）是多个完整模型独立训练、推理时全部运行后合并输出。MoE 是单一模型内部的路由机制，专家共享下层 Transformer 层，且每次只激活部分专家。

### 9.2 "总参数 = 激活参数"

混淆这两个概念是初学者最常见的错误。例如 Mixtral 8x7B：
- **总参数**：约 46.7B（所有专家参数之和）
- **激活参数**：约 12.9B（每次前向实际参与计算的参数）
- 训练显存按总参数计算，推理 FLOPs 按激活参数计算

### 9.3 "专家有明确的专业分工"

实际上，MoE 的专家分工是**涌现**的，不是人为指定的。路由器通过训练自动学习哪些 Token 应该分给哪个专家。虽然有时能观察到语义聚集（如某些专家偏好处理标点符号），但大多数专家的"专长"是难以用人类语言描述的。

### 9.4 忽视负载均衡

不加辅助损失或 $\alpha$ 设太小，会导致路由崩塌：少数专家被反复选中，其余专家变成"死专家"永远不更新。这是 MoE 训练中最常见的失败模式。

### 9.5 推理时 batch 太小

MoE 在大 batch 下效率高（多 Token 可并行分发到不同专家）。batch=1 时，每次只有 $k$ 个专家被激活，其余专家的参数占用显存但闲置，效率极低。

## 10. 与其他方法对比

| 特性 | Dense FFN | 标准 MoE | Switch (Top-1) | DeepSeekMoE |
| --- | --- | --- | --- | --- |
| 激活比例 | 100% | $k/E$ | $1/E$ | $k/N_r$ + 共享专家 |
| 路由方式 | 无 | Top-2 | Top-1 | Top-K 细粒度 + 共享 |
| 负载均衡 | 不需要 | 辅助损失 | 辅助损失 | 辅助损失 + 补偿策略 |
| 知识隔离 | 无 | 有，但粗糙 | 有，较粗糙 | 精细隔离 |
| 通信开销 | 无 | 中等 | 较低 | 中等 |
| 代表模型 | GPT-3, LLaMA | GShard | Switch Transformer | DeepSeek-V3, Mixtral |

### 10.1 MoE vs Dense 的核心权衡

- **MoE 优势**：相同推理 FLOPs 下，总参数更大，知识容量更高
- **MoE 劣势**：显存占用大（所有专家都要驻留显存）、训练通信复杂、小 batch 推理效率低、路由不稳定

## 11. 扩展阅读

- **Sparsely-Gated Mixture-of-Experts Layer**（Shazeer et al., 2017）：MoE 的现代奠基论文
- **Switch Transformer**（Fedus et al., 2021）：Top-1 路由的系统性研究
- **GShard**（Lepikhin et al., 2020）：大规模 MoE 的工程实践
- **Mixtral of Experts**（Mistral AI, 2023）：开源 MoE 的里程碑
- **DeepSeek-V3 Technical Report**（2024）：细粒度 MoE + 无辅助损失的负载均衡策略
- **ST-MoE**（Zoph et al., 2022）：MoE 训练稳定性与微调技巧
- **Megatron-LM MoE**：NVIDIA 的 MoE 分布式训练框架实现
