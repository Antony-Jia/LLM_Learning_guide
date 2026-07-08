# 19 FlashAttention-2

## 1. 这个模块在做什么

### 1.1 背景与动机

FlashAttention（初代）已经通过 IO 感知的分块算法实现了显著的加速，但 Tri Dao 在将其部署到实际大规模训练中时发现：**即使是 FlashAttention，其 GPU 利用率也远未达到理论峰值**。在 A100 GPU 上，初代 FlashAttention 的 MFU（Model FLOPs Utilization）仅约为 25-35%，而理论峰值可达 50-70%。

瓶颈不在 IO，而在 **GPU 线程并行度和指令调度效率**：

1. **并行度不足**：初代 FlashAttention 在 batch 和 head 维度上做并行，但序列维度未并行。当 batch size 较小、head 数较少时（如长序列微调场景），GPU 的 Streaming Multiprocessor（SM）利用率很低。
2. **非乘加（Non-MACC）指令过多**：初代在每次分块迭代中都执行除法归一化 $O = \tilde{O} / \ell$，而除法指令的吞吐量远低于乘加指令（FMA），成为流水线气泡。
3. **Warp 间通信开销**：初代将一个注意力块分配给一个 Thread Block，内部 4 个 Warp 之间通过 Shared Memory 通信，同步开销大。

### 1.2 核心思想

FlashAttention-2（Dao, 2023）在数学上与初代**完全等价**（输出一致），但通过三项关键优化大幅提升了 GPU 利用率：

1. **减少非 MACC 指令**：将除法归一化推迟到所有循环结束后只执行一次，循环内只做乘加（FMA）操作。
2. **序列维度并行**：除了 batch 和 head 维度，额外在序列维度上做并行切分，提升长序列场景的 GPU 占用率。
3. **Warp 级并行优化**：将 4 个 Warp 分配到 $K/V$ 的不同块上，每个 Warp 独立计算后再合并，减少 Shared Memory 通信。

### 1.3 在 Transformer 发展史中的位置

| 版本 | 关键优化 | MFU (A100) | 核心改进 |
| --- | --- | --- | --- |
| 标准 Attention | 无 | ~15% | 基准 |
| FlashAttention-1 | IO 感知分块 | ~35% | 在线 Softmax |
| FlashAttention-2 | Warp 并行 + 减少除法 | ~50-70% | 重排运算顺序 |
| FlashAttention-3 | H100 特化 | ~75% (H100) | FP8 + 异步拷贝 |

FlashAttention-2 的意义在于：它展示了在不改变数学定义的前提下，**纯实现层面的优化**可以带来近 2× 的加速。这使得大模型训练成本进一步降低，长序列训练更加普及。

## 2. 所需数学知识

### 2.1 算术化简与结合律

**概念**：利用乘法结合律和交换律，可以重新排列运算顺序而不改变结果。例如 $a \times b \times c = a \times c \times b$，但不同的排列在硬件上的执行效率不同。

**在 FA2 中的作用**：FA2 的核心数学变换就是利用结合律，将循环内的除法 $O = \tilde{O} / \ell$ 推迟到循环外。具体来说，循环内只维护未归一化的 $\tilde{O}$ 和 $\ell$，最后做一次 $O = \tilde{O} / \ell$。

### 2.2 GPU 执行模型

**概念**：
- **Warp**：GPU 的最小执行单元，包含 32 个线程，以锁步（lockstep）方式执行同一条指令
- **Thread Block / CTA**：由多个 Warp 组成，共享一块 Shared Memory
- **SM (Streaming Multiprocessor)**：GPU 的核心，可同时运行多个 Thread Block
- **FMA (Fused Multiply-Add)**：$a \times b + c$ 的融合指令，吞吐量最高
- **Non-MACC 指令**：除法、指数、比较等，吞吐量远低于 FMA

**在 FA2 中的作用**：FA2 的优化直接针对 GPU 执行模型——减少 Non-MACC 指令、优化 Warp 间分工、提升 SM 占用率。

### 2.3 矩阵乘法的分块与分配

**概念**：在 GPU 上实现矩阵乘法 $C = A \times B$ 时，通常将 $A$ 按行分块，每个 Warp/Thread Block 负责计算 $C$ 的一部分行。

**在 FA2 中的作用**：FA2 将 $Q$ 按行分块分配给不同的 Thread Block，每个 Block 内的 4 个 Warp 分别处理 $K/V$ 的不同块，最后在 Block 内合并。

## 3. 核心公式

### 3.1 初代 FlashAttention 的循环内更新

在初代 FlashAttention 中，每次处理一个新的 $K/V$ 块后，都需要立即做归一化：

$$O^{(i)} = \text{diag}(\ell^{(i)})^{-1} \tilde{O}^{(i)}$$

其中 $\tilde{O}^{(i)}$ 是未归一化的输出累加和，$\ell^{(i)}$ 是当前的分母。

完整的更新步骤（每次迭代）：

1. 计算新块的分数：$S_j = Q K_j^T$
2. 更新最大值：$m^{new} = \max(m, \text{rowmax}(S_j))$
3. 重缩放旧结果：$\tilde{O} \leftarrow e^{m - m^{new}} \tilde{O}$
4. 累加新块：$\tilde{O} \leftarrow \tilde{O} + e^{m_j - m^{new}} P_j V_j$
5. 更新分母：$\ell^{new} = e^{m - m^{new}} \ell + e^{m_j - m^{new}} \ell_j$
6. **立即归一化**：$O = \tilde{O} / \ell^{new}$ ← 这里的除法是瓶颈

每次迭代都执行步骤 6 的除法，而除法指令的吞吐量约为 FMA 的 1/16。

### 3.2 FA2 的延迟归一化

FA2 的核心数学变换：**在循环内不执行步骤 6 的除法**，只维护未归一化的 $\tilde{O}$ 和 $\ell$。

循环内的更新变为：

$$\tilde{O}^{new} = e^{m - m^{new}} \tilde{O}^{old} + e^{m_j - m^{new}} P_j V_j$$

$$\ell^{new} = e^{m - m^{new}} \ell^{old} + e^{m_j - m^{new}} \ell_j$$

$$m^{new} = \max(m, m_j)$$

注意这里**没有除法**，只有乘法（$e^{m - m^{new}}$ 是标量乘法）和加法。

**循环结束后**，只做一次全局归一化：

$$O = \text{diag}(\ell^{final})^{-1} \tilde{O}^{final}$$

### 3.3 正确性证明

为什么延迟归一化是等价的？

在初代中，第 $i$ 次迭代后的输出为：

$$O^{(i)} = \frac{\tilde{O}^{(i)}}{\ell^{(i)}}$$

而 $\tilde{O}^{(i)}$ 的递推关系为：

$$\tilde{O}^{(i)} = e^{m^{(i-1)} - m^{(i)}} \tilde{O}^{(i-1)} + e^{m_j - m^{(i)}} P_j V_j$$

$$\ell^{(i)} = e^{m^{(i-1)} - m^{(i)}} \ell^{(i-1)} + e^{m_j - m^{(i)}} \ell_j$$

由于 $\tilde{O}$ 和 $\ell$ 使用**完全相同的重缩放因子** $e^{m^{(i-1)} - m^{(i)}}$，它们的比值 $O = \tilde{O}/\ell$ 在任何中间步骤都相同。因此，我们可以在循环中只维护 $\tilde{O}$ 和 $\ell$，最后做一次除法即可。

**形式化证明**（数学归纳法）：

**基例**：第一次迭代后，$\tilde{O}^{(1)} = P_1 V_1$，$\ell^{(1)} = \ell_1$，$O^{(1)} = \tilde{O}^{(1)}/\ell^{(1)}$。显然成立。

**归纳步**：假设第 $i$ 次迭代后 $O^{(i)} = \tilde{O}^{(i)}/\ell^{(i)}$ 成立。第 $i+1$ 次迭代：

$$\tilde{O}^{(i+1)} = \alpha \tilde{O}^{(i)} + \beta P_{i+1} V_{i+1}$$

$$\ell^{(i+1)} = \alpha \ell^{(i)} + \beta \ell_{i+1}$$

其中 $\alpha = e^{m^{(i)} - m^{(i+1)}}$，$\beta = e^{m_{i+1} - m^{(i+1)}}$。

则：

$$\frac{\tilde{O}^{(i+1)}}{\ell^{(i+1)}} = \frac{\alpha \tilde{O}^{(i)} + \beta P_{i+1} V_{i+1}}{\alpha \ell^{(i)} + \beta \ell_{i+1}} = \frac{\alpha \ell^{(i)} O^{(i)} + \beta P_{i+1} V_{i+1}}{\alpha \ell^{(i)} + \beta \ell_{i+1}}$$

这正是初代算法中逐步归一化得到的结果。因此，延迟归一化等价。$\blacksquare$

### 3.4 Warp 级分配的数学表达

在 FA2 中，一个 Thread Block 处理 $Q$ 的一个块（$B_r$ 行），内部的 4 个 Warp 分别处理 $K/V$ 的不同块：

- Warp 0 处理 $K/V$ 的第 $0$ 块
- Warp 1 处理 $K/V$ 的第 $1$ 块
- Warp 2 处理 $K/V$ 的第 $2$ 块
- Warp 3 处理 $K/V$ 的第 $3$ 块

每个 Warp 独立计算自己的 $\tilde{O}_w$、$\ell_w$、$m_w$，然后 4 个 Warp 的结果通过 **tree reduction** 合并：

$$m_{block} = \max(m_{w0}, m_{w1}, m_{w2}, m_{w3})$$

$$\ell_{block} = \sum_{w=0}^{3} e^{m_w - m_{block}} \ell_w$$

$$\tilde{O}_{block} = \sum_{w=0}^{3} e^{m_w - m_{block}} \tilde{O}_w$$

这种分配方式减少了 Warp 间的 Shared Memory 通信（每个 Warp 独立完成自己的 $P_j V_j$ 计算），只在最后做一次轻量级的归约。

### 3.5 序列维度并行的切分

初代 FA1 只在 (batch, heads) 维度上做并行。当 batch_size × num_heads 小于 SM 数量时（如 batch=1, heads=32, SM=108），大量 SM 空闲。

FA2 额外在序列维度上切分 $Q$，将一个注意力头的前向传播分配给多个 Thread Block：

$$Q = \begin{bmatrix} Q_1 \\ Q_2 \\ \vdots \\ Q_T \end{bmatrix}$$

每个 $Q_t$ 块独立处理，输出 $O_t$ 直接写入 HBM（无需合并，因为不同 $Q$ 块之间没有依赖）。

并行度从 $B \times H$ 提升到 $B \times H \times T_q$，大幅提升长序列场景的 GPU 占用率。

## 4. 小例子

### 4.1 延迟归一化的手算

设 $Q = [2]$（标量），$K = [1, 2, 3, 4]$，$V = [10, 20, 30, 40]$，分两块，$d=1$（忽略缩放）。

**初代方式（每次归一化）**：

第一块 $K^{(1)}=[1,2]$，$V^{(1)}=[10,20]$：
- $S^{(1)} = [2, 4]$，$m^{(1)} = 4$
- $P^{(1)} = [e^{-2}, 1] = [0.135, 1.0]$
- $\ell^{(1)} = 1.135$
- $\tilde{O}^{(1)} = 0.135 \times 10 + 1.0 \times 20 = 21.35$
- **$O^{(1)} = 21.35 / 1.135 = 18.81$** ← 第一次除法

第二块 $K^{(2)}=[3,4]$，$V^{(2)}=[30,40]$：
- $S^{(2)} = [6, 8]$，$m^{(2)} = 8$
- $m^{new} = 8$
- 重缩放：$e^{4-8} = 0.0183$
- $\tilde{O}^{new} = 0.0183 \times 21.35 + 1.0 \times (0.135 \times 30 + 1.0 \times 40) = 0.391 + 44.05 = 44.44$
- $\ell^{new} = 0.0183 \times 1.135 + 1.135 = 1.156$
- **$O^{(2)} = 44.44 / 1.156 = 38.43$** ← 第二次除法

**FA2 方式（延迟归一化）**：

第一块：
- $\tilde{O}^{(1)} = 21.35$，$\ell^{(1)} = 1.135$，$m^{(1)} = 4$
- **不除法**，直接保存 $\tilde{O}^{(1)}$

第二块：
- $\tilde{O}^{new} = 44.44$，$\ell^{new} = 1.156$，$m^{new} = 8$
- **不除法**

循环结束：
- **$O = 44.44 / 1.156 = 38.43$** ← 只有一次除法

结果完全一致，但除法次数从 2 次减少到 1 次。对于 $T$ 个块，除法次数从 $T$ 次减少到 1 次。

### 4.2 Warp 合并的手算

假设 4 个 Warp 分别处理 4 个 $K/V$ 块，各自得到：

| Warp | $m_w$ | $\ell_w$ | $\tilde{O}_w$ |
| --- | --- | --- | --- |
| 0 | 4.0 | 1.135 | 21.35 |
| 1 | 6.0 | 1.135 | 44.05 |
| 2 | 8.0 | 1.135 | 44.05 |
| 3 | 5.0 | 1.135 | 21.35 |

**合并**：

- $m_{block} = \max(4, 6, 8, 5) = 8$
- $\ell_{block} = e^{4-8} \times 1.135 + e^{6-8} \times 1.135 + e^{8-8} \times 1.135 + e^{5-8} \times 1.135$
  $= (0.0183 + 0.135 + 1.0 + 0.0498) \times 1.135 = 1.203 \times 1.135 = 1.366$
- $\tilde{O}_{block} = e^{4-8} \times 21.35 + e^{6-8} \times 44.05 + e^{8-8} \times 44.05 + e^{5-8} \times 21.35$
  $= 0.391 + 5.947 + 44.05 + 1.063 = 51.45$
- $O = 51.45 / 1.366 = 37.66$

## 5. PyTorch 实现要点

### 5.1 FA2 风格的延迟归一化实现

```python
import torch

def flash_attention_2_forward(Q, K, V, block_size=64):
    """FlashAttention-2 风格的前向传播（延迟归一化）
    
    与 FA1 的关键区别：循环内不执行除法，只在最后归一化一次
    """
    batch, heads, seq_q, dim = Q.shape
    seq_k = K.shape[2]
    scale = 1.0 / (dim ** 0.5)
    
    # 初始化未归一化的状态
    O_tilde = torch.zeros(batch, heads, seq_q, dim, device=Q.device, dtype=Q.dtype)
    l = torch.zeros(batch, heads, seq_q, 1, device=Q.device, dtype=Q.dtype)
    m = torch.full((batch, heads, seq_q, 1), float('-inf'),
                   device=Q.device, dtype=Q.dtype)
    
    # 遍历 K/V 块
    for j in range(0, seq_k, block_size):
        K_j = K[:, :, j:j+block_size, :]
        V_j = V[:, :, j:j+block_size, :]
        
        # 计算 S_j = Q @ K_j^T * scale
        S_j = torch.matmul(Q, K_j.transpose(-1, -2)) * scale
        
        # 当前块的行最大值
        m_j = S_j.max(dim=-1, keepdim=True).values
        
        # 当前块的 exp(S - m_j)
        P_j = torch.exp(S_j - m_j)
        l_j = P_j.sum(dim=-1, keepdim=True)
        
        # 当前块的未归一化输出
        O_j = torch.matmul(P_j, V_j)
        
        # 在线合并（无除法！）
        m_new = torch.maximum(m, m_j)
        alpha = torch.exp(m - m_new)    # 旧块重缩放因子
        beta = torch.exp(m_j - m_new)   # 新块重缩放因子
        
        # 只做乘加，不做除法
        l_new = alpha * l + beta * l_j
        O_tilde_new = alpha * O_tilde + beta * O_j
        
        # 更新状态（注意：O_tilde 保持未归一化）
        O_tilde = O_tilde_new
        l = l_new
        m = m_new
    
    # 循环结束后，只做一次全局归一化
    O = O_tilde / l.clamp(min=1e-8)
    return O
```

### 5.2 FA1 与 FA2 的代码对比

```python
# === FA1 风格：每次迭代都归一化 ===
for j in range(0, seq_k, block_size):
    # ... 计算 S_j, m_j, P_j, l_j, O_j ...
    m_new = torch.maximum(m, m_j)
    alpha = torch.exp(m - m_new)
    beta = torch.exp(m_j - m_new)
    
    l_new = alpha * l + beta * l_j
    # FA1: 每次都做除法 ← 慢！
    O = (alpha * l * O + beta * O_j) / l_new.clamp(min=1e-8)
    l = l_new
    m = m_new

# === FA2 风格：延迟归一化 ===
for j in range(0, seq_k, block_size):
    # ... 计算 S_j, m_j, P_j, l_j, O_j ...
    m_new = torch.maximum(m, m_j)
    alpha = torch.exp(m - m_new)
    beta = torch.exp(m_j - m_new)
    
    l_new = alpha * l + beta * l_j
    # FA2: 不做除法，只做乘加 ← 快！
    O_tilde = alpha * O_tilde + beta * O_j
    l = l_new
    m = m_new

# FA2: 循环外只做一次除法
O = O_tilde / l.clamp(min=1e-8)
```

### 5.3 实际使用

```python
# FlashAttention-2 已集成在 PyTorch 2.0+ 和 flash-attn 库中

# 方式1: 使用 flash-attn 库
from flash_attn import flash_attn_func
output = flash_attn_func(Q, K, V, causal=True)  # 自动使用 FA2

# 方式2: 使用 PyTorch SDPA（会自动选择最优后端）
import torch.nn.functional as F
output = F.scaled_dot_product_attention(Q, K, V, is_causal=True)

# 方式3: 显式指定后端
from torch.nn.attention import SDPBackend, sdpa_kernel
with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    output = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
```

## 6. 看代码时重点关注什么

### 6.1 除法推迟的位置

FA2 最关键的改动就是将 `O = O_tilde / l` 从循环内移到循环外。在 CUDA 实现中，这减少了 $T-1$ 次除法指令（$T$ 为块数），而除法指令的延迟约为 FMA 的 4-8 倍。

### 6.2 重缩放因子的计算顺序

在 FA2 中，$e^{m - m^{new}}$ 的计算被移到了累加之前，且 $\tilde{O}$ 和 $\ell$ 使用相同的因子 $\alpha$。这允许编译器将 $\alpha$ 加载到寄存器中复用，减少重复计算。

### 6.3 Warp 分配策略

在 CUDA 实现中，一个 Thread Block 包含 4 个 Warp：
- **FA1**：4 个 Warp 协作处理同一个 $K/V$ 块，需要频繁的 Shared Memory 同步
- **FA2**：4 个 Warp 分别处理 4 个不同的 $K/V$ 块，独立计算后再合并，减少同步

### 6.4 反向传播中的优化

FA2 的反向传播也做了优化：减少了 softmax 的重计算中的非 MACC 指令，并优化了梯度矩阵的分块加载策略。

### 6.5 序列维度并行的边界处理

当 $Q$ 在序列维度上切分时，每个 $Q$ 块需要遍历所有 $K/V$ 块（对于因果注意力，只需遍历到 $Q$ 块对应的位置）。不同 $Q$ 块之间完全独立，无需通信。

## 7. 论文背景与动机

### 7.1 论文出处

FlashAttention-2 由 Tri Dao 于 2023 年 7 月发布，论文标题为 *"FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning"*。这是一篇技术报告而非正式会议论文，因为其核心贡献是工程优化而非新算法。

### 7.2 时代背景

2023 年中，大模型训练规模急剧增长，长序列（32K-128K）需求旺盛。FA1 虽然解决了 IO 瓶颈，但在实际部署中 GPU 利用率仍不理想。Tri Dao 在与多家公司的合作中发现了 FA1 的并行度和指令效率问题，从而开发了 FA2。

### 7.3 核心贡献

1. **延迟归一化**：减少非 MACC 指令，提升指令级并行
2. **序列维度并行**：提升长序列场景的 SM 占用率
3. **Warp 级优化**：减少 Warp 间通信，提升 Warp 级并行
4. **实测加速**：在 A100 上达到 50-70% MFU，约为 FA1 的 2×

## 8. 工程实践与调参直觉

### 8.1 何时选择 FA2 而非 FA1

- **几乎所有场景都应优先使用 FA2**，因为它在数学上等价且更快
- FA1 仅在极少数旧硬件（如 V100）上可能更兼容

### 8.2 长序列训练的收益

FA2 的序列维度并行在长序列（$N > 4096$）场景下收益最大。当 batch_size=1（如推理或长文档微调）时，FA2 的加速比可达 2-3×。

### 8.3 与 Tensor Core 的配合

FA2 的分块大小经过精心调优以匹配 Tensor Core 的矩阵乘法尺寸（通常为 16×16 或 128×128），确保 GEMM 操作能充分利用 Tensor Core。

## 9. 常见误区与陷阱

### 9.1 误区：FA2 是一种新算法

**错误**！FA2 的数学输出与 FA1 和标准注意力**完全一致**。它只是改变了计算顺序和 GPU 资源分配策略，是一种实现优化。

### 9.2 误区：延迟归一化会导致数值不稳定

**不完全正确**。延迟归一化本身不会引入额外的数值误差，因为 $\tilde{O}$ 和 $\ell$ 使用相同的重缩放因子。但在 FP16 下，$\tilde{O}$ 的值可能非常大（未归一化的累加和），需要注意溢出。实际实现中通常在 FP32 寄存器中维护 $\tilde{O}$ 和 $\ell$。

### 9.3 陷阱：混淆 FA1 和 FA2 的接口

某些库中 FA1 和 FA2 的接口略有不同（如 `flash_attn_func` vs `flash_attn_varlen_func`）。使用时需确认调用的版本。

### 9.4 陷阱：序列维度并行的反向传播

FA2 的序列维度并行在前向传播中无依赖，但反向传播需要为每个 $Q$ 块重新计算对应的 softmax 中间状态。这增加了反向传播的复杂度，但由于计算远快于 IO，总体仍更快。

## 10. 与其他方法对比

| 特性 | 标准 Attention | FA1 | FA2 | FA3 |
| --- | --- | --- | --- | --- |
| 精确性 | 精确 | 精确 | 精确 | 精确 |
| IO 优化 | 无 | 有 | 有 | 有 |
| 指令优化 | 无 | 部分 | 全面 | 全面 |
| 并行维度 | batch, head | batch, head | batch, head, seq | batch, head, seq |
| MFU (A100) | ~15% | ~35% | ~50-70% | N/A |
| MFU (H100) | ~10% | ~30% | ~45% | ~75% |
| FP8 支持 | 否 | 否 | 否 | 是 |

### FA2 vs FA1

- **数学等价**：输出完全一致
- **速度**：FA2 比 FA1 快约 2×（在 A100 上）
- **并行度**：FA2 额外支持序列维度并行
- **指令效率**：FA2 减少了非 MACC 指令

### FA2 vs FA3

- FA3（2024年）针对 H100 架构优化，利用 TMA（Tensor Memory Accelerator）和异步拷贝
- FA3 支持 FP8 计算，进一步提升吞吐量
- FA2 在 A100 上仍是最佳选择

## 11. 扩展阅读

- **原始论文**：Dao, "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning", 2023
- **FlashAttention-1 论文**：Dao et al., NeurIPS 2022（建议先阅读）
- **flash-attn 库**：https://github.com/Dao-AILab/flash-attention
- **FlashAttention-3 论文**：Shah et al., "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision", 2024
- **GPU 执行模型参考**：NVIDIA CUDA C++ Programming Guide
- **Tri Dao 的博客**：https://tridao.me/（包含大量关于注意力优化的技术细节）
- **xformers 库**：https://github.com/facebookresearch/xformers（Meta 的注意力优化库）
