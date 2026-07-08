# 17 QLoRA

## 1. 这个模块在做什么

### 1.1 背景与动机

大语言模型（LLM）的参数规模从 GPT-2 的 1.5B 一路飙升到 LLaMA-65B、甚至 175B 级别。然而，**全参数微调**（Full Fine-Tuning）一个 65B 模型需要超过 780GB 的显存（包含模型权重、梯度、优化器状态），这远远超出了单张消费级显卡（如 RTX 4090 的 24GB）的能力。即便使用 LoRA（Low-Rank Adaptation），在 16-bit 精度下加载一个 65B 模型仍需约 130GB 显存，至少需要两张 80GB 的 A100。

QLoRA（Quantized Low-Rank Adaptation）由 Dettmers 等人在 2023 年提出，其核心目标是：**在保持与全参数微调相当精度的前提下，将 65B 模型的微调显存需求压缩到单张 48GB 显卡以内**。

### 1.2 核心思想

QLoRA 的核心思想可以概括为一句话：**把基模型冻结并压缩到 4-bit，只在旁路添加少量可训练的低秩参数（LoRA），这些低秩参数以 16-bit 精度训练**。

具体来说，QLoRA 引入了三项关键技术：

1. **NF4（NormalFloat4）量化数据格式**：一种基于正态分布分位数的 4-bit 数据格式，使得每个量化区间内包含等量的权重值，从而在信息论意义上最大化量化精度。
2. **双重量化（Double Quantization）**：对量化过程中产生的缩放常数本身再次进行量化，进一步压缩显存。
3. **分页优化器（Paged Optimizers）**：利用 NVIDIA 的统一内存（Unified Memory）机制，在显存溢出时自动将优化器状态转移到 CPU 内存，避免 OOM。

### 1.3 在 Transformer 发展史中的位置

| 时间 | 里程碑 | 显存效率提升 |
| --- | --- | --- |
| 2019 | 全参数微调 | 基准（最慢） |
| 2021 | LoRA | 训练参数减少 10000×，但基模型仍需 16-bit 加载 |
| 2023 | QLoRA | 基模型 4-bit 压缩，65B 模型单卡可训 |

QLoRA 是 **参数高效微调（PEFT）** 与 **模型量化** 两条技术路线的交汇点，它证明了"4-bit 基模型 + 16-bit 低秩适配器"可以达到全参数 16-bit 微调的精度，这一发现极大降低了大模型微调的硬件门槛。

## 2. 所需数学知识

### 2.1 分位数与分位函数（Quantile Function）

**概念**：给定一个连续概率分布 $F(x)$，其分位函数 $Q(p) = F^{-1}(p)$ 将概率 $p \in [0,1]$ 映射到对应的分位点 $x$。对于标准正态分布 $\mathcal{N}(0,1)$，分位函数 $Q(p) = \Phi^{-1}(p)$。

**在 QLoRA 中的作用**：NF4 格式的核心就是利用正态分布的分位函数来构造 16 个非均匀分布的量化格点。由于神经网络权重通常近似服从正态分布，用分位数划分区间可以保证每个区间内落入的权重数量大致相等，从而最小化量化误差。

### 2.2 块量化（Block-wise Quantization）

**概念**：将一个大权重张量分成若干小块（block），每个块独立计算自己的缩放常数（scale）。例如块大小为 64，则每 64 个权重共享一个浮点缩放常数 $c$。

**在 QLoRA 中的作用**：块量化使得每个块内的权重动态范围被独立处理，避免了全局量化时小数值被"淹没"的问题。代价是每个块需要一个额外的浮点缩放常数，双重量化就是用来压缩这部分开销的。

### 2.3 信息熵与最优量化

**概念**：对于一个离散化方案，如果每个量化区间内落入的概率质量相等，则量化误差的期望最小。这是因为均匀分布的量化格点在信息熵意义上携带了最大的信息量。

**在 QLoRA 中的作用**：NF4 的设计直接基于这一原理——通过正态分布分位数构造等概率区间，使得 4-bit（16 个格点）的量化精度逼近理论最优。

### 2.4 低秩分解（Low-Rank Decomposition）

**概念**：将一个权重更新矩阵 $\Delta W \in \mathbb{R}^{d \times k}$ 分解为两个低秩矩阵的乘积 $\Delta W = BA$，其中 $B \in \mathbb{R}^{d \times r}$，$A \in \mathbb{R}^{r \times k}$，$r \ll \min(d, k)$。

**在 QLoRA 中的作用**：QLoRA 继承了 LoRA 的低秩分解思想，可训练参数仅为 $B$ 和 $A$（以 16-bit 存储），而基模型 $W$ 被冻结并量化为 4-bit。前向传播时 $W$ 被实时反量化为 16-bit 参与计算。

## 3. 核心公式

### 3.1 NF4 量化格点的构造

NF4 基于标准正态分布 $\mathcal{N}(0,1)$ 的分位数构造 16 个量化格点。具体步骤如下：

**第一步**：在 $[0, 1]$ 上均匀取 16 个概率值，但需保证 0 是其中一个格点（因为正态分布的均值是 0，权重经常为 0 附近）。

将 $[-1, 1]$ 范围归一化后，取 16 个等距分位概率：

$$p_i = \frac{i}{2^4 - 1}, \quad i = 0, 1, \ldots, 15$$

但实际 NF4 的构造更精细，它分别处理负半轴和正半轴。对于正半轴，取 8 个分位点：

$$p_i^{+} = \frac{i + 1}{2^4 / 2 + 1}, \quad i = 0, 1, \ldots, 7$$

对应的正态分位数为 $\Phi^{-1}(p_i^{+})$，然后归一化到 $[-1, 1]$。负半轴对称取值，并强制包含 0。

最终 NF4 的 16 个格点（近似值）为：

| 索引 | 格点值 | 索引 | 格点值 |
| --- | --- | --- | --- |
| 0 | -1.0 | 8 | 0.0 |
| 1 | -0.6962 | 9 | 0.0796 |
| 2 | -0.5251 | 10 | 0.1609 |
| 3 | -0.3949 | 11 | 0.2461 |
| 4 | -0.2844 | 12 | 0.3379 |
| 5 | -0.1848 | 13 | 0.4407 |
| 6 | -0.0911 | 14 | 0.5626 |
| 7 | -0.0000 | 15 | 1.0 |

可以看到，格点在 0 附近密集，在两端稀疏，完美匹配正态分布权重的分布特征。

### 3.2 量化与反量化

设权重块 $W \in \mathbb{R}^{B}$（$B$ 为块大小，通常为 64），块缩放常数为 $c$（即该块权重的最大绝对值）。

**量化过程**：

$$q_i = \text{argmin}_{q \in \text{NF4}} \left| \frac{w_i}{c} - q \right|$$

即对每个归一化权重 $w_i / c$，找到最近的 NF4 格点，存储其 4-bit 索引。

**反量化过程**：

$$\tilde{w}_i = c \cdot \text{qmap}(q_i)$$

其中 $\text{qmap}$ 是从 4-bit 索引到 NF4 格点值的查表操作。

### 3.3 双重量化（Double Quantization）

在块量化中，每个块需要一个浮点缩放常数 $c$。如果块大小为 64，则每 64 个权重需要 1 个 32-bit float 常数，额外开销为 $32/64 = 0.5$ bit/权重。

双重量化的思路是：**把这些缩放常数本身也当作一组浮点数，再做一次 8-bit 量化**。

设一组块缩放常数为 $\{c_1, c_2, \ldots, c_N\}$，对其进行 8-bit 量化：

$$c_j^{quant} = \text{quant8}(c_j), \quad c_2 = \text{scale}(\{c_j\})$$

反量化时：

$$\tilde{c}_j = c_2 \cdot \text{dequant8}(c_j^{quant})$$

这样，每个缩放常数的存储从 32-bit 降为 $8 + 32/N \approx 8$ bit。对于块大小 64，额外开销从 0.5 bit/权重降至 $(8 + 32/256)/64 \approx 0.127$ bit/权重，节省了约 0.37 bit/权重。对于 65B 模型，这节省了约 3GB 显存。

### 3.4 QLoRA 的前向与反向传播

前向传播中，对于一层线性层 $W \in \mathbb{R}^{d_{out} \times d_{in}}$：

$$h = W^{quant} x + \Delta W \cdot x = \text{dequant}(W^{4bit}) x + B A x$$

其中 $W^{quant}$ 是 4-bit 量化的冻结基模型权重，$\Delta W = BA$ 是 LoRA 低秩适配器（$B \in \mathbb{R}^{d_{out} \times r}$，$A \in \mathbb{R}^{r \times d_{in}}$，以 16-bit BF16 存储）。

反向传播时，梯度只流过 $B$ 和 $A$，基模型 $W$ 保持冻结且不更新。

### 3.5 显存占用分析

对于一个有 $P$ 个参数的模型：

| 组件 | 全参数微调 | LoRA (16-bit) | QLoRA |
| --- | --- | --- | --- |
| 基模型权重 | $2P$ (FP16) | $2P$ (FP16) | $0.5P$ (NF4) |
| LoRA 参数 | 0 | $2 \times 2Pr$ (FP16) | $2 \times 2Pr$ (BF16) |
| 梯度 | $2P$ | $\approx 0$ (仅 LoRA) | $\approx 0$ (仅 LoRA) |
| 优化器状态 | $8P$ (AdamW) | $\approx 0$ | $\approx 0$ (分页) |
| **总计** | $\approx 12P$ | $\approx 2P$ | $\approx 0.5P$ |

对于 $P = 65\text{B}$：QLoRA 约 33GB（基模型）+ 少量 LoRA 参数，可在单张 48GB 显卡上微调。

## 4. 小例子

### 4.1 NF4 量化手算

假设我们有一个权重块（块大小为 8，实际中通常为 64）：

$$W = [0.528, -0.231, 0.068, -0.842, 0.391, -0.156, 0.712, 0.003]$$

**第一步**：计算块缩放常数 $c = \max(|W|) = 0.842$。

**第二步**：归一化 $W / c$：

$$\hat{W} = [0.627, -0.274, 0.081, -1.0, 0.464, -0.185, 0.846, 0.004]$$

**第三步**：对每个归一化值找最近的 NF4 格点。

以 $\hat{w}_0 = 0.627$ 为例，查 NF4 格点表，最近的格点是索引 14（值 0.5626）。存储 4-bit 索引 `14`（二进制 `1110`）。

以 $\hat{w}_3 = -1.0$ 为例，最近的格点是索引 0（值 -1.0）。存储索引 `0`（二进制 `0000`）。

以 $\hat{w}_7 = 0.004$ 为例，最近的格点是索引 8（值 0.0）。存储索引 `8`（二进制 `1000`）。

**第四步**：反量化恢复。对于 $\hat{w}_0$，反量化为 $\tilde{w}_0 = 0.842 \times 0.5626 = 0.474$。原始值 0.528，量化误差为 $|0.528 - 0.474| = 0.054$。

### 4.2 双重量化手算

假设我们有 4 个块的缩放常数：$c = [0.842, 0.531, 0.927, 0.615]$。

**第一次量化**：每个 $c_j$ 以 32-bit float 存储，共 $4 \times 32 = 128$ bit。

**第二次量化**：对 $c$ 做 8-bit 量化。计算 $c_2 = \max(c) = 0.927$，归一化 $c / c_2 = [0.908, 0.573, 1.0, 0.663]$，量化为 8-bit 整数 $[231, 146, 255, 169]$。

存储开销：4 个 8-bit 整数 + 1 个 32-bit $c_2$ = $4 \times 8 + 32 = 64$ bit，比原来的 128 bit 节省了一半。

## 5. PyTorch 实现要点

### 5.1 NF4 量化的简化实现

```python
import torch
import torch.nn as nn

# NF4 格点（16个值，基于正态分布分位数）
NF4_QMAP = torch.tensor([
    -1.0, -0.6962, -0.5251, -0.3949, -0.2844,
    -0.1848, -0.0911, 0.0, 0.0796, 0.1609,
    0.2461, 0.3379, 0.4407, 0.5626, 0.7229, 1.0
])

def quantize_nf4(w_fp32, block_size=64):
    """将 FP32 权重量化为 NF4 格式
    w_fp32: [out_features, in_features] 的权重矩阵
    返回: quantized_indices (int8存储4bit), scales (FP32 每块的缩放常数)
    """
    # 展平并分块
    w_flat = w_fp32.flatten()
    num_blocks = w_flat.numel() // block_size
    w_blocks = w_blocks = w_flat[:num_blocks * block_size].view(num_blocks, block_size)
    
    # 每块计算缩放常数 = max(|w|)
    scales = w_blocks.abs().max(dim=1).values  # [num_blocks]
    
    # 归一化到 [-1, 1]
    w_normalized = w_blocks / scales.unsqueeze(1).clamp(min=1e-8)
    
    # 对每个权重找最近的 NF4 格点
    # w_normalized: [num_blocks, block_size], NF4_QMAP: [16]
    # 计算距离矩阵并取 argmin
    distances = (w_normalized.unsqueeze(-1) - NF4_QMAP.unsqueeze(0).unsqueeze(0)).abs()
    indices = distances.argmin(dim=-1)  # [num_blocks, block_size]
    
    return indices.to(torch.uint8), scales

def dequantize_nf4(indices, scales, block_size=64):
    """将 NF4 量化数据反量化为 FP32"""
    num_blocks = indices.shape[0]
    # 查表获取格点值
    q_values = NF4_QMAP[indices]  # [num_blocks, block_size]
    # 乘以缩放常数恢复
    w_dequant = q_values * scales.unsqueeze(1)
    return w_dequant.view(-1)
```

### 5.2 QLoRA 线性层的实现

```python
class QLoRALinear(nn.Module):
    """QLoRA 线性层：4-bit 基模型 + 16-bit LoRA 适配器"""
    def __init__(self, in_features, out_features, r=8, alpha=16):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r  # LoRA 秩
        self.scaling = alpha / r  # LoRA 缩放因子
        
        # 基模型权重（量化为 NF4，冻结不训练）
        # 实际中使用 bitsandbytes 库的 Params4bit
        self.register_buffer('weight_indices', None)  # 4-bit 索引
        self.register_buffer('weight_scales', None)    # 块缩放常数
        
        # LoRA 适配器（BF16，可训练）
        self.lora_A = nn.Parameter(torch.randn(r, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        # 注意 B 初始化为 0，保证训练开始时 ΔW = 0
    
    def forward(self, x):
        # 1. 实时反量化基模型权重
        weight = dequantize_nf4(self.weight_indices, self.weight_scales)
        weight = weight.view(self.out_features, self.in_features)
        
        # 2. 基模型前向（FP16 精度计算）
        out = torch.nn.functional.linear(x, weight)
        
        # 3. LoRA 旁路前向
        lora_out = torch.nn.functional.linear(
            torch.nn.functional.linear(x, self.lora_A), 
            self.lora_B
        ) * self.scaling
        
        return out + lora_out
```

### 5.3 使用 bitsandbytes 的实际用法

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
import torch

# 配置 QLoRA 量化参数
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                    # 启用 4-bit 量化
    bnb_4bit_quant_type="nf4",            # 使用 NF4 格式
    bnb_4bit_compute_dtype=torch.bfloat16, # 计算精度
    bnb_4bit_use_double_quant=True,       # 启用双重量化
)

# 加载模型（4-bit）
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-65b",
    quantization_config=bnb_config,
    device_map="auto"  # 自动分配到可用设备
)

# 添加 LoRA 适配器
from peft import LoraConfig, get_peft_model
lora_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# 输出: trainable params: 13,631,488 || all params: 65,994,588,672 || trainable%: 0.02%
```

## 6. 看代码时重点关注什么

### 6.1 实时反量化（On-the-fly Dequantization）

QLoRA 的核心性能权衡在于：4-bit 权重在前向传播时**必须先反量化为 16-bit**，执行矩阵乘法后立即释放。这意味着显存中**不长期驻留 16-bit 基权重**，但计算时会有额外的反量化开销。在代码中，这个操作通常被融合为自定义 CUDA kernel 以减少开销。

### 6.2 LoRA 初始化的细节

```python
self.lora_A = nn.Parameter(torch.randn(r, in_features) * 0.01)
self.lora_B = nn.Parameter(torch.zeros(out_features, r))
```

- $A$ 用 Kaiming 均匀初始化（或高斯初始化）
- $B$ **初始化为零**

这保证了训练开始时 $\Delta W = BA = 0$，模型输出与原始基模型完全一致，不会因为随机初始化的 LoRA 参数破坏预训练模型的行为。

### 6.3 块大小（Block Size）的选择

块大小通常为 64。块越小，量化精度越高（每个块的动态范围更匹配），但缩放常数越多，显存开销越大。双重量化就是用来缓解这个矛盾的。

### 6.4 计算精度与存储精度的分离

QLoRA 中存在三种精度：
- **存储精度**：基模型 4-bit（NF4），LoRA 参数 16-bit（BF16）
- **计算精度**：反量化后用 BF16 或 FP16 计算
- **优化器精度**：通常 FP32（分页优化器）

在代码中要特别注意 `bnb_4bit_compute_dtype` 参数，它决定了矩阵乘法的计算精度。

## 7. 论文背景与动机

### 7.1 论文出处

QLoRA 发表于 2023 年 NeurIPS，论文标题为 *"QLoRA: Efficient Finetuning of Quantized LLMs"*，作者为 Tim Dettmers、Artidoro Pagnoni、Ari Holtzman、Luke Zettlemoyer（华盛顿大学）。

### 7.2 时代背景

2023 年初，LLaMA 系列开源模型发布后，社区迫切希望在自己的硬件上微调这些模型。但 65B 模型的全参数微调需要多张 A100，普通研究者无法负担。LoRA 虽然减少了训练参数，但基模型仍需以 16-bit 加载。QLoRA 的出现将门槛进一步降低到单卡 48GB。

### 7.3 关键发现

论文最重要的实验结论是：**NF4 量化的基模型 + LoRA 微调可以达到与 16-bit 全参数微调相当的精度**。作者在多个基准测试（MMLU、GSM8K 等）上验证了这一点，甚至引入了 Guanaco 系列（基于 QLoRA 微调的 OASST1 模型），在 Vicuna benchmark 上达到了 ChatGPT 99.3% 的水平。

## 8. 工程实践与调参直觉

### 8.1 LoRA 秩 $r$ 的选择

- $r = 8$：适用于简单任务（如风格微调）
- $r = 16$：适用于中等复杂度任务（推荐默认值）
- $r = 64$：适用于复杂任务（如代码生成、数学推理）

直觉：$r$ 越大，LoRA 适配器的表达能力越强，但也更容易过拟合。对于大多数指令微调任务，$r = 16$ 足够。

### 8.2 LoRA Alpha 缩放因子

LoRA 的有效缩放为 $\alpha / r$。经验上 $\alpha = 2r$ 是一个常见选择（即缩放因子为 2）。增大 $\alpha$ 相当于增大 LoRA 更新的"学习率"。

### 8.3 target_modules 的选择

- 最小配置：`["q_proj", "v_proj"]`（仅注意力层）
- 推荐配置：`["q_proj", "k_proj", "v_proj", "o_proj"]`（全部注意力投影）
- 最大配置：加上 `["gate_proj", "up_proj", "down_proj"]`（包含 MLP 层）

直觉：覆盖更多模块通常带来更好的效果，但会增加可训练参数量。

### 8.4 学习率与批大小

QLoRA 通常使用较大的学习率（$1\text{e-}4$ 到 $3\text{e-}4$），因为 LoRA 参数较少且初始化为零。批大小受限于显存，通常配合梯度累积（gradient accumulation）使用。

## 9. 常见误区与陷阱

### 9.1 误区：QLoRA 精度一定不如全参数微调

实际上，在许多任务上 QLoRA 的精度与全参数微调**统计上无显著差异**。NF4 的设计使得量化误差非常小，而 LoRA 的低秩约束反而起到了正则化作用。

### 9.2 误区：4-bit 量化是损失性的，所以推理也变慢

4-bit 量化确实有精度损失，但推理时的瓶颈通常是**显存带宽**而非计算量。4-bit 权重占用的带宽更少，在内存受限场景下推理反而可能更快。

### 9.3 陷阱：量化与反量化的 dtype 不匹配

如果基模型以 NF4 存储，但计算时用 FP16，而 LoRA 参数用 BF16，可能导致 dtype 不匹配错误。务必统一 `compute_dtype`。

### 9.4 陷阱：LoRA 合并后失去量化优势

训练完成后，可以将 LoRA 权重合并回基模型（$W_{new} = W + BA$）。但合并后的权重是 16-bit，失去了 4-bit 的显存优势。实际部署时通常保持 LoRA 分离，推理时动态叠加。

### 9.5 陷阱：分页优化器在非 Linux 系统上的兼容性

分页优化器依赖 NVIDIA 的统一内存机制，在 Windows 或某些 WSL 环境下可能不工作。遇到 OOM 时可以考虑减小批大小或禁用分页优化器。

## 10. 与其他方法对比

| 方法 | 基模型精度 | 训练参数 | 65B 显存需求 | 精度保持 |
| --- | --- | --- | --- | --- |
| 全参数微调 | FP16 | 100% | ~780GB | 100% |
| LoRA | FP16 | ~0.1% | ~130GB | ~99% |
| QLoRA | NF4 | ~0.02% | ~33GB | ~99% |
| GPTQ + LoRA | INT4 (GPTQ) | ~0.02% | ~33GB | ~98% |
| Adapter | FP16 | ~3% | ~140GB | ~99% |

### QLoRA vs GPTQ

- **GPTQ** 是一种后训练量化（PTQ）方法，基于二阶信息（Hessian）进行量化误差补偿，量化精度高但需要校准数据。
- **NF4** 是一种仅前向量化格式，不需要校准数据，直接基于权重的统计分布。
- QLoRA 使用 NF4 是因为它与 LoRA 训练流程的兼容性更好（不需要校准步骤）。

### QLoRA vs Adapter

- Adapter 在每一层插入额外的 MLP 模块，增加了推理延迟。
- LoRA/QLoRA 是旁路结构，推理时可以合并回基模型，不增加延迟。

## 11. 扩展阅读

- **原始论文**：Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs", NeurIPS 2023
- **LoRA 原始论文**：Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", ICLR 2022
- **bitsandbytes 库**：https://github.com/bitsandbytes-foundation/bitsandbytes
- **PEFT 库**：https://github.com/huggingface/peft
- **GPTQ 论文**：Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", ICLR 2023
- **AWG 论文**：Lin et al., "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration", MLSys 2024
- **后续工作**：QA-LoRA（将 LoRA 适配器也量化）、QLoRA+（双 LoRA 旁路）等进一步优化
