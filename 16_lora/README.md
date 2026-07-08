# 16 LoRA (Low-Rank Adaptation)

## 1. 这个模块在做什么

LoRA（Low-Rank Adaptation）是微软在 2021 年提出的参数高效微调方法（PEFT）。它的核心思想极其简洁：**预训练大模型的权重在适应下游任务时，其更新量具有极低的"内在秩"（Intrinsic Rank），因此可以用两个低秩矩阵的乘积来近似完整的权重更新**。

### 1.1 要解决的核心问题

全量微调一个 7B 参数的模型需要：
- 存储完整的梯度（7B × 4 bytes = 28GB）
- 存储 Adam 优化器状态（一阶 + 二阶动量，共 56GB）
- 加上模型本身（14GB），总计约 **98GB** 显存

LoRA 将可训练参数减少 99% 以上，使得同样的 7B 模型可以在单张 16GB 消费级显卡上微调。

### 1.2 核心思想：低秩分解

假设原始权重 $W_0 \in \mathbb{R}^{d \times k}$ 是一个 $4096 \times 4096$ 的矩阵。全量微调需要学习一个同样大小的更新 $\Delta W$。LoRA 的洞察是：$\Delta W$ 可以被分解为：

$$\Delta W = B \cdot A$$

其中 $A \in \mathbb{R}^{r \times k}$, $B \in \mathbb{R}^{d \times r}$, $r \ll \min(d, k)$。当 $r = 8$ 时，参数量从 $d \times k = 16{,}777{,}216$ 降到 $r \times (d + k) = 65{,}536$，减少了 **99.6%**。

### 1.3 LoRA 在 PEFT 生态中的位置

| 方法 | 可训练参数 | 额外推理开销 | 效果 |
| --- | --- | --- | --- |
| Full Fine-tuning | 100% | 无 | 最强 |
| LoRA | 0.1-1% | 极小（可合并） | 接近全量 |
| Prefix Tuning | 0.01% | 略增（前缀长度） | 略弱 |
| Adapter | 1-5% | 增（额外层） | 接近全量 |
| BitFit (只调 bias) | 0.01% | 无 | 较弱 |

LoRA 是**性价比最高**的选择：参数极少、效果接近全量微调、推理时可合并回原始权重（零额外开销）。

## 2. 所需数学知识

| 数学知识 | 在本文中的作用 |
| --- | --- |
| 矩阵低秩分解 | 将大矩阵 $d \times k$ 拆分为 $d \times r$ 和 $r \times k$ 的乘积 |
| 矩阵秩与奇异值分解 | 理解为什么"内在秩"低意味着低秩近似可行 |
| 缩放因子 (Scaling) | 控制低秩增量对原始模型的影响强度 |
| 零初始化与训练稳定性 | 理解为什么 $B$ 初始化为零保证训练开始时不破坏原模型 |

### 2.1 低秩近似的数学基础

对于任意矩阵 $W \in \mathbb{R}^{d \times k}$，其奇异值分解为 $W = U \Sigma V^T$。如果前 $r$ 个奇异值包含了大部分能量，则截断 SVD 给出最优秩 $r$ 近似：

$$W_r = U_r \Sigma_r V_r^T$$

LoRA 的假设是：预训练权重已经很好，微调时需要的更新 $\Delta W$ 的"有效秩"很低，即 $\Delta W$ 可以被低秩矩阵很好地近似。

### 2.2 缩放因子的作用

LoRA 的更新公式中有一个缩放因子 $\alpha / r$：

$$h = W_0 x + \frac{\alpha}{r} B A x$$

这个因子的作用是**解耦秩 $r$ 和更新幅度**。当增大 $r$ 时，$BA$ 的参数更多、表达能力更强，但如果不缩放，更新幅度也会变大。通过除以 $r$，保证了不同 $r$ 下的初始更新幅度大致一致。$\alpha$ 通常设为 $r$ 的 2 倍（即 $\alpha / r = 2$）。

### 2.3 零初始化的妙处

$B$ 初始化为零矩阵意味着训练开始时 $\Delta W = BA = 0$，模型输出与原始模型完全一致。这保证了：
- 微调的起点是预训练模型本身，不会因为随机初始化的 $\Delta W$ 破坏已有能力。
- 梯度可以正常回传到 $A$（因为 $A$ 是非零的高斯初始化），训练可以正常启动。

## 3. 核心公式

### 3.1 LoRA 前向传播

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} B A x$$

其中：
- $W_0 \in \mathbb{R}^{d \times k}$：冻结的预训练权重
- $B \in \mathbb{R}^{d \times r}$：可训练，初始化为零
- $A \in \mathbb{R}^{r \times k}$：可训练，高斯初始化
- $\alpha$：缩放超参数
- $r$：秩，通常 $r \in \{4, 8, 16, 32\}$

### 3.2 参数量对比

| 配置 | 原始参数量 | LoRA 参数量 ($r=8$) | 压缩比 |
| --- | --- | --- | --- |
| $4096 \times 4096$ | 16,777,216 | 65,536 | 99.6% |
| $4096 \times 12288$ (FFN) | 50,331,648 | 131,072 | 99.7% |
| 整个 7B 模型 | ~7B | ~18M (r=8, all layers) | 99.7% |

### 3.3 反向传播梯度

对 $A$ 和 $B$ 的梯度：

$$\frac{\partial \mathcal{L}}{\partial A} = \frac{\alpha}{r} B^T \frac{\partial \mathcal{L}}{\partial h} x^T$$

$$\frac{\partial \mathcal{L}}{\partial B} = \frac{\alpha}{r} \frac{\partial \mathcal{L}}{\partial h} (A x)^T$$

注意 $W_0$ 不需要梯度（冻结），所以反向传播的计算量也大幅减少。

### 3.4 推理时的权重合并

训练完成后，可以将 LoRA 权重合并回原始权重：

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$$

合并后推理时与原始模型完全一致，**没有任何额外延迟**。这是 LoRA 相比 Adapter 等方法的重要优势。

## 4. 小例子

### 4.1 参数量计算

以 LLaMA-7B 的注意力投影层为例，$d = 4096$：

| 秩 $r$ | $A$ 参数 | $B$ 参数 | LoRA 总参数 | 压缩比 |
| --- | --- | --- | --- | --- |
| 4 | 16,384 | 16,384 | 32,768 | 99.8% |
| 8 | 32,768 | 32,768 | 65,536 | 99.6% |
| 16 | 65,536 | 65,536 | 131,072 | 99.2% |
| 64 | 262,144 | 262,144 | 524,288 | 96.9% |

### 4.2 前向计算示例

设 $x = [1.0, 2.0]$, $W_0 = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}$, $r=1$, $A = [0.5, -0.3]$, $B = \begin{pmatrix} 0.4 \\ 0.2 \end{pmatrix}$, $\alpha = 2$：

1. 原始输出：$W_0 x = [1.0, 2.0]$
2. LoRA 增量：$\frac{2}{1} \cdot B \cdot (A x) = 2 \cdot \begin{pmatrix} 0.4 \\ 0.2 \end{pmatrix} \cdot (0.5 \times 1.0 + (-0.3) \times 2.0) = 2 \cdot \begin{pmatrix} 0.4 \\ 0.2 \end{pmatrix} \cdot (-0.1) = \begin{pmatrix} -0.08 \\ -0.04 \end{pmatrix}$
3. 最终输出：$[1.0 - 0.08, 2.0 - 0.04] = [0.92, 1.96]$

### 4.3 训练初始状态

训练第 0 步（$B = 0$）：
- $\Delta W = B \cdot A = 0$
- $h = W_0 x + 0 = W_0 x$
- 输出与原始模型完全一致

训练第 1 步后（$B$ 被梯度更新）：
- $\Delta W = B_1 \cdot A$ 不再为零
- 模型开始适应下游任务

## 5. PyTorch 实现要点

```python
import torch
import torch.nn as nn

class LoRALinear(nn.Module):
    """LoRA 包装的 Linear 层"""
    def __init__(self, in_features, out_features, r=8, alpha=16):
        super().__init__()
        self.r = r
        self.scaling = alpha / r
        
        # 冻结的原始权重
        self.pretrained = nn.Linear(in_features, out_features, bias=False)
        self.pretrained.weight.requires_grad = False
        
        # 可训练低秩矩阵
        # A: 高斯初始化, B: 零初始化
        self.lora_A = nn.Parameter(torch.randn(r, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        
    def forward(self, x):
        # 原始输出 + LoRA 低秩更新
        base_out = self.pretrained(x)
        # 利用结合律：先算 x @ A^T (降维到 r)，再算 @ B^T (升维回 d)
        # 这样中间结果只有 r 维，极大节约内存
        lora_out = (x @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return base_out + lora_out
    
    def merge_weights(self):
        """训练后将 LoRA 权重合并回原始权重"""
        self.pretrained.weight.data += self.scaling * (
            self.lora_B @ self.lora_A
        )

# 应用到 Transformer 模型
def apply_lora_to_model(model, r=8, alpha=16, target_modules=None):
    """将模型中的 Linear 层替换为 LoRALinear"""
    if target_modules is None:
        target_modules = ['q_proj', 'k_proj', 'v_proj', 'o_proj']
    
    for name, module in model.named_modules():
        if any(tm in name for tm in target_modules):
            parent, child_name = get_parent_module(model, name)
            original = getattr(parent, child_name)
            lora_layer = LoRALinear(
                original.in_features, original.out_features,
                r=r, alpha=alpha
            )
            lora_layer.pretrained.weight.data = original.weight.data
            setattr(parent, child_name, lora_layer)
```

## 6. 看代码时重点关注什么

- **$B$ 的零初始化**：这是 LoRA 稳定性的关键。如果 $B$ 也随机初始化，训练开始时 $\Delta W \neq 0$，会立即破坏预训练模型的能力。
- **矩阵乘法结合律的利用**：先算 $x A^T$（将维度从 $k$ 降到 $r$），再乘 $B^T$（从 $r$ 升到 $d$）。中间结果只有 $r$ 维，内存开销极小。
- **通常只应用于注意力投影**：实践中，LoRA 一般只加在 $W_Q, W_K, W_V, W_O$ 上，不加在 FFN 层。这是因为注意力投影是任务适配的关键路径。
- **秩 $r$ 的选择**：$r = 8$ 是最常用的默认值。简单任务 $r = 4$ 即可，复杂任务（如代码生成）可能需要 $r = 32$ 或 $64$。
- **推理时合并**：`merge_weights()` 后 LoRA 层等价于普通 Linear 层，无任何额外推理开销。这是 LoRA 相比 Adapter 的核心优势。
- **与 QLoRA 的关系**：QLoRA = 4-bit 量化基模型 + LoRA 微调，进一步降低显存需求，使 65B 模型可在单张 48GB 显卡上微调。
