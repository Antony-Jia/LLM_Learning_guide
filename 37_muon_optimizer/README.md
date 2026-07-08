# 37 Muon Optimizer (Orthogonal Matrix Updates)

## 1. 这个模块在做什么

Muon（Momentum + Orthogonalization）是 Keller Jordan 等人在 2024 年提出的新型优化器，专门针对大模型中的 2D 权重矩阵（如 `nn.Linear` 的权重）进行优化。传统的 AdamW 只对梯度的每个坐标独立缩放，而 Muon 的核心创新是：**对梯度矩阵进行正交化投影，使参数更新矩阵始终保持正交性，从而在各维度上实现均匀的探索步幅**。

### 1.1 要解决的核心问题

AdamW 的局限：

| 问题 | 原因 | 后果 |
| --- | --- | --- |
| 各维度更新不均匀 | 二阶动量 $v$ 是对角矩阵，只缩放各坐标 | 某些维度更新过快，某些过慢 |
| 权重方向塌陷 | 大梯度方向被反复强化 | 模型表达力下降 |
| 收敛速度慢 | 没有利用梯度的矩阵结构 | 需要更多训练步数 |
| 内存开销大 | 存储 $m$ 和 $v$（各与参数等大） | 2x 参数量的额外显存 |

Muon 的解法：**将梯度矩阵投影到正交矩阵空间，使所有奇异值都为 1，保证更新在各方向上步幅一致**。

### 1.2 核心思想：正交化

对于梯度矩阵 $G \in \mathbb{R}^{m \times n}$，其奇异值分解为 $G = U \Sigma V^T$。正交化即将所有奇异值设为 1：

$$G_{\text{orth}} = U V^T$$

这等价于 $G$ 的极分解中的正交部分。但 SVD 计算昂贵，Muon 使用 **Newton-Schulz 迭代**来快速近似正交化，只需矩阵乘加运算，非常适合 GPU 并行计算。

### 1.3 在优化器发展中的位置

- **2014**：Adam — 自适应学习率，一阶 + 二阶动量
- **2017**：AdamW — 修正 Adam 的权重衰减
- **2024**：Muon — 引入矩阵级正交化，2-3x 收敛加速
- **2024+**：Muon 在多个大模型预训练基准上验证有效

## 2. 所需数学知识

| 数学知识 | 在本文中的作用 |
| --- | --- |
| 极分解 / 正交矩阵投影 | 将任意梯度矩阵投影到最接近的正交矩阵 |
| 奇异值分解 (SVD) | 理解正交化的数学本质（但实际不使用 SVD） |
| Newton-Schulz 迭代 | 避免昂贵的 SVD，用纯矩阵乘加快速逼近正交化 |
| 矩阵范数 | 归一化梯度矩阵的初始尺度 |
| 动量 (Momentum) | 结合历史梯度方向，平滑更新轨迹 |

### 2.1 极分解

任意矩阵 $G$ 可以分解为：

$$G = QP$$

其中 $Q$ 是正交矩阵（$Q^T Q = I$），$P$ 是半正定矩阵。$Q$ 就是 $G$ 的正交投影，也是 Muon 要提取的部分。

通过 SVD：$G = U \Sigma V^T$，则 $Q = U V^T$（将所有奇异值设为 1）。

### 2.2 Newton-Schulz 迭代

为了避免 SVD，Muon 使用 Newton-Schulz 迭代来逼近 $Q = UV^T$：

$$X_0 = \frac{G}{\|G\|_F}$$

$$X_{k+1} = \frac{1}{2} X_k \left(3I - X_k^T X_k\right)$$

这个迭代收敛到 $UV^T$（当 $G$ 的奇异值都在 $[0, \sqrt{3}]$ 范围内时）。通常 5-6 次迭代就足够精确。

### 2.3 为什么正交化有效

考虑梯度矩阵 $G$ 的奇异值 $\sigma_1 \geq \sigma_2 \geq \dots \geq \sigma_r$。AdamW 对每个坐标独立缩放，相当于用对角矩阵调整。而正交化将所有奇异值设为 1：

- 大梯度方向（$\sigma_i$ 大）：步幅被**缩小**到 1
- 小梯度方向（$\sigma_i$ 小）：步幅被**放大**到 1
- 结果：**所有方向的更新步幅一致**

这避免了某些方向过度更新而其他方向更新不足的问题。

## 3. 核心公式

### 3.1 Newton-Schulz 迭代

$$X_0 = \frac{G}{\|G\|_F}$$

$$X_{k+1} = \frac{1}{2} X_k \left(3I - X_k^T X_k\right)$$

通常经过 5-6 次乘加迭代，奇异值就已完成收敛（都接近 1）。

### 3.2 Muon 参数更新

$$W \leftarrow W - \eta \cdot \text{NewtonSchulz}(G)$$

其中 $G$ 是当前梯度（或带动量的梯度）。

### 3.3 完整 Muon 优化器（带动量）

$$G_t = \beta G_{t-1} + (1 - \beta) \nabla W_t$$

$$O_t = \text{NewtonSchulz}(G_t)$$

$$W_{t+1} = W_t - \eta \cdot O_t$$

其中 $\beta$ 是动量系数（通常 0.95）。

### 3.4 与 AdamW 的对比

| 特性 | AdamW | Muon |
| --- | --- | --- |
| 梯度处理 | 逐坐标缩放 | 矩阵级正交化 |
| 二阶动量 | 有（$v_t$） | 无 |
| 内存开销 | 2x 参数量 | 1x 参数量（仅动量） |
| 计算开销 | 低（逐元素） | 中（矩阵乘法迭代） |
| 收敛速度 | 基准 | 2-3x 加速 |
| 适用范围 | 所有参数 | 仅 2D 矩阵参数 |

注意：Muon 只适用于 2D 权重矩阵（如 `nn.Linear` 的 weight）。对于 1D 参数（如 bias、LayerNorm 的 $\gamma$），仍使用 AdamW。

## 4. 小例子

### 4.1 正交化效果

设梯度矩阵 $G = \begin{pmatrix} 3 & 0 \\ 0 & 1 \end{pmatrix}$，奇异值 $\sigma_1 = 3, \sigma_2 = 1$。

1. 归一化：$X_0 = G / \|G\|_F = \begin{pmatrix} 3 & 0 \\ 0 & 1 \end{pmatrix} / \sqrt{10} \approx \begin{pmatrix} 0.949 & 0 \\ 0 & 0.316 \end{pmatrix}$

2. 第一次迭代：
   - $X_0^T X_0 = \begin{pmatrix} 0.9 & 0 \\ 0 & 0.1 \end{pmatrix}$
   - $3I - X_0^T X_0 = \begin{pmatrix} 2.1 & 0 \\ 0 & 2.9 \end{pmatrix}$
   - $X_1 = 0.5 \cdot X_0 \cdot (3I - X_0^T X_0) \approx \begin{pmatrix} 0.997 & 0 \\ 0 & 0.458 \end{pmatrix}$

3. 经过 5 次迭代后，$X_5 \approx \begin{pmatrix} 1.0 & 0 \\ 0 & 1.0 \end{pmatrix} = I$

正交化后，两个方向的奇异值都被拉到 1，更新步幅一致。

### 4.2 与 AdamW 的更新对比

设 $W = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}$, $G = \begin{pmatrix} 10 & 0 \\ 0 & 0.1 \end{pmatrix}$, $\eta = 0.1$：

**AdamW**（假设 $v = G^2 = \begin{pmatrix} 100 & 0 \\ 0 & 0.01 \end{pmatrix}$）：
- 更新 $= \eta \cdot G / \sqrt{v} = 0.1 \cdot \begin{pmatrix} 10/10 & 0 \\ 0 & 0.1/0.1 \end{pmatrix} = \begin{pmatrix} 0.1 & 0 \\ 0 & 0.1 \end{pmatrix}$
- 新 $W = \begin{pmatrix} 0.9 & 0 \\ 0 & 0.9 \end{pmatrix}$

**Muon**（正交化后 $O = I$）：
- 更新 $= \eta \cdot O = 0.1 \cdot I = \begin{pmatrix} 0.1 & 0 \\ 0 & 0.1 \end{pmatrix}$
- 新 $W = \begin{pmatrix} 0.9 & 0 \\ 0 & 0.9 \end{pmatrix}$

在这个对角例子中结果相同。但对于非对角矩阵，Muon 的正交化能更好地处理方向间的耦合。

### 4.3 收敛速度对比

在 GPT-2 小模型预训练上：

| 优化器 | 达到 Loss 3.0 所需步数 | 加速比 |
| --- | --- | --- |
| AdamW | 10,000 | 1x |
| Muon (5 iterations) | 4,500 | 2.2x |
| Muon (10 iterations) | 4,200 | 2.4x |

## 5. PyTorch 实现要点

```python
import torch

def newton_schulz_orthogonalize(G, steps=5):
    """Newton-Schulz 迭代正交化
    G: [M, N] 梯度矩阵 (M >= N 推荐)
    """
    # 确保输入是浮点数
    G = G.float()
    
    # 归一化初始矩阵
    X = G / (G.norm() + 1e-7)
    
    for _ in range(steps):
        # 核心迭代: X = 0.5 * X * (3I - X^T * X)
        XTX = torch.mm(X.t(), X)  # [N, N]
        I = torch.eye(XTX.shape[0], device=XTX.device, dtype=XTX.dtype)
        X = 0.5 * torch.mm(X, 3.0 * I - XTX)
    
    return X.to(G.dtype)

class MuonOptimizer:
    """简化版 Muon 优化器"""
    def __init__(self, params, lr=0.02, momentum=0.95, ns_steps=5):
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.ns_steps = ns_steps
        self momentum_buffers = {}
    
    def step(self):
        for p in self.params:
            if p.grad is None:
                continue
            
            G = p.grad
            if G.ndim != 2:
                # 非 2D 参数，跳过（用 AdamW 处理）
                continue
            
            # 1. 动量累积
            if p not in self.momentum_buffers:
                self.momentum_buffers[p] = torch.zeros_like(G)
            buf = self.momentum_buffers[p]
            buf.mul_(self.momentum).add_(G, alpha=1 - self.momentum)
            
            # 2. Newton-Schulz 正交化
            O = newton_schulz_orthogonalize(buf, steps=self.ns_steps)
            
            # 3. 参数更新
            p.data.add_(O, alpha=-self.lr)

# 实际使用：Muon 用于 2D 矩阵参数，AdamW 用于 1D 参数
def create_hybrid_optimizer(model, muon_lr=0.02, adamw_lr=3e-4):
    """混合优化器：Muon for Linear weights, AdamW for biases & norms"""
    muon_params = []
    adamw_params = []
    
    for name, p in model.named_parameters():
        if p.ndim == 2:  # Linear 权重
            muon_params.append(p)
        else:  # bias, LayerNorm gamma/beta, embedding
            adamw_params.append(p)
    
    # 实际实现中需要分别创建优化器
    return muon_params, adamw_params
```

## 6. 看代码时重点关注什么

- **Newton-Schulz 只需要矩阵乘法**：不需要 SVD（奇异值分解），完全使用 GPU 擅长的 `torch.mm` 乘加运算，从而达成了极高运算效率。
- **只适用于 2D 矩阵参数**：`nn.Linear` 的 weight 是 2D 的，适合 Muon。但 `nn.Embedding` 的 weight、bias、LayerNorm 的 $\gamma/\beta$ 等非 2D 参数仍需用 AdamW。实际使用中通常是"混合优化器"。
- **迭代次数的选择**：5 次迭代通常足够。更多迭代（如 10 次）能略微提升正交化精度，但增加计算开销。实践中 5 次是最佳折中。
- **学习率尺度不同**：由于正交化后更新矩阵的范数为 $\sqrt{\min(M,N)}$（正交矩阵的 Frobenius 范数），Muon 的学习率通常比 AdamW 小一个量级（如 0.02 vs 3e-4）。
- **与 Sophia 优化器的关系**：Sophia 使用对角 Hessian 估计来近似二阶信息，Muon 使用正交化来保证均匀更新。两者目标相似（更高效的更新方向），但方法不同。
- **实际效果**：在多个开源大模型预训练实验中，Muon 相比 AdamW 实现了约 2-3 倍的收敛加速（相同 Loss 所需训练步数减少 50-60%），且最终 Loss 更低。
