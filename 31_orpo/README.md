# 31 ORPO (Odds Ratio Preference Optimization)

## 1. 这个模块在做什么

ORPO（Odds Ratio Preference Optimization）是 Hong 等人在 2024 年提出的对齐方法。它将**监督微调（SFT）和偏好对齐（Alignment）融合为一步训练**，完全不需要参考模型（Reference Model），极大降低了训练显存和工程复杂度。

### 1.1 要解决的核心问题

传统偏好对齐方法的显存开销：

| 方法 | 需要的模型 | 显存（7B 模型） |
| --- | --- | --- |
| RLHF (PPO) | Policy + Reference + Reward + Critic | ~4x 模型大小 |
| DPO | Policy + Reference | ~2x 模型大小 |
| ORPO | 仅 Policy | ~1x 模型大小 |

DPO 虽然比 PPO 简单很多，但仍需要一个冻结的参考模型 $\pi_{\text{ref}}$ 来计算 KL 约束。ORPO 的洞察是：**通过在 SFT 损失中直接嵌入"几率比"惩罚，可以在不需要参考模型的情况下实现偏好对齐**。

### 1.2 核心思想：几率比

ORPO 的理论基础来自统计学中的**几率（Odds）**和**几率比（Odds Ratio）**：

- **几率**：事件发生概率与不发生概率的比值 $\text{odds} = \frac{p}{1-p}$
- **几率比**：两个事件几率的比值 $\text{OR} = \frac{\text{odds}_1}{\text{odds}_2}$

ORPO 用几率比来衡量模型对 Chosen 答案的偏好程度相对于 Rejected 答案的偏好程度，并将这个比值作为惩罚项加入 SFT 损失。

### 1.3 在对齐方法发展中的位置

- **2022**：InstructGPT (RLHF) — 需要 4 个模型，工程复杂
- **2023**：DPO — 需要 2 个模型，简化但仍有参考模型开销
- **2024**：ORPO — 只需 1 个模型，SFT + 对齐一步完成
- **2024**：SimPO — 进一步简化，连几率都不需要，直接用 log概率差

## 2. 所需数学知识

| 数学知识 | 在本文中的作用 |
| --- | --- |
| 几率 (Odds) | 将概率 $p$ 映射到 $[0, \infty)$ 的尺度，放大极端值的差异 |
| 几率比 (Odds Ratio) | 衡量两个事件几率的相对大小，是 ORPO 的核心度量 |
| Sigmoid 函数 | 将几率比的对数映射回 $[0, 1]$ 概率空间 |
| 交叉熵损失 (SFT Loss) | 对 Chosen 答案的标准语言模型训练目标 |
| 对数几率 (Log-Odds) | 几率比取对数后具有可加性，便于梯度优化 |

### 2.1 几率的直觉

概率 $p$ 和几率 $\text{odds} = p/(1-p)$ 的关系：

| 概率 $p$ | 几率 $\text{odds}$ | 含义 |
| --- | --- | --- |
| 0.01 | 0.01 | 极不可能 |
| 0.1 | 0.11 | 不太可能 |
| 0.5 | 1.0 | 五五开 |
| 0.9 | 9.0 | 很可能 |
| 0.99 | 99.0 | 几乎确定 |

几率将概率从 $[0,1]$ 映射到 $[0, \infty)$，在极端值附近有更大的"分辨率"：从 $p=0.9$ 到 $p=0.99$，概率只增加了 0.09，但几率增加了 90。

### 2.2 几率比的对数性质

$$\log \text{OR} = \log \text{odds}(y_w) - \log \text{odds}(y_l)$$

对数几率比具有可加性，且 $\log \text{OR} > 0$ 表示偏好 $y_w$，$\log \text{OR} < 0$ 表示偏好 $y_l$。Sigmoid 后：

$$\sigma(\log \text{OR}) = \frac{1}{1 + e^{-\log \text{OR}}}$$

当 $\log \text{OR} \to \infty$ 时 $\sigma \to 1$（强烈偏好 Chosen），当 $\log \text{OR} \to -\infty$ 时 $\sigma \to 0$（强烈偏好 Rejected）。

## 3. 核心公式

### 3.1 几率定义

$$\text{odds}(y \mid x) = \frac{P_\theta(y \mid x)}{1 - P_\theta(y \mid x)}$$

其中 $P_\theta(y \mid x) = \prod_{t=1}^{T} P_\theta(y_t \mid x, y_{<t})$ 是模型对整个回答序列的生成概率。

### 3.2 几率比

$$\text{OR}_\theta(y_w, y_l \mid x) = \frac{\text{odds}(y_w \mid x)}{\text{odds}(y_l \mid x)} = \frac{P_\theta(y_w \mid x) / (1 - P_\theta(y_w \mid x))}{P_\theta(y_l \mid x) / (1 - P_\theta(y_l \mid x))}$$

### 3.3 ORPO 损失函数

$$\mathcal{L}_{\text{ORPO}}(\theta) = \mathcal{L}_{\text{SFT}}(\theta) - \alpha \cdot \log \sigma \left( \log \text{OR}_\theta(y_w, y_l \mid x) \right)$$

其中：
- $\mathcal{L}_{\text{SFT}} = -\log P_\theta(y_w \mid x)$：对 Chosen 答案的标准自回归交叉熵损失
- $\alpha$：控制偏好惩罚强度的超参数（通常 $\alpha = 0.1 \sim 1.0$）
- $\sigma$：Sigmoid 函数

### 3.4 与 DPO 的对比

DPO 损失：

$$\mathcal{L}_{\text{DPO}} = -\log \sigma\left(\beta \log \frac{\pi_\theta(y_w)}{\pi_{\text{ref}}(y_w)} - \beta \log \frac{\pi_\theta(y_l)}{\pi_{\text{ref}}(y_l)}\right)$$

关键区别：
- DPO 需要 $\pi_{\text{ref}}$ 计算 KL 约束，ORPO 不需要
- DPO 没有 SFT 项（需要先 SFT 再 DPO），ORPO 将 SFT 和对齐合为一步
- DPO 用对数概率差，ORPO 用对数几率比

## 4. 小例子

### 4.1 几率比手算

设模型对 Chosen 答案的平均概率 $P(y_w) = 0.8$，对 Rejected 答案 $P(y_l) = 0.2$：

1. Chosen 几率：$\text{odds}(y_w) = 0.8 / (1 - 0.8) = 0.8 / 0.2 = 4.0$
2. Rejected 几率：$\text{odds}(y_l) = 0.2 / (1 - 0.2) = 0.2 / 0.8 = 0.25$
3. 几率比：$\text{OR} = 4.0 / 0.25 = 16.0$
4. 对数几率比：$\log(16.0) \approx 2.77$
5. Sigmoid：$\sigma(2.77) \approx 0.941$
6. 惩罚项：$-\log(0.941) \approx 0.061$（很小，模型已经偏好正确答案）

### 4.2 训练动态

| 训练阶段 | $P(y_w)$ | $P(y_l)$ | $\log \text{OR}$ | $\sigma(\log \text{OR})$ | 惩罚 |
| --- | --- | --- | --- | --- | --- |
| 初始 | 0.5 | 0.5 | 0 | 0.5 | 0.693 |
| 中期 | 0.7 | 0.3 | 1.07 | 0.74 | 0.30 |
| 后期 | 0.9 | 0.1 | 4.39 | 0.99 | 0.01 |

随着训练进行，模型越来越偏好 Chosen，惩罚项趋近于 0。

### 4.3 与 DPO 的显存对比

以 7B 模型为例（FP16，每个模型 14GB）：

| 方法 | 模型数量 | 训练显存 | 额外推理开销 |
| --- | --- | --- | --- |
| PPO | 4 (Policy + Ref + RM + Critic) | ~56GB+ | 有（RM 推理） |
| DPO | 2 (Policy + Ref) | ~28GB | 无 |
| ORPO | 1 (Policy) | ~14GB | 无 |

## 5. PyTorch 实现要点

```python
import torch
import torch.nn.functional as F

def orpo_loss(model, chosen_ids, chosen_mask, rejected_ids, rejected_mask, alpha=0.1):
    """ORPO 损失函数
    model: 语言模型
    chosen_ids/rejected_ids: [batch, seq_len] token ids
    chosen_mask/rejected_mask: [batch, seq_len] attention mask
    """
    # 1. 计算 Chosen 的 log 概率（SFT loss）
    chosen_logits = model(chosen_ids, attention_mask=chosen_mask).logits
    chosen_logps = compute_logps(chosen_logits, chosen_ids, chosen_mask)
    sft_loss = -chosen_logps.mean()  # 标准 SFT 交叉熵
    
    # 2. 计算 Rejected 的 log 概率
    rejected_logits = model(rejected_ids, attention_mask=rejected_mask).logits
    rejected_logps = compute_logps(rejected_logits, rejected_ids, rejected_mask)
    
    # 3. 转换为概率
    chosen_probs = torch.exp(chosen_logps)
    rejected_probs = torch.exp(rejected_logps)
    
    # 4. 计算几率 (Odds = p / (1 - p))
    odds_chosen = chosen_probs / (1.0 - chosen_probs + 1e-8)
    odds_rejected = rejected_probs / (1.0 - rejected_probs + 1e-8)
    
    # 5. 几率比
    odds_ratio = odds_chosen / (odds_rejected + 1e-8)
    
    # 6. 偏好惩罚项: -log(sigmoid(log(OR)))
    or_penalty = -F.logsigmoid(torch.log(odds_ratio + 1e-8))
    
    # 7. 总损失 = SFT + alpha * 偏好惩罚
    total_loss = sft_loss + alpha * or_penalty.mean()
    return total_loss, sft_loss.item(), or_penalty.mean().item()

def compute_logps(logits, labels, mask):
    """计算序列的对数概率（忽略 padding）"""
    # Shift for next-token prediction
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    shift_mask = mask[..., 1:].contiguous()
    
    # 计算每个 token 的 log 概率
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_logps = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
    
    # 只对非 padding 位置求和
    token_logps = token_logps * shift_mask
    return token_logps.sum(dim=-1)  # [batch]
```

## 6. 看代码时重点关注什么

- **无参考模型**：ORPO 只需要在当前 Policy 模型上跑一次前向传播算出 $y_w$ 和 $y_l$ 的概率即可，不需要运行任何 $\pi_{\text{ref}}$ 模型，显存优化显著。
- **SFT + 对齐一步完成**：ORPO 不需要先做 SFT 再做对齐（DPO 的标准流程），一步训练即可。这简化了训练 pipeline。
- **$\alpha$ 的选择**：$\alpha$ 控制偏好惩罚的强度。$\alpha$ 太大可能过度抑制模型生成能力，太小则对齐效果不足。通常 $\alpha \in [0.1, 1.0]$。
- **几率的数值稳定性**：当 $P(y)$ 接近 0 或 1 时，$\text{odds} = P/(1-P)$ 可能数值不稳定。实际实现中需要加 $\epsilon$ 防止除零。
- **与 SimPO 的关系**：SimPO 进一步简化了 ORPO，直接用 $\log P(y_w) - \log P(y_l)$（不需要几率变换），并用一个固定缩放因子替代 $\alpha$，更加简洁高效。
