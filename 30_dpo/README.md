# 30 DPO

## 1. 这个模块在做什么

DPO（Direct Preference Optimization，直接偏好优化）是 2023 年由斯坦福大学提出的一种**革命性的大模型对齐方法**。它彻底改变了 RLHF（Reinforcement Learning from Human Feedback）的范式。

### 1.1 背景与动机

在 DPO 之前，让大模型"对齐人类偏好"的标准流程是 RLHF，包含三个阶段：

1. **SFT（监督微调）**：用指令数据微调基座模型。
2. **训练奖励模型（RM）**：用人类偏好数据（chosen vs rejected）训练一个独立的奖励模型。
3. **PPO 强化学习**：用奖励模型的分数作为奖励信号，通过 PPO 算法微调策略模型，同时用 KL 散度约束策略不偏离参考模型太远。

这个流程的问题：
- **工程复杂**：需要训练和维护奖励模型，需要实现 PPO 算法。
- **显存巨大**：训练时需要同时加载策略模型、参考模型、奖励模型、价值模型（Critic），4 个模型同时驻留显存。
- **训练不稳定**：PPO 是在线强化学习算法，对超参数敏感，容易发散。

DPO 的核心洞察是：**通过数学变换，可以直接从偏好数据推导出最优策略，无需显式训练奖励模型，也无需 PPO 强化学习。** DPO 将偏好对齐简化为一个简单的分类损失函数，用标准的监督学习训练即可。

### 1.2 核心思想

DPO 的数学推导链：

1. 从 RLHF 的目标函数出发（最大化奖励，同时 KL 约束不偏离参考模型）。
2. 证明该目标有**闭式解**：最优策略 $\pi^*$ 可以用奖励函数 $r$ 和参考策略 $\pi_{ref}$ 显式表示。
3. 反过来，从闭式解中解出奖励函数 $r$ 关于策略 $\pi$ 的表达式——这就是"隐式奖励"。
4. 将隐式奖励代入偏好模型（Bradley-Terry 模型），得到一个**只涉及策略模型和参考模型**的损失函数。
5. 这个损失函数就是 DPO 损失，直接用梯度下降优化即可。

### 1.3 在 Transformer 发展史中的位置

- 2023 年 5 月，Rafailov 等人发表《Direct Preference Optimization: Your Language Model is Secretly a Reward Model》。
- DPO 迅速成为最流行的对齐方法之一，被 Llama-2/3、Mistral 等主流模型采用。
- DPO 的思想催生了一系列变体：IPO、KTO、ORPO、SimPO 等，形成了"偏好优化"研究分支。

## 2. 所需数学知识

| 数学知识 | 用途 |
| --- | --- |
| KL 散度约束 | RLHF 目标中的正则项，约束策略不偏离参考模型 |
| Bradley-Terry 模型 | 将人类偏好建模为 chosen 击败 rejected 的概率 |
| 闭式解 (Closed-form Solution) | 证明 KL 约束下的最优策略有解析解 |
| 隐式奖励重构 | 从最优策略的闭式解反解出奖励函数 |
| Sigmoid / Logsigmoid | 偏好损失中的激活函数 |
| 最大似然估计 | DPO 损失本质是偏好数据的负对数似然 |
| 梯度下降 | DPO 用标准梯度下降优化，无需强化学习 |

### 2.1 Bradley-Terry 模型详解

Bradley-Terry 模型是偏好建模的经典方法：给定两个选项 $y_w$（chosen）和 $y_l$（rejected），人类偏好 $y_w \succ y_l$ 的概率为：

$$P(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))$$

其中 $r(x, y)$ 是奖励函数，$\sigma$ 是 sigmoid。直觉：chosen 的奖励比 rejected 高得越多，人类偏好 chosen 的概率越大。

### 2.2 KL 约束下的最优策略

RLHF 的核心目标是：

$$\max_\pi \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi(\cdot \mid x)}[r(x, y)] - \beta D_{KL}(\pi(\cdot \mid x) \parallel \pi_{ref}(\cdot \mid x))$$

这个目标有闭式解（通过变分法推导）：

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{ref}(y \mid x) \exp\left(\frac{r(x, y)}{\beta}\right)$$

其中 $Z(x) = \sum_y \pi_{ref}(y \mid x) \exp(r(x,y)/\beta)$ 是归一化常数。

## 3. 核心公式

### 3.1 RLHF 原始目标

$$\max_{\pi_\theta} \mathbb{E}_{x, y \sim \pi_\theta}[r(x, y)] - \beta D_{KL}(\pi_\theta \parallel \pi_{ref})$$

### 3.2 闭式解

通过变分法求解上述目标，最优策略为：

$$\pi^*(y \mid x) = \frac{\pi_{ref}(y \mid x) \exp\left(\frac{r(x, y)}{\beta}\right)}{Z(x)}$$

### 3.3 隐式奖励（关键推导）

从闭式解中反解奖励函数 $r(x, y)$：

$$\frac{\pi^*(y \mid x)}{\pi_{ref}(y \mid x)} = \frac{\exp(r(x, y)/\beta)}{Z(x)}$$

取对数：

$$\log \frac{\pi^*(y \mid x)}{\pi_{ref}(y \mid x)} = \frac{r(x, y)}{\beta} - \log Z(x)$$

解出 $r(x, y)$：

$$\boxed{r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{ref}(y \mid x)} + \beta \log Z(x)}$$

这就是**隐式奖励**——奖励函数可以用策略模型和参考模型的对数概率比来表达。

### 3.4 代入 Bradley-Terry 模型

将隐式奖励代入偏好概率 $P(y_w \succ y_l) = \sigma(r(x, y_w) - r(x, y_l))$：

$$r(x, y_w) - r(x, y_l) = \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{ref}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{ref}(y_l \mid x)}$$

注意 $\beta \log Z(x)$ 项在差值中**消去**了！这是 DPO 的关键简化。

### 3.5 DPO 损失函数

将 $\pi^*$ 替换为可训练的 $\pi_\theta$，偏好数据的负对数似然即为 DPO 损失：

$$\boxed{\mathcal{L}_{DPO}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{ref}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{ref}(y_l \mid x)} \right) \right]}$$

其中：
- $y_w$：chosen（被偏好的）答案。
- $y_l$：rejected（被拒绝的）答案。
- $\pi_\theta$：可训练的策略模型。
- $\pi_{ref}$：冻结的参考模型（通常是 SFT 后的模型）。
- $\sigma$：Sigmoid 函数。
- $\beta$：控制 KL 约束强度的超参数（通常 0.1~0.5）。

### 3.6 DPO 的梯度

DPO 损失对 $\pi_\theta$ 的梯度为：

$$\nabla_\theta \mathcal{L}_{DPO} = -\beta \mathbb{E}\left[ \sigma(\hat{r}_l - \hat{r}_w) \left[ \nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x) \right] \right]$$

其中 $\hat{r} = \beta \log \frac{\pi_\theta}{\pi_{ref}}$ 是隐式奖励。直觉：
- $\sigma(\hat{r}_l - \hat{r}_w)$：当模型已经正确偏好 chosen 时，此项接近 0，梯度变小（不再需要学习）。
- 当模型错误偏好 rejected 时，此项接近 1，梯度增大（加大纠正力度）。
- 梯度方向：增加 $\log \pi_\theta(y_w)$，减少 $\log \pi_\theta(y_l)$。

## 4. 小例子

### 4.1 数值计算

假设一个问题 $x$，chosen 答案 $y_w$ 和 rejected 答案 $y_l$。

**初始状态**（SFT 后，$\pi_\theta = \pi_{ref}$）：

| 量 | 值 |
| --- | --- |
| $\log \pi_\theta(y_w \mid x)$ | -2.0 |
| $\log \pi_\theta(y_l \mid x)$ | -3.0 |
| $\log \pi_{ref}(y_w \mid x)$ | -2.0 |
| $\log \pi_{ref}(y_l \mid x)$ | -3.0 |

计算隐式奖励差：

$$\Delta = \beta\left[\log \frac{\pi_\theta(y_w)}{\pi_{ref}(y_w)} - \log \frac{\pi_\theta(y_l)}{\pi_{ref}(y_l)}\right]$$

初始时 $\pi_\theta = \pi_{ref}$，所以对数比值为 0：

$$\Delta = 0.1 \times [0 - 0] = 0$$

DPO 损失：

$$\mathcal{L} = -\log \sigma(0) = -\log(0.5) = 0.693$$

**训练一步后**（模型增加了 $y_w$ 的概率，降低了 $y_l$ 的概率）：

| 量 | 值 |
| --- | --- |
| $\log \pi_\theta(y_w \mid x)$ | -1.5（增加了） |
| $\log \pi_\theta(y_l \mid x)$ | -3.5（降低了） |

$$\Delta = 0.1 \times [(-1.5 - (-2.0)) - (-3.5 - (-3.0))] = 0.1 \times [0.5 - (-0.5)] = 0.1 \times 1.0 = 0.1$$

DPO 损失：

$$\mathcal{L} = -\log \sigma(0.1) = -\log(0.525) = 0.644$$

损失从 0.693 降到 0.644，模型正在学习偏好 chosen。

**训练多步后**（$\Delta$ 进一步增大到 2.0）：

$$\mathcal{L} = -\log \sigma(2.0) = -\log(0.881) = 0.127$$

损失趋近于 0，模型已学会强烈偏好 chosen。

### 4.2 $\beta$ 的影响

| $\beta$ | $\Delta=1.0$ 时的损失 | 效果 |
| --- | --- | --- |
| 0.01 | $-\log\sigma(0.01) = 0.692$ | 约束极强，学习极慢 |
| 0.1 | $-\log\sigma(0.1) = 0.644$ | 适中 |
| 0.5 | $-\log\sigma(0.5) = 0.474$ | 约束较弱，学习较快 |
| 1.0 | $-\log\sigma(1.0) = 0.313$ | 约束弱，可能偏离参考模型太远 |

## 5. PyTorch 实现要点

```python
import torch
import torch.nn.functional as F

def get_sequence_logps(model, input_ids, attention_mask, labels):
    """
    计算序列的对数概率 log P(y | x)。
    input_ids: [batch, seq_len] 包含 prompt + response
    labels: [batch, seq_len] response 部分标记为 token id，prompt 部分为 -100
    """
    outputs = model(input_ids, attention_mask=attention_mask)
    logits = outputs.logits  # [batch, seq_len, vocab_size]
    
    # 移位：预测第 t+1 个 token 用第 t 个位置的 logits
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    
    # 计算每个 token 的 log P
    log_probs = F.log_softmax(shift_logits, dim=-1)  # [batch, seq_len-1, vocab]
    
    # 提取 response token 的 log P（prompt 部分为 -100 被忽略）
    mask = (shift_labels != -100)  # [batch, seq_len-1]
    token_logps = torch.gather(
        log_probs, 2, shift_labels.clamp(min=0).unsqueeze(-1)
    ).squeeze(-1)  # [batch, seq_len-1]
    
    # 对 response 的所有 token log P 求和 = 序列 log P
    sequence_logps = (token_logps * mask).sum(dim=-1)  # [batch]
    return sequence_logps

def dpo_loss(policy_chosen_logps,    # [batch] 策略模型对 chosen 的 log P
             policy_rejected_logps,  # [batch] 策略模型对 rejected 的 log P
             ref_chosen_logps,       # [batch] 参考模型对 chosen 的 log P
             ref_rejected_logps,     # [batch] 参考模型对 rejected 的 log P
             beta=0.1):
    """
    DPO 损失函数。
    """
    # 隐式奖励差值
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    
    # 核心 DPO 公式：beta * (隐式奖励_chosen - 隐式奖励_rejected)
    logits = beta * (pi_logratios - ref_logratios)
    
    # 负对数似然 = -log sigmoid(logits)
    loss = -F.logsigmoid(logits).mean()
    
    # 可选：计算监控指标
    with torch.no_grad():
        chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
        rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
        reward_accuracy = (chosen_rewards > rejected_rewards).float().mean()
    
    return loss, chosen_rewards, rejected_rewards, reward_accuracy

# 完整训练步骤示例
def train_dpo_step(policy_model, ref_model, batch, beta=0.1, optimizer=None):
    """
    一个 DPO 训练步骤。
    batch 包含: chosen_ids, chosen_mask, chosen_labels,
                rejected_ids, rejected_mask, rejected_labels
    """
    # 1. 策略模型前向（需要梯度）
    policy_chosen_logps = get_sequence_logps(
        policy_model, batch['chosen_ids'], batch['chosen_mask'], batch['chosen_labels']
    )
    policy_rejected_logps = get_sequence_logps(
        policy_model, batch['rejected_ids'], batch['rejected_mask'], batch['rejected_labels']
    )
    
    # 2. 参考模型前向（不需要梯度，模型冻结）
    with torch.no_grad():
        ref_chosen_logps = get_sequence_logps(
            ref_model, batch['chosen_ids'], batch['chosen_mask'], batch['chosen_labels']
        )
        ref_rejected_logps = get_sequence_logps(
            ref_model, batch['rejected_ids'], batch['rejected_mask'], batch['rejected_labels']
        )
    
    # 3. 计算 DPO 损失
    loss, chosen_rewards, rejected_rewards, accuracy = dpo_loss(
        policy_chosen_logps, policy_rejected_logps,
        ref_chosen_logps, ref_rejected_logps,
        beta=beta
    )
    
    # 4. 反向传播
    if optimizer is not None:
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    
    return {
        'loss': loss.item(),
        'chosen_reward': chosen_rewards.mean().item(),
        'rejected_reward': rejected_rewards.mean().item(),
        'accuracy': accuracy.item()
    }
```

### 5.1 代码逐行解释

1. `get_sequence_logps`：计算序列的对数概率 $\log P(y \mid x)$。关键步骤：
   - `shift_logits` 和 `shift_labels`：语言模型预测第 $t+1$ 个 token 用第 $t$ 个位置的 logits，需要移位对齐。
   - `F.log_softmax`：将 logits 转为 log 概率。
   - `torch.gather`：提取目标 token 的 log 概率。
   - `mask`：只对 response 部分的 token 求和，prompt 部分标记为 -100 被忽略。
2. `dpo_loss`：核心 DPO 公式。`pi_logratios - ref_logratios` 就是隐式奖励差，乘以 $\beta$ 后过 sigmoid 取负对数。
3. `train_dpo_step`：完整训练步骤。策略模型需要梯度，参考模型用 `torch.no_grad()` 冻结。

## 6. 看代码时重点关注什么

- **参考模型必须冻结**：$\pi_{ref}$ 的参数不更新，用 `torch.no_grad()` 包裹。实践中通常用 `ref_model.eval()` 确保不触发 dropout/batchnorm。
- **显存管理**：需要同时加载策略模型和参考模型。可用 `ref_model` 的量化版本（如 8-bit）节省显存，或用 LoRA 时参考模型即基座模型本身。
- **log P 的计算精度**：序列 log P 是多个 token log P 的求和，长序列容易数值下溢。确保用 `log_softmax` 而非 `softmax` 后取 log。
- **prompt token 的处理**：计算 $\log P(y \mid x)$ 时只对 response token 求和，prompt token 必须用 -100 mask 掉。
- **$\beta$ 的选择**：$\beta$ 越大，约束越弱，模型偏离参考模型越远（可能过拟合偏好数据）；$\beta$ 越小，约束越强，模型变化越小。常用范围 0.1~0.5。
- **reward accuracy 监控**：跟踪 `chosen_rewards > rejected_rewards` 的比例，如果不上升说明训练有问题。

## 7. 论文背景与动机

### 7.1 论文信息

- **标题**：*Direct Preference Optimization: Your Language Model is Secretly a Reward Model*
- **作者**：Rafailov, Sharma, Mitchell, Manning, Ermon, Finn（Stanford）
- **时间**：2023 年 5 月（NeurIPS 2023）

### 7.2 时代背景

2022 年 ChatGPT 的成功让 RLHF 成为对齐的标准方法，但 RLHF 的工程复杂度极高——需要训练奖励模型、实现 PPO、管理 4 个模型。许多团队难以复现。DPO 的出现如同一声惊雷：**"你的语言模型本身就是一个奖励模型"**——通过数学变换，奖励模型被"吸收"进策略模型，整个流程简化为标准监督学习。

### 7.3 核心贡献

- 证明了 RLHF 目标有闭式解，可以反解出隐式奖励。
- 将偏好对齐简化为二元分类损失，无需奖励模型和 PPO。
- 实验证明 DPO 在多个基准上达到或超过 PPO，且训练更稳定、更高效。

## 8. 工程实践与调参直觉

### 8.1 $\beta$ 的选择

| $\beta$ | 效果 | 适用场景 |
| --- | --- | --- |
| 0.05~0.1 | 强约束，模型变化温和 | 高质量 SFT 模型，微调对齐 |
| 0.1~0.3 | 适中，常用默认值 | 通用场景 |
| 0.3~0.5 | 弱约束，模型变化大 | 需要大幅调整风格 |

### 8.2 数据质量要求

- DPO 对偏好数据质量敏感。chosen 和 rejected 的质量差异需要清晰。
- 避免噪声数据（标注者不一致的偏好对）。
- chosen 和 rejected 最好长度相近，否则模型可能只学到"长就是好"的捷径。

### 8.3 训练策略

- **先 SFT 再 DPO**：DPO 通常在 SFT 之后进行。DPO 的参考模型就是 SFT 后的模型。
- **学习率**：DPO 的学习率通常比 SFT 低一个数量级（如 5e-7 vs 2e-5）。
- **训练轮数**：DPO 通常只需 1-3 个 epoch，过多会导致过拟合。

## 9. 常见误区与陷阱

### 9.1 "DPO 不需要参考模型"

**错误**。DPO 不需要**训练**奖励模型，但仍然需要**参考模型** $\pi_{ref}$ 来计算对数概率比。参考模型是冻结的 SFT 模型。

### 9.2 "DPO 总是比 PPO 好"

**不一定**。DPO 是离线方法（使用固定数据集），PPO 是在线方法（实时采样）。在线方法可以利用模型当前状态生成新的训练数据，在某些场景下更灵活。DPO 在数据分布外的泛化上可能弱于 PPO。

### 9.3 "DPO 不会过拟合"

**错误**。DPO 也会过拟合，尤其当 $\beta$ 较大或训练轮数过多时。模型可能学会只增加 chosen 的概率而不真正理解偏好。

### 9.4 忽略长度偏差

如果 chosen 系统性地比 rejected 长，DPO 可能退化为"鼓励长回答"。需要确保数据中长度分布均衡，或加入长度惩罚。

## 10. 与其他方法对比

| 方法 | 需要奖励模型 | 需要 PPO | 需要参考模型 | 训练稳定性 | 显存 |
| --- | --- | --- | --- | --- | --- |
| RLHF (PPO) | 是 | 是 | 是 | 低 | 4个模型 |
| DPO | 否 | 否 | 是 | 高 | 2个模型 |
| IPO | 否 | 否 | 是 | 高 | 2个模型 |
| KTO | 否 | 否 | 是 | 高 | 2个模型 |
| ORPO | 否 | 否 | 否 | 高 | 1个模型 |
| SimPO | 否 | 否 | 否 | 高 | 1个模型 |

### 10.1 DPO vs PPO

DPO 简单稳定但离线；PPO 复杂不稳定但在线，能探索更多策略空间。实践中 DPO 因易用性成为首选，PPO 在需要在线探索的场景仍有价值。

### 10.2 DPO vs ORPO

ORPO 进一步去掉了参考模型，将 SFT 和偏好对齐合并为一步，显存更省但理论优雅性略逊。

### 10.3 DPO vs IPO

IPO（Identity Preference Optimization）将 DPO 的 sigmoid 损失替换为平方损失，解决 DPO 在数据噪声下的过拟合问题。

## 11. 扩展阅读

- **原始论文**：Rafailov et al., "Direct Preference Optimization", NeurIPS 2023
- **IPO**：Azar et al., "A General Theoretical Paradigm to Understand Learning from Human Preferences", 2023
- **KTO**：Ethayarajh et al., "KTO: Model Alignment as Prospect Theoretic Optimization", ICML 2024
- **ORPO**：Hong et al., "ORPO: Monolithic Preference Optimization without Reference Model", 2024
- **SimPO**：Meng et al., "SimPO: Simple Preference Optimization with a Reference-Free Reward", 2024
- **DPO 代码**：https://github.com/eric-mitchell/direct-preference-optimization
- **TRL 库**：HuggingFace TRL 提供了 DPO 的完整实现
