# 13 InstructGPT (RLHF & PPO Loss)

## 1. 这个模块在做什么

InstructGPT 是 OpenAI 于 2022 年发布的工作（论文 "Training language models to follow instructions with human feedback"），它首次系统性地提出了 **RLHF（Reinforcement Learning from Human Feedback，基于人类反馈的强化学习）** 的三阶段训练流程，并成功应用于 GPT-3 系列模型。这一方法直接催生了后来的 ChatGPT——可以说没有 InstructGPT 的 RLHF 流程，就没有 ChatGPT 的对话能力。

**核心问题**：大语言模型预训练后虽然拥有海量知识，但其优化目标是"预测下一个 token"（即最大化语料似然），这与人真正想要的"遵循指令、有帮助、安全"的目标并不一致。模型会输出流畅但无用、甚至有害的内容。单纯增大模型无法解决这个"对齐（Alignment）"问题。

**InstructGPT 的三阶段解决方案**：

1. **SFT（Supervised Fine-Tuning，监督微调）**：用人类标注员编写的高质量"指令-回答"对微调预训练模型，让模型学会"按指令回答"的基本格式。
2. **RM（Reward Model，奖励模型训练）**：对同一个 prompt，让 SFT 模型生成多个回答，由人类标注员排序。用排序数据训练一个奖励模型，输入 prompt+response，输出一个标量奖励分数 $r(x,y)$，使其排序与人类偏好一致。
3. **RLHF（PPO 强化学习微调）**：以 SFT 模型为初始策略，用奖励模型的分数作为奖励信号，通过 PPO 算法更新策略网络，同时用 KL 散度惩罚防止策略偏离 SFT 模型太远（避免"奖励黑客"和语言能力退化）。

在 Transformer 发展史中，InstructGPT 的地位是：**它把"对齐"从哲学问题变成了工程问题**——用人类偏好数据 + 强化学习，让大模型从"续写机器"变成"对话助手"。此后 Constitutional AI、DPO、RLAIF 等方法都是对这一框架的改进或替代。

## 2. 所需数学知识

| 数学知识 | 在本文中的作用 |
| --- | --- |
| 策略梯度 (Policy Gradient) | RLHF 的理论基础，理解为什么用对数概率的梯度来更新策略 |
| 优势函数 (Advantage Function) | 衡量当前动作相比基准的优劣，是 PPO 裁剪的核心量 |
| 重要性采样 (Importance Sampling) | PPO 用旧策略采集的数据更新新策略，需要用概率比修正 |
| 近端策略优化 (PPO, Proximal Policy Optimization) | 限制策略更新幅度的核心算法，防止训练崩溃 |
| KL 散度 (Kullback-Leibler Divergence) | 约束新策略与 SFT 参考策略的距离，防止遗忘和奖励黑客 |
| Bradley-Terry 模型 | 奖励模型训练的偏好建模基础 |
| 交叉熵损失 | 奖励模型的 pairwise ranking loss |

### 2.1 策略梯度回顾

强化学习中，策略 $\pi_\theta(a|s)$ 是给定状态 $s$ 下选择动作 $a$ 的概率分布。目标是最大化期望回报：

$$J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_t r_t\right]$$

策略梯度定理告诉我们：

$$\nabla_\theta J(\theta) = \mathbb{E}\left[\nabla_\theta \log \pi_\theta(a_t|s_t) \cdot A_t\right]$$

其中 $A_t$ 是优势函数。直觉：如果某动作的优势为正（比平均好），就增大其概率；为负则降低。

### 2.2 重要性采样与 PPO

用旧策略 $\pi_{\theta_{old}}$ 采集的数据来更新新策略 $\pi_\theta$，需要重要性采样修正：

$$\nabla_\theta J = \mathbb{E}\left[\frac{\pi_\theta(a|s)}{\pi_{\theta_{old}}(a|s)} \nabla_\theta \log \pi_\theta(a|s) \cdot A\right] = \mathbb{E}\left[\nabla_\theta r(\theta) \cdot A\right]$$

其中 $r(\theta) = \pi_\theta / \pi_{\theta_{old}}$ 是概率比。如果 $r(\theta)$ 偏离 1 太多，说明新旧策略差异过大，梯度估计方差爆炸。PPO 通过裁剪 $r(\theta)$ 到 $[1-\epsilon, 1+\epsilon]$ 来限制。

### 2.3 KL 散度

$$D_{KL}(\pi_\theta \| \pi_{ref}) = \mathbb{E}_{a \sim \pi_\theta}\left[\log \frac{\pi_\theta(a|s)}{\pi_{ref}(a|s)}\right]$$

它衡量两个分布的差异。在 RLHF 中，$\pi_{ref}$ 是 SFT 模型。KL 惩罚确保新模型不会为了追求高奖励而退化成乱码或"讨好型"输出。

## 3. 核心公式

### 3.1 奖励模型训练（Bradley-Terry）

给定 prompt $x$ 和两个回答 $y_w$（人类偏好的）与 $y_l$（不偏好的），奖励模型 $r_\phi(x,y)$ 的训练损失为：

$$\mathcal{L}_{RM}(\phi) = -\mathbb{E}_{(x,y_w,y_l)}\left[\log \sigma\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right)\right]$$

其中 $\sigma$ 是 sigmoid 函数。直觉：让 $r(x,y_w) > r(x,y_l)$，即偏好回答的奖励分数更高。这等价于 Bradley-Terry 偏好模型：

$$P(y_w \succ y_l | x) = \sigma(r_\phi(x,y_w) - r_\phi(x,y_l)) = \frac{\exp(r(x,y_w))}{\exp(r(x,y_w)) + \exp(r(x,y_l))}$$

### 3.2 RLHF 的 PPO 目标函数

RLHF 的最终优化目标（InstructGPT 论文公式）：

$$\mathcal{L}_{RLHF}(\theta) = \underbrace{-\mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_\theta(\cdot|x)}\left[r_\phi(x,y) - \beta \log\frac{\pi_\theta(y|x)}{\pi_{ref}(y|x)}\right]}_{\text{奖励 - KL 惩罚}} + \underbrace{\gamma \mathbb{E}_{x \sim \mathcal{D}_{pretrain}}\left[\log \pi_\theta(x)\right]}_{\text{预训练混合损失}}$$

展开各部分：

**（1）PPO 裁剪策略损失**：

$$\mathcal{L}_{clip}(\theta) = \hat{\mathbb{E}}_t\left[\min\left(r_t(\theta)\hat{A}_t, \; \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]$$

其中概率比：

$$r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$$

$\hat{A}_t$ 是优势函数估计（通常用 GAE）。$\epsilon$ 是裁剪阈值（通常 0.2）。

**裁剪的直觉**：
- 当 $\hat{A}_t > 0$（好动作）：我们想增大 $r_t$，但裁剪限制 $r_t \le 1+\epsilon$，防止过度利用。
- 当 $\hat{A}_t < 0$（坏动作）：我们想减小 $r_t$，但裁剪限制 $r_t \ge 1-\epsilon$，防止过度惩罚。

**（2）KL 惩罚项**：

有两种实现方式。InstructGPT 论文中采用**将 KL 加入奖励**的方式：

$$R_t = r_\phi(x, y_t) - \beta \log\frac{\pi_\theta(y_t|x)}{\pi_{ref}(y_t|x)}$$

其中 $\beta$ 是 KL 惩罚系数（通常 0.01~0.5）。每生成一个 token，即时 KL 惩罚为 $\beta \log\frac{\pi_\theta(a_t|s_t)}{\pi_{ref}(a_t|s_t)}$。

**（3）预训练混合损失**：

$$\mathcal{L}_{PT} = \mathbb{E}_{x \sim \mathcal{D}_{pretrain}}\left[-\log \pi_\theta(x)\right]$$

以权重 $\gamma$ 混入，防止模型在 RL 阶段遗忘预训练知识（如通用语言能力、事实知识）。InstructGPT 中 $\gamma$ 较小但非零。

### 3.3 优势函数 GAE 估计

广义优势估计（GAE）用奖励和值函数计算：

$$\hat{A}_t = \sum_{l=0}^{T-t} (\gamma\lambda)^l \delta_{t+l}, \quad \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$

其中 $\delta_t$ 是 TD 误差，$\gamma$ 是折扣因子，$\lambda$ 是 GAE 参数。在 RLHF 中，$r_t$ 是（带 KL 惩罚的）即时奖励，$V$ 是值函数（通常用一个额外的 Value Head 估计）。

## 4. 小例子

### 4.1 奖励模型损失手算

假设 prompt $x$ = "解释量子纠缠"，两个回答：
- $y_w$（好回答）：奖励模型输出 $r(x, y_w) = 2.5$
- $y_l$（差回答）：奖励模型输出 $r(x, y_l) = 0.5$

偏好概率：$P(y_w \succ y_l) = \sigma(2.5 - 0.5) = \sigma(2.0) \approx 0.8808$

损失：$\mathcal{L} = -\log(0.8808) \approx 0.127$

若模型输出颠倒（$r(y_w)=0.5, r(y_l)=2.5$）：$P = \sigma(-2.0) \approx 0.119$，$\mathcal{L} = -\log(0.119) \approx 2.127$。损失大幅增加，梯度推动模型纠正排序。

### 4.2 PPO 裁剪手算

设某 token 的优势 $\hat{A} = 1.5$（好动作），$\epsilon = 0.2$：

| 概率比 $r_t$ | $r_t \hat{A}$ | $\text{clip}(r_t)\hat{A}$ | $\min$ | 梯度是否被截断 |
| --- | --- | --- | --- | --- |
| 1.0 | 1.5 | 1.5 | 1.5 | 否 |
| 1.1 | 1.65 | 1.65 | 1.65 | 否 |
| 1.2 | 1.8 | 1.8 | 1.8 | 否（边界） |
| 1.3 | 1.95 | 1.8 | 1.8 | 是（被裁剪） |
| 1.5 | 2.25 | 1.8 | 1.8 | 是 |

当 $r_t > 1.2$ 时，$\min$ 取裁剪值 1.8，梯度不再增大——防止策略过度利用这个好动作。

设 $\hat{A} = -1.0$（坏动作）：

| $r_t$ | $r_t \hat{A}$ | $\text{clip}(r_t)\hat{A}$ | $\min$ | 截断 |
| --- | --- | --- | --- | --- |
| 0.9 | -0.9 | -0.9 | -0.9 | 否 |
| 0.8 | -0.8 | -0.8 | -0.8 | 否（边界） |
| 0.7 | -0.7 | -0.8 | -0.8 | 是 |

当 $r_t < 0.8$ 时，$\min$ 取裁剪值 $-0.8$——防止策略过度惩罚这个坏动作（避免矫枉过正）。

### 4.3 KL 惩罚手算

模型输出回答 $y$，奖励模型打分 $R_{RM} = 2.5$。但由于为讨好人类，模型语气极端，与 SFT 模型偏离导致 KL 散度 $D_{KL} = 4.0$。

若 $\beta = 0.5$，最终受约束奖励：

$$R = 2.5 - 0.5 \times 4.0 = 2.5 - 2.0 = 0.5$$

KL 惩罚大幅降低了有效奖励，迫使模型在"讨好人类"和"保持自然"之间平衡。若 $\beta = 0.01$，$R = 2.5 - 0.04 = 2.46$，惩罚几乎无效，模型可能走向"奖励黑客"。

## 5. PyTorch 实现要点

### 5.1 PPO 裁剪损失

```python
import torch

def ppo_clip_loss(prob_ratio, advantage, eps=0.2):
    """
    prob_ratio: r_t(theta) = pi_new / pi_old, shape (batch,)
    advantage: A_hat, shape (batch,)
    """
    # 未裁剪的目标
    surr1 = prob_ratio * advantage
    # 裁剪后的目标
    surr2 = torch.clamp(prob_ratio, 1 - eps, 1 + eps) * advantage
    # 取最小值（保守更新），取负号因为我们要最大化目标
    loss = -torch.min(surr1, surr2).mean()
    return loss
```

### 5.2 奖励模型训练

```python
def reward_model_loss(reward_w, reward_l):
    """
    reward_w: 偏好回答的奖励分数, shape (batch,)
    reward_l: 不偏好回答的奖励分数, shape (batch,)
    """
    # Bradley-Terry 偏好损失
    return -torch.nn.functional.logsigmoid(reward_w - reward_l).mean()
```

### 5.3 KL 惩罚计算

```python
def kl_penalty(logprob_new, logprob_ref):
    """
    logprob_new: log pi_theta(y|x), shape (batch, seq)
    logprob_ref: log pi_ref(y|x), shape (batch, seq)
    """
    # KL = E[log(pi_new / pi_ref)] = E[logprob_new - logprob_ref]
    kl = (logprob_new - logprob_ref).mean()
    return kl

# 带KL惩罚的奖励
def reward_with_kl(rm_score, logprob_new, logprob_ref, beta=0.05):
    kl = (logprob_new - logprob_ref).sum(-1)  # 每个序列的KL
    return rm_score - beta * kl
```

### 5.4 RLHF 训练循环骨架

```python
def rlhf_step(policy_model, ref_model, reward_model, prompt_dataloader, 
              optimizer, beta=0.05, eps=0.2, gamma_pt=0.1):
    for prompts in prompt_dataloader:
        # 1. 用当前策略生成回答
        responses, logprobs_new = policy_model.generate_and_score(prompts)
        
        # 2. 用参考模型计算 logprob（不更新）
        with torch.no_grad():
            logprobs_ref = ref_model.score(prompts, responses)
        
        # 3. 奖励模型打分
        with torch.no_grad():
            rm_scores = reward_model(prompts, responses)
        
        # 4. 计算带 KL 惩罚的奖励
        kl = (logprobs_new - logprobs_ref).sum(-1)
        rewards = rm_scores - beta * kl
        
        # 5. 用旧策略的 logprob（PPO 需要两步：rollout + update）
        with torch.no_grad():
            logprobs_old = logprobs_new.detach()
        
        # 6. 计算优势（简化版，实际用 GAE + Value model）
        advantages = rewards  # 简化：直接用奖励作为优势
        
        # 7. PPO 多轮更新
        for _ in range(ppo_epochs):
            logprobs_curr = policy_model.score(prompts, responses)
            ratio = torch.exp(logprobs_curr - logprobs_old)
            policy_loss = ppo_clip_loss(ratio, advantages, eps)
            
            # 预训练混合损失（可选）
            pt_loss = -policy_model.logprob_on_pretrain_data()
            
            loss = policy_loss + gamma_pt * pt_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
```

## 6. 看代码时重点关注什么

1. **概率比 $r_t$ 的计算**：必须用 `torch.exp(logprob_new - logprob_old)`，而不是直接除概率。因为概率值很小，直接除会有数值不稳定问题。
2. **`logprob_old` 必须 detach**：PPO 的重要性采样要求旧策略是固定的。`logprobs_old` 必须是 `no_grad` 上下文中计算的，不能参与梯度回传。
3. **KL 惩罚的两种实现**：
   - **InstructGPT 方式**：将 KL 加入奖励 $R = R_{RM} - \beta \cdot KL$，在 PPO 内部处理。
   - **OpenAI 后期 / TRL 方式**：将 KL 作为独立损失项 $\mathcal{L} = \mathcal{L}_{PPO} + \beta \cdot KL$。
   两者数学上可近似等价，但实现细节不同，注意区分。
4. **PPO 的多轮更新（multi-epoch）**：PPO 通常对同一批 rollout 数据做 4~10 轮更新。每轮需要重新计算 `logprobs_curr`，但 `logprobs_old` 保持不变。若更新轮数过多，$r_t$ 会严重偏离 1，裁剪频繁触发，训练效率下降。
5. **Value model 的训练**：优势函数需要值函数 $V(s)$ 的估计。InstructGPT 中值函数通常用一个额外的线性头（接在 policy model 的隐藏状态上），需要单独训练。很多简化实现省略了 value model，直接用奖励作为优势（高方差）。
6. **生成与更新的分离**：rollout（生成回答）和 update（梯度更新）是两个独立阶段。生成时模型在推理模式（`model.eval()` + `no_grad`），更新时切换到训练模式。
7. **`clip` 操作的方向**：`torch.clamp(prob_ratio, 1-eps, 1+eps)` 限制的是概率比，不是梯度。裁剪后梯度仍可通过 `min` 操作回传，只是在裁剪区域梯度为零。
8. **预训练混合损失**：$\gamma$ 通常很小（如 0.1 甚至更低），但它的存在至关重要——没有它，模型在 RL 阶段会迅速遗忘通用语言能力，变成只会"讨好奖励模型"的退化模型。

## 7. 论文背景与动机

**论文**：Ouyang et al., "Training language models to follow instructions with human feedback", OpenAI, 2022 (NeurIPS).

**时代背景**：2020 年 GPT-3 发布后，人们发现大模型虽然能 few-shot 学习，但并不真正"听指令"。你问它"请帮我写一首诗"，它可能续写成"关于春天的诗有很多种……"而非直接写诗。OpenAI 的核心洞察是：**模型的能力（capability）和模型的对齐（alignment）是两件事**。175B 的 GPT-3 能力足够，但对齐不足。与其继续增大模型，不如用人类偏好数据来对齐。

**为什么用 RL 而非纯监督学习**：SFT 需要大量高质量"指令-回答"对，标注成本高且难以覆盖多样性。RLHF 只需要人类做"排序"（比"写标准答案"容易得多），就能训练出奖励模型，再用 RL 自动探索最优回答。RL 还能优化那些难以用交叉熵表达的指标（如安全性、有帮助程度）。

**PPO 的选择**：OpenAI 选择 PPO 而非更简单的 REINFORCE，因为 PPO 的裁剪机制使训练更稳定，适合大模型这种高方差、高成本的训练场景。

## 8. 工程实践与调参直觉

1. **$\beta$（KL 系数）的调节**：
   - $\beta$ 太大：KL 惩罚过强，模型几乎不更新，RLHF 无效。
   - $\beta$ 太小：模型偏离 SFT 太远，出现"奖励黑客"（如重复奖励模型喜欢的短语）。
   - 经验值：0.01~0.5，通常从 0.1 开始调。InstructGPT 论文中报告 $\beta=0$ 时模型输出退化严重。
2. **$\epsilon$（PPO 裁剪阈值）**：通常 0.2。增大到 0.3 允许更大更新但风险更高；减小到 0.1 更保守但收敛慢。
3. **PPO 更新轮数**：4~10 轮。过多会导致 $r_t$ 偏离严重，裁剪频繁触发。可以用 early stopping（当平均裁剪比例超过阈值时停止）。
4. **奖励模型的规模**：通常与 SFT 模型同规模或略小。InstructGPT 中 RM 是 6B，policy 是 175B。RM 太小则无法捕捉复杂偏好，太大则训练和推理成本高。
5. **标注数据量**：SFT 需要约 1~3 万条高质量数据；RM 需要约 3~10 万条排序数据（每条含一个 prompt 和多个回答的排序）。质量比数量更重要。
6. **DPO 作为替代**：DPO（Direct Preference Optimization）跳过 RM 和 PPO，直接用偏好数据训练 policy。更简单稳定，但在某些场景下效果不如 RLHF。

## 9. 常见误区与陷阱

1. **"RLHF 就是 PPO"**——错误。RLHF 是整个三阶段流程（SFT + RM + RL），PPO 只是第三阶段使用的 RL 算法之一。也可以用其他算法（如 DPO、GRPO）。
2. **"KL 惩罚防止灾难性遗忘"**——部分正确。KL 惩罚的主要作用是防止策略偏离 SFT 模型太远（导致输出质量下降或奖励黑客），而非严格意义上的"遗忘"。预训练混合损失才是防遗忘的。
3. **"奖励模型越准越好"**——不完全。RM 过于精确会导致过拟合人类的标注偏差。RM 的泛化能力比绝对精度更重要。
4. **"PPO 的 clip 是在裁剪梯度"**——错误。clip 裁剪的是概率比 $r_t$，进而影响目标函数值。在裁剪区域内梯度为零（因为 `min` 选择了裁剪项），但这不是直接裁剪梯度。
5. **"优势函数就是奖励"**——简化说法。严格来说，优势 $A = Q - V$，即动作价值减去状态价值。直接用奖励作为优势是高方差近似，仅适用于简单场景。
6. **"RLHF 后模型能力一定提升"**——不一定。RLHF 可能导致"对齐税"（Alignment Tax）：模型在某些基准测试上性能下降。这是 KL 惩罚和预训练损失存在的原因之一。
7. **忽视 RM 的过度优化**：RL 训练中 policy 会找到 RM 的弱点（reward hacking），如生成长但无意义的回答（因为 RM 偏好长回答）。KL 惩罚和定期更新 RM 是对策。

## 10. 与其他方法对比

| 方法 | 需要RM | 需要RL | 标注类型 | 稳定性 | 代表模型 |
| --- | --- | --- | --- | --- | --- |
| SFT | 否 | 否 | 指令-回答对 | 高 | 早期 Alpaca |
| RLHF (PPO) | 是 | 是 | 排序数据 | 中 | InstructGPT, ChatGPT |
| RLAIF (Constitutional AI) | 是(AI标注) | 是 | AI偏好数据 | 中 | Claude |
| DPO | 否 | 否 | 排序数据 | 高 | LLaMA-2 Chat, Zephyr |
| GRPO | 否(组内相对) | 是 | 可省RM | 中 | DeepSeek-R1 |

**RLHF vs DPO**：DPO 的核心洞察是 RLHF 的最优解有闭式解 $\pi^*(y|x) \propto \pi_{ref}(y|x) e^{r(x,y)/\beta}$，因此可以跳过 RM 和 PPO，直接用偏好数据优化一个等价损失。DPO 更简单稳定，但 RLHF 在在线探索（模型主动发现新策略）方面有优势。

**RLHF vs RLAIF**：RLAIF 用 AI（而非人类）做偏好标注，降低成本但可能引入 AI 自身偏差。Constitutional AI 是 RLAIF 的代表。

## 11. 扩展阅读

- **InstructGPT 论文**：Ouyang et al., "Training language models to follow instructions with human feedback", NeurIPS 2022.
- **PPO 原论文**：Schulman et al., "Proximal Policy Optimization Algorithms", 2017.
- **GAE**：Schulman et al., "High-Dimensional Continuous Control Using Generalized Estimation", ICLR 2016.
- **DPO**：Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model", NeurIPS 2023.
- **GRPO**：DeepSeek-R1 论文中的 Group Relative Policy Optimization。
- **TRL 库**：HuggingFace 的 `trl` 库实现了 PPOTrainer、DPOTrainer 等，是实践 RLHF 的最佳起点。
- **DeepSpeed-Chat**：微软开源的 RLHF 全流程训练框架。
