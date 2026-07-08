# 32 GRPO (Group Relative Policy Optimization)

## 1. 这个模块在做什么

GRPO（Group Relative Policy Optimization）是 DeepSeek 团队在其大模型（DeepSeek-V3、DeepSeek-R1）对齐训练中使用的强化学习算法。它的核心创新是：**通过组内相对归一化来估计优势函数（Advantage），完全省去了传统 PPO 中极其耗费显存的批评者模型（Critic Model / Value Network）**。

### 1.1 要解决的核心问题

传统 PPO 的显存开销：

| 组件 | 作用 | 显存（7B 模型） |
| --- | --- | --- |
| Policy Model | 生成回答 | 14GB |
| Reference Model | KL 约束 | 14GB |
| Reward Model | 打分 | 14GB |
| Critic Model | 估计价值函数 | 14GB |
| **总计** | | **~56GB** |

GRPO 的洞察：**不需要 Critic 模型来估计价值函数 $V(s)$。取而代之，对同一个问题生成一组 $G$ 个回答，用组内奖励分数的均值和标准差来归一化，直接得到相对优势**。

| 组件 | PPO | GRPO |
| --- | --- | --- |
| Policy Model | ✅ | ✅ |
| Reference Model | ✅ | ✅ |
| Reward Model | ✅ | ✅ |
| Critic Model | ✅ | ❌（省去！） |
| **总显存** | ~56GB | ~42GB（省 25%） |

### 1.2 核心思想：群相对优势

对于问题 $q$，模型采样生成 $G$ 个候选回答 $\{o_1, \dots, o_G\}$。用奖励模型给每个回答打分 $\{r_1, \dots, r_G\}$。然后：

$$A_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G) + \epsilon}$$

这就是**组内 Z-score 归一化**。它的物理含义是：在一个组内，高于平均水平的回答获得正优势（被强化），低于平均的获得负优势（被削弱）。

### 1.3 在 RL 算法发展中的位置

- **2017**：PPO — 经典 RL 算法，需要 Critic 模型
- **2022**：InstructGPT (RLHF) — 将 PPO 应用于 LLM 对齐
- **2024**：GRPO — 去掉 Critic，用群相对优势替代
- **2024+**：DeepSeek-R1 使用 GRPO 实现推理能力的大幅提升

## 2. 所需数学知识

| 数学知识 | 在本文中的作用 |
| --- | --- |
| Z-score 标准化 | 对一组奖励分数去均值除标准差，实现相对评分 |
| 优势函数 (Advantage) | 衡量某个动作比平均水平好多少，是策略梯度的核心 |
| PPO 裁剪目标 | 限制策略更新幅度，防止训练不稳定 |
| KL 散度约束 | 防止策略模型偏离参考模型过远 |
| 采样与估计 | 用一组采样的奖励来估计期望优势 |

### 2.1 优势函数的意义

在 RL 中，优势函数 $A(s, a) = Q(s, a) - V(s)$ 衡量动作 $a$ 相对于平均水平的优劣。传统 PPO 用 Critic 模型来估计 $V(s)$，然后计算 $A$。

GRPO 的替代方案：**不估计 $V(s)$，而是用同一状态下多个动作的奖励来直接计算相对优势**。这要求对每个问题生成多个回答（增加推理成本），但省去了 Critic 模型的训练和存储。

### 2.2 Z-score 归一化的性质

$$A_i = \frac{r_i - \mu}{\sigma + \epsilon}$$

其中 $\mu = \frac{1}{G}\sum_i r_i$, $\sigma = \sqrt{\frac{1}{G}\sum_i (r_i - \mu)^2}$。

关键性质：
- $\sum_i A_i = 0$（优势之和为零，正负平衡）
- $\text{mean}(A_i) = 0$（优势均值为零）
- $\text{std}(A_i) = 1$（优势标准差为 1）

这保证了训练信号是"零和"的：强化好的回答必然以削弱差的回答为代价。

## 3. 核心公式

### 3.1 群相对优势

对问题 $q$ 采样生成一组 $G$ 个输出 $\{o_1, \dots, o_G\}$，奖励分数 $\{r_1, \dots, r_G\}$：

$$A_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G) + \epsilon}$$

### 3.2 GRPO 策略梯度目标

$$\mathcal{L}_{\text{GRPO}}(\theta) = \frac{1}{G} \sum_{i=1}^G \left[ \min\left( r_t(\theta) A_i, \, \text{clip}\left( r_t(\theta), 1-\epsilon, 1+\epsilon \right) A_i \right) - \beta D_{KL}\left( \pi_\theta \parallel \pi_{\text{ref}} \right) \right]$$

其中比率 $r_t(\theta) = \frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{\text{old}}}(o_i \mid q)}$。

### 3.3 与 PPO 的对比

PPO 的优势函数需要 Critic：

$$A_{\text{PPO}} = r + \gamma V(s_{t+1}) - V(s_t)$$

GRPO 的优势函数不需要 Critic：

$$A_{\text{GRPO}} = \frac{r_i - \mu_{\text{group}}}{\sigma_{\text{group}} + \epsilon}$$

关键区别：
- PPO 用时间差分（TD）估计优势，需要 $V(s)$
- GRPO 用组内统计量估计优势，不需要 $V(s)$
- PPO 对每个回答只采样一次，GRPO 对每个问题采样 $G$ 次

### 3.4 KL 散度约束

$$D_{KL}\left( \pi_\theta \parallel \pi_{\text{ref}} \right) = \sum_a \pi_\theta(a \mid s) \log \frac{\pi_\theta(a \mid s)}{\pi_{\text{ref}}(a \mid s)}$$

KL 约束防止策略模型在 RL 训练中偏离参考模型过远，避免"奖励黑客"（Reward Hacking）问题。

## 4. 小例子

### 4.1 优势计算手算

对于一道数学题，模型生成 4 个回答：

| 回答 | 内容 | 奖励 $r_i$ |
| --- | --- | --- |
| $o_1$ | 正确且步骤清晰 | 1.0 |
| $o_2$ | 正确但步骤混乱 | 0.5 |
| $o_3$ | 错误答案 | -0.5 |
| $o_4$ | 完全错误 | -1.0 |

计算：
1. 均值 $\mu = (1.0 + 0.5 - 0.5 - 1.0) / 4 = 0.0$
2. 方差 $\sigma^2 = (1.0 + 0.25 + 0.25 + 1.0) / 4 = 0.625$
3. 标准差 $\sigma = \sqrt{0.625} \approx 0.79$
4. 优势 $A = [1.0/0.79, 0.5/0.79, -0.5/0.79, -1.0/0.79] \approx [1.27, 0.63, -0.63, -1.27]$

回答 1 获得最大正优势（被强化），回答 4 获得最大负优势（被削弱）。

### 4.2 与 PPO 的对比

| 特性 | PPO | GRPO |
| --- | --- | --- |
| 每问采样次数 | 1 | $G$（通常 4-16） |
| 需要 Critic | 是 | 否 |
| 显存（7B） | ~56GB | ~42GB |
| 优势估计 | TD 误差 | 组内 Z-score |
| 训练稳定性 | 较好（有 Critic 降低方差） | 依赖 $G$ 的大小（$G$ 越大方差越小） |

### 4.3 采样数 $G$ 的影响

| $G$ | 优势估计方差 | 训练稳定性 | 推理开销 |
| --- | --- | --- | --- |
| 2 | 高（只有 2 个样本） | 差 | 低 |
| 4 | 中等 | 可接受 | 4x |
| 8 | 低 | 好 | 8x |
| 16 | 很低 | 很好 | 16x |

DeepSeek 实践中通常使用 $G = 4 \sim 8$。

## 5. PyTorch 实现要点

```python
import torch

def grpo_advantage(rewards):
    """计算 GRPO 群相对优势
    rewards: [batch_size, group_size]
    """
    mean = rewards.mean(dim=-1, keepdim=True)  # [batch, 1]
    std = rewards.std(dim=-1, keepdim=True)    # [batch, 1]
    advantages = (rewards - mean) / (std + 1e-8)
    return advantages

def grpo_loss(
    old_log_probs,  # [batch, G] 旧策略的 log 概率
    new_log_probs,  # [batch, G] 新策略的 log 概率
    advantages,     # [batch, G] 群相对优势
    ref_log_probs,  # [batch, G] 参考模型的 log 概率
    beta=0.04,      # KL 惩罚系数
    clip_eps=0.2    # PPO 裁剪范围
):
    """GRPO 损失函数"""
    # 1. 策略比率
    ratio = torch.exp(new_log_probs - old_log_probs)  # [batch, G]
    
    # 2. PPO 裁剪目标
    surrogate1 = ratio * advantages
    surrogate2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
    policy_loss = -torch.min(surrogate1, surrogate2).mean()
    
    # 3. KL 散度（用近似: log(pi/pi_ref) = new_logp - ref_logp）
    kl_div = (new_log_probs - ref_log_probs).mean()
    
    # 4. 总损失
    total_loss = policy_loss + beta * kl_div
    return total_loss, policy_loss.item(), kl_div.item()

# 完整训练步骤示例
def grpo_training_step(model, ref_model, reward_model, tokenizer, prompts, G=4):
    """一次 GRPO 训练步骤"""
    batch_size = len(prompts)
    
    # 1. 对每个 prompt 采样 G 个回答
    all_responses = []
    for prompt in prompts:
        responses = model.generate(
            tokenizer(prompt, return_tensors="pt"),
            num_return_sequences=G,
            do_sample=True,
            temperature=0.7
        )
        all_responses.append(responses)
    
    # 2. 计算奖励
    rewards = reward_model.score(prompts, all_responses)  # [batch, G]
    
    # 3. 计算群相对优势
    advantages = grpo_advantage(rewards)
    
    # 4. 计算新旧策略和参考模型的 log 概率
    old_log_probs = compute_log_probs(model, all_responses)
    new_log_probs = compute_log_probs(model, all_responses)  # 更新后的
    ref_log_probs = compute_log_probs(ref_model, all_responses)
    
    # 5. 计算损失并更新
    loss = grpo_loss(old_log_probs, new_log_probs, advantages, ref_log_probs)
    loss.backward()
    optimizer.step()
```

## 6. 看代码时重点关注什么

- **优势均值为零**：GRPO 中优势值的平均数是 0。这意味着在一组生成的候选答案中，必定有惩罚（$A_i < 0$）和有奖励（$A_i > 0$），迫使模型进行对比式自我进化。
- **$G$ 的选择**：$G$ 太小（如 2）会导致优势估计方差很大，训练不稳定；$G$ 太大（如 32）会显著增加推理开销。实践中 $G = 4 \sim 8$ 是较好的折中。
- **不需要 Critic**：这是 GRPO 相比 PPO 最大的工程优势。Critic 模型不仅占显存，还需要单独训练且容易不稳定。去掉 Critic 简化了整个训练流程。
- **KL 约束仍然需要**：虽然去掉了 Critic，但 GRPO 仍然保留参考模型 $\pi_{\text{ref}}$ 做 KL 约束，防止策略过度偏移。
- **与 R1 的关系**：DeepSeek-R1 使用 GRPO 在可验证奖励（数学题正确性、代码运行结果）上进行 RL 训练，无需训练 Reward Model，进一步简化了流程。
- **规则奖励 vs 模型奖励**：对于数学/代码任务，奖励可以直接来自规则验证（答案对不对、代码能不能跑），不需要 Reward Model。这使得 GRPO 的显存进一步降低到仅需 Policy + Reference。
