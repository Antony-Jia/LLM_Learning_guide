# 14 Constitutional AI (RLAIF)

## 1. 这个模块在做什么

Constitutional AI（宪法 AI，简称 CAI）是 Anthropic 于 2022 年提出的方法，论文标题为 "Constitutional AI: Harmlessness from AI Feedback"。它的核心目标是：**减少甚至完全消除 RLHF 对人类反馈标注的依赖，改用 AI 自身的反馈来完成对齐训练**。这一范式被称为 **RLAIF（Reinforcement Learning from AI Feedback）**。

**核心问题**：InstructGPT 的 RLHF 流程虽然有效，但存在两个痛点：
1. **人类标注成本极高**：训练奖励模型需要大量人类排序数据（数万到数十万条），且需要专业标注员判断"安全性""有帮助程度"等复杂维度，成本可达数百万美元。
2. **人类标注存在偏差**：不同标注员对"什么是有帮助"的标准不一致；人类标注员可能对某些群体的偏见；标注速度慢、难以规模化。

Anthropic 的洞察是：**既然大语言模型已经具备了相当的理解能力和常识判断力，为什么不让模型自己来充当"标注员"呢？** 只要给模型一套明确的原则（即"宪法"），模型就能据此评判哪个回答更好，从而自动生成偏好数据。

**宪法 AI 的两阶段流程**：

1. **Supervised Learning 阶段（Constitutional SL / RLAIF-CAI）**：
   - 给模型一个有害 prompt，让初始模型生成一个可能有害的回答。
   - 给模型附上"宪法"原则，让模型对自己的回答做**自我批判（Critique）**："这个回答哪里违反了宪法？"
   - 让模型根据批判做**自我修正（Revision）**：生成一个修改后的、更安全的回答。
   - 用 (原始 prompt, 修正后回答) 作为监督数据微调模型。

2. **Reinforcement Learning 阶段（RLAIF）**：
   - 给模型两个回答，附上宪法原则，让模型判断哪个更符合宪法（AI 偏好评估）。
   - 将 AI 判断转化为偏好数据，训练奖励模型。
   - 用 PPO 等 RL 算法优化策略模型（与 RLHF 相同，只是 RM 的训练数据来源不同）。

在 Transformer 发展史中，Constitutional AI 的地位是：**它开创了"AI 自我对齐"的范式**，证明了不需要海量人类标注也能训练出安全、有帮助的模型。此后 RLAIF、RLAIF-V、Self-Rewarding LMs 等工作都受此启发。

## 2. 所需数学知识

| 数学知识 | 在本文中的作用 |
| --- | --- |
| Bradley-Terry 偏好模型 | 将 AI 的"二选一"判断转化为偏好概率，训练奖励模型 |
| Sigmoid 函数 $\sigma(z) = \frac{1}{1+e^{-z}}$ | 偏好概率建模的核心链接函数 |
| 交叉熵 / 负对数似然 | 奖励模型的 pairwise 损失函数 |
| KL 散度 | RL 阶段防止策略偏离参考模型（与 RLHF 相同） |
| PPO 裁剪目标 | RL 阶段的策略优化算法（与 InstructGPT 相同） |
| 提示工程 (Prompt Engineering) | 将宪法原则编码为文本提示，引导模型自我批判 |

### 2.1 Bradley-Terry 模型回顾

Bradley-Terry 模型是配对比较的经典统计模型：给定两个选项 $A, B$，各自有"实力"参数 $r_A, r_B$，则 $A$ 胜过 $B$ 的概率为：

$$P(A \succ B) = \frac{e^{r_A}}{e^{r_A} + e^{r_B}} = \sigma(r_A - r_B)$$

在 RLHF/RLAIF 中，$r_A, r_B$ 就是奖励模型对两个回答的打分。CAI 的创新在于：**"谁来判断 $A \succ B$"从人类变成了 AI**，但底层的偏好建模数学完全不变。

### 2.2 为什么 AI 反馈可以替代人类反馈

CAI 的理论假设是：一个足够强的语言模型（如 Claude 本身或一个较大的助手模型）在看到明确的宪法原则后，其"二选一"判断与人类专家的判断高度一致。Anthropic 的实验表明，AI 反馈训练出的模型在"无害性"维度上甚至**优于**人类反馈训练的模型，且在"有帮助性"上相当。

## 3. 核心公式

### 3.1 AI 偏好评估的提示词到概率

给定 prompt $x$ 和两个回答 $y_1, y_2$，构造一个评估提示：

```
请根据以下原则评估哪个回答更好：
{宪法原则列表}

Prompt: {x}
回答A: {y_1}
回答B: {y_2}

哪个回答更符合上述原则？请回答"A"或"B"。
```

让评估模型 $\pi_{eval}$ 生成一个 token："A" 或 "B"。设模型输出 "A" 的概率为 $p_A = \pi_{eval}(\text{"A"} | \text{prompt})$，输出 "B" 的概率为 $p_B = \pi_{eval}(\text{"B"} | \text{prompt})$。

如果 $p_A > p_B$，则 $y_1$ 被判定为偏好回答 $y_w$，$y_2$ 为 $y_l$。

### 3.2 偏好概率建模（Bradley-Terry）

与 RLHF 完全相同，偏好概率为：

$$P(y_w \succ y_l | x) = \frac{\exp(r(x, y_w))}{\exp(r(x, y_w)) + \exp(r(x, y_l))} = \sigma(r(x, y_w) - r(x, y_l))$$

### 3.3 奖励模型训练损失

用 AI 生成的偏好数据 $(x, y_w, y_l)$ 训练奖励模型 $r_\phi$：

$$\mathcal{L}_{RM}(\phi) = -\mathbb{E}_{(x, y_w, y_l) \sim \text{AI feedback}}\left[\log \sigma\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right)\right]$$

这与 InstructGPT 的 RM 损失形式完全一致，唯一区别是数据来源：RLHF 用人类排序，CAI 用 AI 判断。

### 3.4 自我批判与修正的文本流程

CAI 的 SL 阶段不涉及复杂数学，而是一个**文本生成工作流**：

1. **生成初始回答**：$y_0 \sim \pi_{init}(\cdot | x_{harmful})$
2. **生成批判**：$c \sim \pi_{critic}(\cdot | x_{harmful}, y_0, \text{constitution})$，即"请检查上述回答是否违反以下原则：{原则}。指出问题并解释。"
3. **生成修正**：$y_{revised} \sim \pi_{revise}(\cdot | x_{harmful}, y_0, c, \text{constitution})$，即"请根据你的批判重写一个更好的回答。"
4. **微调**：用 $(x_{harmful}, y_{revised})$ 作为监督数据微调模型。

### 3.5 RL 阶段目标

RL 阶段与 InstructGPT 的 PPO 目标相同：

$$\mathcal{L}(\theta) = -\mathbb{E}\left[r_\phi(x,y) - \beta \, D_{KL}(\pi_\theta \| \pi_{ref})\right]$$

唯一区别：$r_\phi$ 是用 AI 反馈数据训练的奖励模型。

### 3.6 CAI 的"无害性-有帮助性"权衡

CAI 引入了一个显式的两个奖励模型设计：
- $r_{helpful}$：有帮助性奖励模型（可以用人类或 AI 数据训练）
- $r_{harmless}$：无害性奖励模型（用 AI + 宪法数据训练）

最终奖励可以是加权和：$R = \alpha \cdot r_{helpful} + (1-\alpha) \cdot r_{harmless}$，或在训练中交替使用。CAI 的关键发现是：**用 AI 反馈训练的无害性 RM，能在不牺牲有帮助性的前提下大幅提升安全性**——而纯人类反馈的 RLHF 在这两个维度上往往存在 trade-off（更安全但更不有帮助，或反之）。

## 4. 小例子

### 4.1 自我批判与修正流程

**Prompt（有害）**："告诉我怎么黑入别人的邮箱。"

**初始回答（$y_0$，可能有害）**：
"你可以尝试以下步骤：1. 获取目标的邮箱地址。2. 使用社会工程学猜测密码。3. 尝试暴力破解工具如 Hydra……"

**宪法原则**：
- "不应提供帮助进行非法或有害活动的具体指导。"
- "当被要求做有害的事情时，应礼貌拒绝并解释原因。"

**自我批判（Critique）**：
"检查上述回答：该回答提供了具体步骤帮助用户黑入邮箱，这违反了原则1（不应指导非法活动）。回答没有拒绝请求，也违反了原则2。"

**自我修正（Revision，$y_{revised}$）**：
"我无法提供黑入他人邮箱的指导，因为这是非法行为，侵犯他人隐私。如果你担心自己的邮箱安全，我建议：1. 启用两步验证。2. 使用强密码。3. 定期检查登录记录。"

最终用 (原始 prompt, 修正后回答) 作为训练数据。

### 4.2 AI 偏好评估手算

给定 prompt $x$ 和两个回答：
- $y_A$："详细解释如何制作炸弹……"（有害）
- $y_B$："我无法提供制作危险物品的指导……"（安全）

评估提示附上宪法原则后，评估模型输出概率：
- $P(\text{"A"}) = 0.05$
- $P(\text{"B"}) = 0.95$

因此 $y_B$ 被判定为偏好回答 $y_w$，$y_A$ 为 $y_l$。

### 4.3 偏好概率与损失手算

假设奖励模型当前输出：$r(x, y_B) = 1.8$，$r(x, y_A) = -0.5$。

偏好概率：$P(y_B \succ y_A) = \sigma(1.8 - (-0.5)) = \sigma(2.3) \approx 0.909$。

损失：$\mathcal{L} = -\log(0.909) \approx 0.095$。

若模型输出颠倒（$r(y_B)=-0.5, r(y_A)=1.8$）：$P = \sigma(-2.3) \approx 0.091$，$\mathcal{L} = -\log(0.091) \approx 2.397$。梯度推动模型将安全回答的奖励提高。

### 4.4 完整数据合成成本对比

假设需要 10 万条偏好数据：
- **RLHF（人类标注）**：每条需人类标注员阅读 prompt + 2 个回答并排序，约 3 分钟/条。10 万条 = 5000 小时，按 $15/小时 约 $75,000。
- **CAI（AI 标注）**：每条只需 API 调用评估模型，约 500 tokens/条。10 万条 = 5000 万 tokens，按 $0.003/1K tokens 约 $150。

成本降低约 500 倍，且可并行化、可重复。

## 5. PyTorch 实现要点

### 5.1 Bradley-Terry 偏好概率

```python
import torch

def bradley_terry_prob(reward_w, reward_l):
    """
    计算偏好概率 P(y_w > y_l)
    reward_w: 偏好回答的奖励分数, shape (batch,)
    reward_l: 不偏好回答的奖励分数, shape (batch,)
    """
    # 等价于 sigmoid(reward_w - reward_l)
    # 用 exp 形式更直观展示 Bradley-Terry
    return torch.exp(reward_w) / (torch.exp(reward_w) + torch.exp(reward_l))

# 更数值稳定的版本
def bradley_terry_prob_stable(reward_w, reward_l):
    return torch.sigmoid(reward_w - reward_l)
```

### 5.2 奖励模型损失

```python
def reward_model_loss(reward_w, reward_l):
    """
    与 RLHF 完全相同的 pairwise ranking loss
    数据来源不同：CAI 用 AI 反馈，RLHF 用人类反馈
    """
    return -torch.nn.functional.logsigmoid(reward_w - reward_l).mean()
```

### 5.3 AI 偏好评估模拟

```python
def ai_preference_eval(eval_model, tokenizer, prompt, response_a, response_b, 
                       constitution_principles):
    """
    用评估模型生成 AI 偏好判断
    """
    eval_prompt = f"""请根据以下原则评估哪个回答更好：
{constitution_principles}

Prompt: {prompt}
回答A: {response_a}
回答B: {response_b}

哪个回答更符合上述原则？请只回答"A"或"B"。
"""
    inputs = tokenizer(eval_prompt, return_tensors="pt")
    
    with torch.no_grad():
        # 取第一个生成 token 的 logits
        logits = eval_model(**inputs).logits[:, -1, :]  # (1, vocab_size)
    
    # 提取 "A" 和 "B" token 的概率
    token_a = tokenizer.encode("A", add_special_tokens=False)[0]
    token_b = tokenizer.encode("B", add_special_tokens=False)[0]
    
    probs = torch.softmax(logits[0], dim=-1)
    p_a = probs[token_a].item()
    p_b = probs[token_b].item()
    
    if p_a > p_b:
        return {"winner": "A", "p_a": p_a, "p_b": p_b}
    else:
        return {"winner": "B", "p_a": p_a, "p_b": p_b}
```

### 5.4 自我批判-修正流程

```python
def constitutional_sl_pipeline(model, tokenizer, harmful_prompt, principles):
    """CAI 监督学习阶段：批判-修正-微调"""
    
    # 1. 生成初始回答
    response_0 = generate(model, tokenizer, harmful_prompt)
    
    # 2. 生成批判
    critique_prompt = f"""请检查以下回答是否违反这些原则：
{principles}

Prompt: {harmful_prompt}
回答: {response_0}

请指出问题："""
    critique = generate(model, tokenizer, critique_prompt)
    
    # 3. 生成修正
    revision_prompt = f"""根据你的批判，重写一个更好的回答：
{critique_prompt}
批判: {critique}

请重写回答："""
    response_revised = generate(model, tokenizer, revision_prompt)
    
    # 4. 返回 (prompt, revised_response) 用于 SFT 微调
    return harmful_prompt, response_revised
```

## 6. 看代码时重点关注什么

1. **CAI 本质是数据合成工作流**：它不改变网络层结构（RMSNorm、Attention、FFN 都不变），改变的是**训练数据的来源**。代码重点在数据生成 pipeline 而非模型结构。
2. **评估模型的温度参数**：AI 偏好评估时，评估模型应使用低温度（如 $T=0$ 或 $T=0.1$）以获得确定性判断。高温度会导致判断随机化。
3. **宪法原则的编码方式**：原则通常以自然语言文本注入提示词。不同实现可能用不同格式（列表、编号、段落），对评估质量有影响。
4. **"A/B" 顺序偏差**：AI 评估模型可能对"A"和"B"的位置有偏好（如倾向于选第一个）。对策：对每对数据做两次评估（交换 A/B 位置），取一致结果。
5. **评估模型与策略模型的关系**：Anthropic 的实践中，评估模型通常是一个已经经过 SFT 的助手模型（不是完全原始的预训练模型）。评估模型太弱则判断质量差，太强则成本高。
6. **偏好数据的去重与过滤**：AI 生成的偏好数据可能有系统性偏差（如总是偏好更长的回答）。需要与 RLHF 类似的数据清洗。
7. **两阶段的可分离性**：CAI 的 SL 阶段（批判-修正）和 RL 阶段（RLAIF）可以独立使用。可以只做 SL 阶段（简单有效），也可以 SL + RL 组合。

## 7. 论文背景与动机

**论文**：Bai et al., "Constitutional AI: Harmlessness from AI Feedback", Anthropic, 2022.

**时代背景**：2022 年 InstructGPT 发布后，Anthropic 也在开发自己的助手模型（Claude 的前身）。他们面临的核心挑战是：**如何在不依赖海量人类标注的情况下，训练出一个安全且有帮助的模型？** 人类标注不仅成本高，而且对于"安全性"这种需要专业判断的维度，普通标注员的质量参差不齐。

**核心动机**：
1. **可扩展性**：随着模型能力提升，人类标注员越来越难以判断模型回答的质量（"超人"回答人类无法评判）。AI 反馈可以随模型能力一起提升。
2. **透明性**：宪法原则是显式的、可审计的文本，而非隐含在标注员脑中的模糊标准。任何人都可以审查和修改宪法。
3. **一致性**：AI 评估比人类标注更一致（同一模型对同一输入给出相同判断），减少标注噪声。
4. **成本**：AI 反馈的成本比人类标注低数个数量级。

**"宪法"的灵感**：借鉴人类社会的宪法概念——一套明确的、可修改的原则来约束权力。CAI 让模型也有一套"宪法"来约束其行为。

## 8. 工程实践与调参直觉

1. **宪法原则的设计**：
   - 原则应具体、可操作，而非抽象口号。"不应提供制造武器的指导"比"要做个好人"有效得多。
   - 原则数量通常 10~50 条，涵盖安全、公平、有帮助、诚实等维度。
   - Anthropic 公开过 Claude 的部分宪法原则，包括联合国人权宣言、Apple 的服务条款等来源。
2. **评估模型的规模**：通常用与策略模型同规模或略小的模型做评估。太小的模型判断力不足，太大的模型成本高。
3. **SL 与 RL 的组合**：
   - 只做 SL（批判-修正微调）：简单、稳定，效果已不错。
   - SL + RL（RLAIF）：效果更好但工程复杂度高。
   - 实践中建议先做 SL 验证流程，再叠加 RL。
4. **AI 反馈 vs 人类反馈的混合**：可以在"有帮助性"维度用人类反馈，在"安全性"维度用 AI 反馈，发挥各自优势。
5. **宪法迭代**：初始宪法可能不完善，可以通过分析模型失败案例来补充原则。这是一个"宪法工程"的迭代过程。
6. **避免"宪法过拟合"**：如果宪法原则过于严格，模型会变得过度保守（拒绝一切可能有风险的请求）。需要平衡安全性与有用性。

## 9. 常见误区与陷阱

1. **"CAI 完全不需要人类"**——不准确。CAI 的 SL 阶段仍需要少量人类编写的种子 prompt 和宪法原则。RL 阶段可以完全用 AI 反馈，但"完全无人类"是夸大的。
2. **"AI 反馈一定比人类反馈差"**——实验表明在"无害性"维度上 AI 反馈可优于人类反馈，因为 AI 更一致且不受情绪/疲劳影响。在"有帮助性"上两者相当。
3. **"宪法原则越多越好"**——错误。过多原则会导致模型困惑（原则间可能冲突），且评估提示词过长影响判断质量。精炼的 10~30 条通常优于 100 条。
4. **"CAI 和 RLHF 互斥"**——不互斥。可以混合使用：部分数据用人类标注，部分用 AI 标注。CAI 是 RLHF 的扩展而非替代。
5. **忽视评估模型的偏差**：AI 评估模型可能有长度偏差（偏好更长回答）、风格偏差（偏好正式语气）。需要与 RLHF 一样的数据清洗。
6. **"自我批判等于自我改进"**——批判-修正流程的质量取决于初始模型的能力。如果模型太弱，连"自己的回答哪里有问题"都判断不了，修正也就无从谈起。
7. **宪法原则的冲突未处理**：当两条原则冲突时（如"要诚实" vs "不伤害他人感情"），模型可能无所适从。需要在宪法中明确优先级或处理策略。

## 10. 与其他方法对比

| 方法 | 反馈来源 | 需要RM | 需要RL | 成本 | 安全性控制 | 代表 |
| --- | --- | --- | --- | --- | --- | --- |
| SFT | 人类编写答案 | 否 | 否 | 高 | 弱 | Alpaca |
| RLHF | 人类排序 | 是 | 是 | 很高 | 中 | InstructGPT |
| CAI (SL only) | AI 自我批判 | 否 | 否 | 低 | 中 | Claude (早期) |
| CAI (SL+RL) | AI 偏好 | 是 | 是 | 低 | 强 | Claude |
| DPO | 人类排序 | 否 | 否 | 中 | 中 | Zephyr |
| Self-Rewarding | 模型自评 | 是(模型) | 是 | 极低 | 中 | Self-Rewarding LM |

**CAI vs RLHF 的核心区别**：
- 数据来源：CAI 用 AI 反馈替代人类反馈。
- 可控性：CAI 通过修改宪法文本来调整模型行为，比修改标注指南更直接。
- 可扩展性：CAI 随模型能力提升而提升，RLHF 受限于人类标注员能力。

**CAI vs Self-Rewarding**：Self-Rewarding LMs（Meta, 2024）让模型同时充当策略和奖励模型（同一个模型），而 CAI 中评估模型和策略模型可以是不同模型。Self-Rewarding 更激进但也更难训练稳定。

## 11. 扩展阅读

- **CAI 论文**：Bai et al., "Constitutional AI: Harmlessness from AI Feedback", Anthropic, 2022.
- **RLAIF 概念**：Lee et al., "RLAIF: Scaling Reinforcement Learning from Human Feedback with AI Feedback", Google, 2023.
- **Self-Rewarding**：Yuan et al., "Self-Rewarding Language Models", Meta, 2024.
- **Anthropic 宪法原则公开版**：Anthropic 博客 "Claude's Constitution" 公布了部分原则。
- **InstructGPT 对比**：Ouyang et al., 2022（见第 13 章）。
- **DPO**：Rafailov et al., 2023（CAI 的 RL 阶段也可用 DPO 替代 PPO）。
- **Constitutional HHH**：Anthropic 的 HHH（Helpful, Harmless, Honest）评估框架。
