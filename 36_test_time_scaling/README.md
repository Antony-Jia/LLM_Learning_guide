# 36 Test-time Scaling

## 1. 这个模块在做什么

### 1.1 背景与动机

大语言模型的性能提升传统上依赖两条路径：**增大模型参数**（Training-time Scaling）和**增加训练数据**。然而，这两条路径正面临瓶颈：

1. **算力成本**：训练万亿参数模型的成本已达数千万美元，继续增大参数的边际收益递减
2. **数据枯竭**：高质量文本数据即将耗尽，数据增长驱动力减弱
3. **推理任务的天花板**：对于复杂数学、编程、逻辑推理任务，单纯增大模型参数并不能突破性能瓶颈——模型"知道"答案但"推理过程"不够深入

2024 年，OpenAI o1 和 DeepSeek-R1 的出现开辟了第三条路径：**推理时扩展（Test-time Scaling）**。核心思想是：**与其盲目扩大训练模型参数，不如在推理（Inference）阶段给模型分配更多的计算预算，让模型"想得更久、想得更深"。**

### 1.2 核心思想：用推理算力换性能

Test-time Scaling 的本质是：**在输出最终答案前，让模型生成大量的"思维链"推理 Token**。这些 Token 是模型的"内部思考过程"，不直接展示给用户，但它们让模型能够：

- **分解问题**：将复杂问题拆解为子问题
- **自我验证**：生成候选解后检查是否正确
- **自我纠错**：发现推理错误后回溯修正
- **多路径探索**：尝试不同解题路径，选择最优

推理计算成本随生成的思维 Token 总数 $N_{\text{infer}}$ 线性增加，而性能与之呈**对数比例**上升——即计算量翻倍，性能提升一个固定增量（收益递减但持续增长）。

### 1.3 在 Transformer 发展史中的位置

| 阶段 | 代表 | 扩展维度 | 核心思想 |
| --- | --- | --- | --- |
| 2020-2023 | GPT-3, Chinchilla, LLaMA | 训练参数 + 数据 | 更大的模型 = 更好的性能 |
| 2022-2023 | Chain-of-Thought, Self-Consistency | 推理策略 | 让模型展示推理过程 |
| 2024 | OpenAI o1, DeepSeek-R1 | 推理时计算量 | 用更多推理算力换更深思考 |
| 2025+ | Test-time Scaling Laws | 推理算力缩放定律 | 推理算力的幂律增长 |

Test-time Scaling 标志着 AI 从"训练驱动"向"训练 + 推理双驱动"的范式转变。

### 1.4 两种 Test-time Scaling 范式

1. **内部扩展（Internal Scaling）**：模型自身学会在输出前生成大量推理 Token（如 o1、R1）。通过 RL 训练让模型"学会思考"。
2. **外部扩展（External Scaling）**：在模型外部增加搜索/验证框架（如 MCTS、Beam Search、多路径采样 + 投票）。模型本身不变，推理框架更复杂。

实际系统通常是两者的结合。

## 2. 所需数学知识

| 数学知识 | 在本文中的作用 |
| --- | --- |
| 对数缩放定律 | 描述推理计算量与性能的幂律关系 |
| 蒙特卡洛采样 | 从模型分布中采样多条推理路径 |
| 蒙特卡洛树搜索（MCTS） | 在推理状态空间中搜索最优思维路径 |
| 价值函数 $Q(s,a)$ | 评估某个思维步骤的价值/期望回报 |
| 多数投票（Majority Voting） | 多路径采样后选择出现频率最高的答案 |
| 自一致性（Self-Consistency） | 多条推理路径一致性的概率度量 |
| 贝叶斯最优选择 | 基于验证器评分选择最优答案的数学框架 |
| 过程奖励模型（PRM） | 对推理过程中间步骤打分，引导搜索 |

### 2.1 对数缩放定律

Test-time Scaling 的经验公式：

$$\text{Performance}(N_{\text{infer}}) = a \cdot \log(N_{\text{infer}}) + b$$

其中 $N_{\text{infer}}$ 是推理时生成的总 Token 数，$a$ 和 $b$ 是任务和模型相关的常数。这意味着推理算力翻倍带来固定的性能增量。

### 2.2 蒙特卡洛树搜索（MCTS）

MCTS 将推理过程建模为树搜索：
- **状态 $s$**：当前已生成的思维链前缀
- **动作 $a$**：生成下一个思维 Token / 步骤
- **价值 $Q(s,a)$**：从状态 $s$ 执行动作 $a$ 后，到达正确答案的期望概率
- **选择策略**：UCB（Upper Confidence Bound）平衡探索与利用

$$\text{UCB}(s, a) = Q(s, a) + c \cdot \sqrt{\frac{\ln N(s)}{N(s, a)}}$$

其中 $N(s)$ 是状态 $s$ 被访问的次数，$N(s,a)$ 是动作 $a$ 从状态 $s$ 被选择的次数，$c$ 是探索常数。

## 3. 核心公式

### 3.1 经典单路径解码

在标准自回归解码中，每步选择概率最大的 Token（贪心解码）或采样一个 Token：

$$y_t = \arg\max_{y} P(y \mid x, y_{<t})$$

生成是单路径的，计算量等于输出长度。

### 3.2 多路径采样 + 验证器选择

Test-time Scaling 的基本框架：采样 $M$ 条推理路径，用验证器评分，选最优：

$$\boxed{Y_{\text{best}} = \arg\max_{Y_i} \text{Verifier}(Y_i) \cdot P(Y_i \mid X)}$$

其中：
- $Y_i$ 是第 $i$ 条采样路径的完整输出（含思维链 + 答案）
- $P(Y_i \mid X) = \prod_{t=1}^{|Y_i|} P(y_{i,t} \mid X, y_{i,<t})$ 是该路径的生成概率
- $\text{Verifier}(Y_i)$ 是验证器对路径 $Y_i$ 的评分（可以是 ORM、PRM 或 LLM-as-Judge）

### 3.3 多数投票（Majority Voting）

最简单的聚合策略：采样 $M$ 条路径，提取各自答案，选出现频率最高的：

$$Y_{\text{best}} = \text{mode}(\text{answer}(Y_1), \text{answer}(Y_2), \dots, \text{answer}(Y_M))$$

### 3.4 自一致性加权投票

更精细的版本：按路径概率加权投票：

$$Y_{\text{best}} = \arg\max_{a} \sum_{i: \text{answer}(Y_i)=a} P(Y_i \mid X)$$

即对每个候选答案 $a$，将所有产出该答案的路径概率求和，选总概率最大的答案。

### 3.5 过程奖励模型（PRM）引导搜索

PRM 对推理过程的每一步打分。设路径 $Y_i = (s_1, s_2, \dots, s_L)$，PRM 给出每步分数 $r(s_1), r(s_2), \dots, r(s_L)$。路径总分为：

$$R(Y_i) = \sum_{l=1}^{L} r(s_l) \quad \text{（求和）}$$

$$\text{或} \quad R(Y_i) = \prod_{l=1}^{L} \sigma(r(s_l)) \quad \text{（乘积，}\sigma\text{为sigmoid）}$$

搜索时优先扩展 $R$ 高的路径。

### 3.6 MCTS 的 UCB 选择

在树搜索中，从状态 $s$ 选择动作 $a$ 的策略：

$$a^* = \arg\max_a \left[ Q(s, a) + c \cdot \sqrt{\frac{\ln N(s)}{N(s, a)}} \right]$$

- $Q(s, a)$：利用项（exploitation），选择已知价值高的动作
- $c \cdot \sqrt{\ln N(s) / N(s,a)}$：探索项（exploration），优先选择探索次数少的动作
- $c$：探索常数，平衡利用与探索

### 3.7 推理计算量与性能的缩放关系

经验缩放定律：

$$\text{Accuracy}(C) = \alpha \cdot \log(C) + \beta$$

其中 $C$ 是推理计算预算（总生成 Token 数），$\alpha > 0$。这意味着：
- 推理算力增加 10 倍 → 准确率增加 $\alpha \cdot \log(10) \approx 2.3\alpha$
- 收益递减但持续增长，不像训练缩放那样有明显的饱和点

### 3.8 训练算力 vs 推理算力的权衡

给定总计算预算 $C_{\text{total}} = C_{\text{train}} + C_{\text{infer}}$，最优分配取决于任务难度：

- **简单任务**：大部分预算给训练，推理用少量算力即可
- **困难任务**：训练预算达到一定阈值后，推理算力的边际收益更高

这解释了为什么 o1/R1 在困难推理任务上优势明显，但在简单任务上与普通模型差距不大。

## 4. 小例子

### 4.1 设定

让一个 7B 模型解一道奥数题：

> "求所有正整数 $n$，使得 $n^2 + 2n + 2$ 是完全平方数。"

### 4.2 经典模式（无 Test-time Scaling）

模型直接输出答案：

```
n = 1 时，1+2+2=5 不是完全平方数... 答案：无解。
```

准确率约 15%（模型经常在中间推理出错但不自知）。

### 4.3 Test-time Scaling 模式（多路径采样 + 投票）

采样 $M=8$ 条推理路径：

| 路径 | 推理过程摘要 | 答案 | 路径概率 |
| --- | --- | --- | --- |
| 1 | 设 $n^2+2n+2=k^2$，变形为 $(n+1)^2+1=k^2$... | $n=0$（非正整数，排除） | 0.12 |
| 2 | $(n+1)^2+1=k^2 \Rightarrow k^2-(n+1)^2=1$... | 无正整数解 | 0.18 |
| 3 | 直接枚举 $n=1,2,3,4,5$，均不是完全平方数 | 无正整数解 | 0.15 |
| 4 | $(k-n-1)(k+n+1)=1$，因式分解... | 无正整数解 | 0.20 |
| 5 | 设 $k=n+1$，则 $k^2=(n+1)^2 < n^2+2n+2$... | 无正整数解 | 0.16 |
| 6 | 枚举到 $n=10$ 就停了，错误结论 | $n=7$ | 0.08 |
| 7 | 因式分解正确，推导完整 | 无正整数解 | 0.06 |
| 8 | 中间计算错误 | $n=3$ | 0.05 |

多数投票：6/8 条路径给出"无正整数解"，选择该答案。**准确率提升至约 80%。**

### 4.4 计算量对比

| 模式 | 生成 Token 数 | 准确率 |
| --- | --- | --- |
| 经典模式 | ~50 | 15% |
| 8 路径采样 | ~400 (8×50) | 80% |

计算量增加 8 倍，准确率从 15% 提升到 80%。

### 4.5 PRM 引导搜索的例子

如果使用 PRM 引导搜索，模型在路径 6（枚举到 $n=10$ 就停了）的中间步骤会被 PRM 打低分：

- 步骤"枚举到 $n=10$ 就停" → PRM 评分 $r = -0.8$（不合理，应继续或用代数方法）
- 搜索框架会在此处回溯，尝试其他路径

这比纯多数投票更高效——不需要完整生成错误路径就能及早剪枝。

## 5. PyTorch 实现要点

### 5.1 多路径采样 + 多数投票

```python
import torch

def parallel_sampling_and_vote(model, prompt, num_paths=8, max_new_tokens=256):
    """
    并行采样多条推理路径，用多数投票选择最终答案
    """
    all_answers = []
    all_probs = []

    for i in range(num_paths):
        # 每条路径用不同的随机种子（或不同 temperature）采样
        with torch.no_grad():
            output = model.generate(
                prompt,
                max_new_tokens=max_new_tokens,
                do_sample=True,          # 采样模式（非贪心）
                temperature=0.7,         # 适度随机，保证多样性
                top_p=0.95,
            )
        # 提取答案（假设答案在 "Answer:" 之后）
        answer = extract_answer(output)
        # 计算路径的生成概率
        log_prob = compute_sequence_logprob(model, output, prompt)

        all_answers.append(answer)
        all_probs.append(log_prob)

    # 多数投票（按路径概率加权）
    answer_votes = {}
    for ans, prob in zip(all_answers, all_probs):
        if ans not in answer_votes:
            answer_votes[ans] = 0.0
        answer_votes[ans] += torch.exp(prob).item()  # 加概率权重

    best_answer = max(answer_votes, key=answer_votes.get)
    return best_answer, answer_votes
```

### 5.2 PRM 引导的 Best-First Search

```python
import heapq

def prm_guided_search(model, prm_model, prompt, max_steps=100, beam_width=4):
    """
    用过程奖励模型引导的 Best-First Search
    """
    # 优先队列：(累积分数, 当前路径)
    queue = [(-0.0, prompt)]  # 负号因为 heapq 是最小堆
    best_solution = None
    best_score = float('-inf')

    for step in range(max_steps):
        if not queue:
            break

        # 取出当前得分最高的路径
        neg_score, current_path = heapq.heappop(queue)
        current_score = -neg_score

        # 生成下一步的候选
        with torch.no_grad():
            candidates = model.generate(
                current_path,
                max_new_tokens=32,
                do_sample=True,
                temperature=0.8,
                num_return_sequences=beam_width,
            )

        for cand in candidates:
            # PRM 对新步骤打分
            step_score = prm_model.score_step(cand)
            total_score = current_score + step_score

            # 检查是否完成
            if is_complete(cand):
                if total_score > best_score:
                    best_score = total_score
                    best_solution = cand
            else:
                heapq.heappush(queue, (-total_score, cand))

        # 只保留 top-K 路径（剪枝）
        if len(queue) > beam_width * 10:
            queue = heapq.nsmallest(beam_width * 5, queue)

    return best_solution
```

### 5.3 逐行解释

- `do_sample=True, temperature=0.7`：采样模式是 Test-time Scaling 的基础。贪心解码只会产生一条路径，无法多路径探索。temperature 控制随机性——太高路径质量差，太低路径缺乏多样性。
- `num_return_sequences=beam_width`：一次生成多个候选，减少前向传播次数。
- `compute_sequence_logprob`：计算整条路径的对数概率，用于加权投票。概率高的路径更可信。
- `prm_model.score_step(cand)`：PRM 对推理步骤打分，引导搜索朝高质量方向前进。
- `heapq` 优先队列：Best-First Search 的核心数据结构，始终扩展当前最优路径。
- `is_complete(cand)`：判断路径是否已产出最终答案，完成则记录，未完成则继续扩展。

## 6. 看代码时重点关注什么

### 6.1 采样温度与多样性

多路径采样有效的前提是路径有**多样性**。如果 temperature 太低，所有路径几乎相同，投票无意义。常用 temperature 范围 0.5-1.0。

### 6.2 验证器的质量

验证器（Verifier / PRM）的质量直接决定 Test-time Scaling 的上限：
- **弱验证器**：无法区分正确和错误路径，多路径采样退化为随机猜测
- **强验证器**：能准确识别正确推理，搜索效率大幅提升
- **LLM-as-Judge**：用另一个 LLM（或自身）作为验证器，灵活但可能引入偏差

### 6.3 自我纠错能力

Test-time Scaling 的关键前提是模型具备**自我纠错（Self-Correction）**能力。如果模型无法识别自己的错误，生成更多 Token 只会累积错误，而非修正。这是为什么 o1/R1 需要通过 RL 训练来强化纠错能力。

### 6.4 推理预算分配

不同难度的问题需要不同的推理预算。简单问题用少量算力即可，困难问题需要大量搜索。自适应预算分配（根据问题难度动态调整 $N_{\text{infer}}$）是工程优化的关键。

### 6.5 思维链的可见性

o1/R1 的思维链通常是**隐藏的**（不展示给用户），只输出最终答案。这带来两个问题：
- 用户无法审计推理过程
- 思维链 Token 仍消耗算力但不产生用户可见输出

### 6.6 奖励欺骗（Reward Hacking）

RL 训练推理能力时，模型可能学会"钻空子"——生成看似合理但实际错误的推理链来骗取奖励。需要设计鲁棒的奖励函数和验证机制。

## 7. 论文背景与动机

### 7.1 Chain-of-Thought（Wei et al., 2022）

CoT 是 Test-time Scaling 的思想先驱。它发现让模型在输出答案前先输出推理步骤，能显著提升推理任务性能。但 CoT 只是单路径的，没有利用多路径搜索。

### 7.2 Self-Consistency（Wang et al., 2022）

Self-Consistency 在 CoT 基础上引入多路径采样 + 多数投票，是 Test-time Scaling 的最简单形式。它不需要额外训练，纯推理时优化。

### 7.3 OpenAI o1（2024）

o1 是第一个将 Test-time Scaling 作为核心范式的产品级模型。它通过大规模 RL 训练让模型学会在输出前生成数千 Token 的内部思维链，在数学、编程等推理任务上达到 PhD 级别表现。o1 的发布标志着"推理算力"成为与"训练算力"同等重要的维度。

### 7.4 DeepSeek-R1（2024）

R1 通过纯 RL（GRPO）训练推理能力，无需过程奖励模型，仅用最终答案的正确性作为奖励。R1 证明了即使没有昂贵的 PRM 标注，也能通过 RL 激发强大的推理能力。R1 的思维链是可见的，具有极高的透明度。

### 7.5 Test-time Scaling Laws（Snell et al., 2024）

系统性地研究了推理计算量与性能的缩放关系，发现：
- 在固定推理预算下，较小模型 + 更多推理算力可以超越较大模型 + 较少推理算力
- 存在最优的模型大小与推理算力分配，取决于任务难度

## 8. 工程实践与调参直觉

### 8.1 采样数量 $M$ 的选择

- $M$ 太少（如 2-4）：投票统计性不足
- $M$ 太多（如 100+）：计算成本高，边际收益递减
- 经验值：$M=8\sim32$ 是常见范围，困难任务可增加到 64-128

### 8.2 采样温度

- 简单任务：temperature 0.3-0.5（路径质量高，少量采样即可）
- 困难任务：temperature 0.7-1.0（需要更多多样性来探索不同解法）

### 8.3 搜索深度 vs 宽度

- **深度优先**：生成更长的思维链，适合需要多步推理的问题
- **宽度优先**：多路径并行探索，适合有多种可能解法的问题
- 实际系统中通常结合两者（如 MCTS）

### 8.4 何时停止搜索

- **固定预算**：生成 $N$ 个 Token 后停止（简单但可能浪费或不足）
- **置信度阈值**：当某答案的投票占比超过阈值（如 80%）时停止
- ** diminishing returns**：当连续 $K$ 步搜索未改善最优解时停止

## 9. 常见误区与陷阱

### 9.1 "生成更多 Token 一定更好"

错误。如果模型缺乏自我纠错能力，更多 Token 只会累积错误。Test-time Scaling 的前提是模型能利用额外算力进行有效推理和纠错。

### 9.2 "Test-time Scaling 可以替代训练"

错误。推理算力扩展和训练算力扩展是互补的，不是替代关系。模型需要足够的训练来获得基础能力，推理扩展才能在此基础上深化。

### 9.3 "多路径采样总是有效"

不一定。如果问题只有唯一正确解法且模型很难采到正确路径（概率极低），多路径采样需要极大的 $M$ 才能覆盖正确答案，效率低下。

### 9.4 "思维链越长越好"

过长思维链可能引入更多错误累积点。最优思维链长度取决于任务复杂度和模型能力。过长的链还增加延迟和成本。

### 9.5 忽视验证器的偏差

验证器本身可能有偏差（如偏好某些答案格式）。如果验证器有偏差，搜索会朝偏差方向收敛，而非真正的最优解。

## 10. 与其他方法对比

| 方法 | 计算位置 | 需要额外训练？ | 推理算力 | 代表 |
| --- | --- | --- | --- | --- |
| 贪心解码 | 推理 | 否 | 1x | 标准 LLM |
| Chain-of-Thought | 推理 | 否（提示工程） | 2-5x | CoT prompting |
| Self-Consistency | 推理 | 否 | Mx | 多路径投票 |
| Beam Search | 推理 | 否 | Bx | 经典搜索 |
| MCTS + PRM | 推理 | 是（训练 PRM） | 10-100x | AlphaCode, o1 |
| RL 推理训练 | 训练 + 推理 | 是（大规模 RL） | 10-1000x | o1, R1 |
| 增大模型参数 | 训练 | 是 | 1x | GPT-3, LLaMA |

### 10.1 Test-time Scaling vs Training-time Scaling

| 方面 | Training-time Scaling | Test-time Scaling |
| --- | --- | --- |
| 成本位置 | 训练阶段（一次性） | 推理阶段（每次调用） |
| 边际成本 | 低（训练完后推理便宜） | 高（每次推理都消耗算力） |
| 适用场景 | 通用能力提升 | 困难推理任务 |
| 灵活性 | 低（模型固定） | 高（可动态调整预算） |

### 10.2 内部扩展 vs 外部扩展

| 方面 | 内部扩展（o1/R1） | 外部扩展（MCTS/投票） |
| --- | --- | --- |
| 模型修改 | 需要 RL 训练 | 不需要 |
| 灵活性 | 模型自主决定思考量 | 框架控制搜索策略 |
| 透明度 | 思维链可能隐藏 | 搜索过程可审计 |
| 适用模型 | 专用推理模型 | 任意 LLM |

## 11. 扩展阅读

- **Chain-of-Thought**（Wei et al., 2022）：推理链的奠基工作
- **Self-Consistency**（Wang et al., 2022）：多路径采样 + 投票
- **Tree of Thoughts**（Yao et al., 2023）：树结构推理搜索
- **OpenAI o1 技术博客**（2024）：产品级 Test-time Scaling 的里程碑
- **DeepSeek-R1 论文**（2024）：纯 RL 训练推理能力的实践
- **Scaling LLM Test-Time Compute**（Snell et al., 2024）：推理算力缩放定律的系统研究
- **Let's Verify Step by Step**（Lightman et al., 2023）：过程奖励模型（PRM）的训练与应用
- **AlphaCode**（Li et al., 2022）：MCTS + LLM 在编程竞赛中的应用
