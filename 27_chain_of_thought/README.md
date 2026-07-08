# 27 Chain of Thought

## 1. 这个模块在做什么

`思维链`（Chain of Thought, CoT）是大语言模型时代最具影响力的提示技术之一。它的核心思想极其朴素却极其有效：**不要让模型直接给出最终答案，而是引导模型把推理过程一步一步写出来，再在最后给出答案。**

### 1.1 背景与动机

在 CoT 出现之前，人们使用大语言模型解决数学题、逻辑题时，通常采用"直接提问"模式：

```
问：小明有5个苹果，吃了2个，又买了3个，现在有几个？
答：6个
```

然而当问题变复杂（多步推理、需要中间计算）时，直接回答模式的准确率会急剧下降。原因在于：Transformer 的自回归生成本质上是"一次预测一个 token"，当模型需要在单步内完成"理解题意 → 拆解步骤 → 心算中间结果 → 综合得出答案"时，中间计算被压缩在极少的 token 里，极易出错。

CoT 的洞察是：**既然模型每生成一个 token 都会把它加入上下文重新参与 attention 计算，那么让模型先写出中间步骤，就等于让模型把自己的"工作记忆"外化到上下文中，后续步骤可以 attend 到这些显式的中间结果，从而大幅降低出错概率。**

### 1.2 核心思想

CoT 有两种典型触发方式：

1. **Few-shot CoT**：在 prompt 中给出几个带推理过程的示例，模型模仿这种"先推理后回答"的格式。
2. **Zero-shot CoT**：在 prompt 末尾加上一句魔法咒语 `"Let's think step by step."`，即可激发模型展开推理。

### 1.3 在 Transformer 发展史中的位置

- 2022 年 1 月，Wei 等人发表《Chain-of-Thought Prompting Elicits Reasoning in Large Language Models》，首次系统证明 CoT 能让大模型在 GSM8K 等推理基准上大幅提升。
- CoT 是后续一系列工作的基石：Self-Consistency（多路径投票）、Tree of Thoughts（树搜索）、ReAct（推理+工具调用）、Process Reward Model（过程奖励）等都建立在"显式中间推理"这一思想之上。
- 在 RLHF/RLAIF 时代，CoT 成为训练推理模型（如 OpenAI o1、DeepSeek-R1）的核心范式：模型被训练为"先长篇推理、再给出答案"。

### 1.4 为什么只有大模型才涌现 CoT 能力

一个关键发现是：CoT 能力是**涌现的**（emergent）。在小模型（<10B 参数）上，加 CoT 提示反而可能降低性能；只有当模型规模超过某个阈值（约 60B+）后，CoT 才带来显著收益。直觉解释：小模型的单步推理能力不足以支撑"写出正确中间步骤"，错误的中间步骤会误导后续生成，反而比直接猜更糟。

## 2. 所需数学知识

| 数学知识 | 用途 |
| --- | --- |
| 条件概率链式法则 | 将联合概率 $P(Y, R \mid X)$ 分解为逐步条件概率的乘积，这是 CoT 的数学基础 |
| 自回归分解 | Transformer 逐 token 生成，每步条件依赖于全部历史 token，CoT 利用这一点把"思考"写入历史 |
| 贝叶斯视角下的中间变量 | 推理链 $R$ 可视为引入的辅助变量（latent variable），通过边际化 $R$ 来提升 $P(Y\mid X)$ |
| 信息论中的互信息 | 中间步骤 $R$ 携带了从 $X$ 到 $Y$ 的大部分信息，降低了单步映射的信息瓶颈 |
| 计算复杂度理论 | CoT 相当于用更多"计算步"（生成 token）换取更低的"单步推理难度"，类似计算复杂度中的时间-空间权衡 |

### 2.1 条件概率链式法则详解

对于任意随机变量序列 $X_1, X_2, \dots, X_n$，其联合概率可分解为：

$$P(X_1, X_2, \dots, X_n) = \prod_{i=1}^{n} P(X_i \mid X_{<i})$$

这就是自回归语言模型的数学根基。CoT 的精妙之处在于：它不是改变这个分解本身，而是**改变了分解的粒度**——把"直接从 $X$ 到 $Y$"的一步映射，替换为"从 $X$ 到 $r_1$ 到 $r_2$ ... 到 $Y$"的多步映射，每一步的条件概率都更容易被模型正确估计。

### 2.2 辅助变量视角

从概率图模型角度看，CoT 引入了一组辅助变量 $R = (r_1, \dots, r_n)$：

$$P(Y \mid X) = \sum_R P(Y, R \mid X) = \sum_R P(R \mid X) P(Y \mid X, R)$$

直接模式下模型试图直接拟合 $P(Y \mid X)$；CoT 模式下模型显式生成某个 $R$，然后基于 $P(Y \mid X, R)$ 给出答案。由于 $R$ 携带了从 $X$ 推导 $Y$ 的中间信息，条件熵 $H(Y \mid X, R) \leq H(Y \mid X)$，即给定推理链后答案的不确定性更低。

## 3. 核心公式

### 3.1 直接回答模式

模型直接根据问题 $X$ 生成答案 $Y$（一个 token 序列）：

$$P(Y \mid X) = \prod_{j=1}^{|Y|} P(y_j \mid X, y_{<j})$$

这里模型需要在一个"跳跃"中完成所有推理。

### 3.2 思维链模式

模型先生成推理链 $R = [r_1, r_2, \dots, r_n]$（每个 $r_i$ 可以是一个或多个 token），再生成答案 $Y$。联合概率：

$$P(Y, R \mid X) = P(R \mid X) \cdot P(Y \mid X, R)$$

展开为完整的自回归乘积链：

$$\boxed{P(Y, R \mid X) = \prod_{i=1}^{n} P(r_i \mid X, r_{<i}) \cdot \prod_{j=1}^{|Y|} P(y_j \mid X, R, y_{<j})}$$

### 3.3 为什么 CoT 能提升准确率——逐步推导

**关键定理（直觉版）**：如果存在一条推理链 $R^*$ 使得 $P(Y_{\text{correct}} \mid X, R^*)$ 接近 1，而 $P(Y_{\text{correct}} \mid X)$ 较低，那么 CoT 生成模式有更高概率输出正确答案。

**推导**：

1. 直接模式下，模型输出正确答案的概率为 $P_{\text{direct}} = P(Y_{\text{correct}} \mid X)$。
2. CoT 模式下，模型输出正确答案的概率为：

$$P_{\text{CoT}} = \sum_R P(R \mid X) P(Y_{\text{correct}} \mid X, R)$$

3. 如果模型能以概率 $p_R$ 生成好的推理链 $R^*$，且 $P(Y_{\text{correct}} \mid X, R^*) = p_Y$ 接近 1，则：

$$P_{\text{CoT}} \geq p_R \cdot p_Y$$

4. 当 $p_R \cdot p_Y > P_{\text{direct}}$ 时，CoT 带来净收益。这正是大模型的情况：大模型 $p_R$ 高（能写出正确推理），$p_Y$ 高（基于正确推理得出正确答案），而 $P_{\text{direct}}$ 低（一步推理太难）。

### 3.4 Self-Consistency 公式

Self-Consistency 是 CoT 的重要增强：采样 $N$ 条推理链 $\{R^{(1)}, \dots, R^{(N)}\}$，对每条得到答案 $Y^{(i)}$，取多数投票：

$$Y^* = \arg\max_Y \sum_{i=1}^{N} \mathbb{1}[Y^{(i)} = Y]$$

更精细的版本按路径概率加权：

$$Y^* = \arg\max_Y \sum_{i: Y^{(i)}=Y} P(Y^{(i)}, R^{(i)} \mid X)$$

## 4. 小例子

### 4.1 简单算术题

**问题**：`小明有 5 个苹果，吃了 2 个，又买了 3 个，现在有几个？`

**直接回答模式**（模拟概率）：
- 模型看到"5个苹果...现在有几个"，最可能直接输出 `5`（注意力被"5"这个数字吸引，概率最高）。
- 正确答案 `6` 的概率较低，因为需要完成两步运算。

**思维链模式**：
```
第一步：原有 5 个，吃了 2 个，剩下 5 - 2 = 3 个。
第二步：又买了 3 个，所以现在有 3 + 3 = 6 个。
答案是: 6个
```
- 生成 `5 - 2 = 3` 后，`3` 进入上下文。
- 生成 `3 + 3 = 6` 时，模型 attend 到上一步的 `3`，计算变得几乎确定。
- 最终 `6` 的概率远高于直接模式。

### 4.2 手算概率链

假设简化为离散步骤，每步只有 2 个候选 token：

| 步骤 | 候选 | 概率 |
| --- | --- | --- |
| $r_1$ | "5-2=3" | 0.9 |
| $r_1$ | "5-2=2" | 0.1 |
| $r_2 \mid r_1=\text{"5-2=3"}$ | "3+3=6" | 0.95 |
| $r_2 \mid r_1=\text{"5-2=3"}$ | "3+3=5" | 0.05 |
| $r_2 \mid r_1=\text{"5-2=2"}$ | "2+3=6" | 0.3 |
| $r_2 \mid r_1=\text{"5-2=2"}$ | "2+3=5" | 0.7 |

正确答案概率：
$$P_{\text{CoT}} = 0.9 \times 0.95 + 0.1 \times 0.3 = 0.855 + 0.03 = 0.885$$

而直接模式下 $P(Y=6 \mid X) \approx 0.3$。CoT 将准确率从 30% 提升到 88.5%。

## 5. PyTorch 实现要点

CoT 本质是提示工程策略，不需要修改模型结构。但理解模型如何在生成中利用历史 token，有助于编写 CoT 相关的推理代码。

```python
import torch
import torch.nn.functional as F

def generate_with_cot(model, tokenizer, question, max_new_tokens=256):
    """
    使用 Zero-shot CoT 进行生成。
    核心是在 prompt 末尾追加 "Let's think step by step."
    """
    # 1. 构造 CoT prompt
    cot_prompt = f"{question}\nLet's think step by step.\n"
    input_ids = tokenizer.encode(cot_prompt, return_tensors="pt").to(model.device)
    
    # 2. 自回归生成：每一步都将已生成的 token 纳入上下文
    #    这正是 CoT 的数学基础——中间 token 成为后续 attention 的 key/value
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # 模型前向：输出下一个 token 的 logits
            outputs = model(input_ids)
            next_token_logits = outputs.logits[:, -1, :]  # [1, vocab_size]
            
            # 贪心解码（也可用 top-p / temperature 采样）
            next_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            
            # 遇到 EOS 则停止
            if next_token_id.item() == tokenizer.eos_token_id:
                break
            
            # 关键：将新 token 追加到 input_ids，成为下一步的上下文
            # 中间推理 token 就这样"外化"为工作记忆
            input_ids = torch.cat([input_ids, next_token_id], dim=-1)
    
    return tokenizer.decode(input_ids[0], skip_special_tokens=True)


def generate_with_kv_cache(model, tokenizer, question, max_new_tokens=256):
    """
    使用 KV-Cache 加速 CoT 生成。
    CoT 会产生大量中间 token，KV-Cache 避免重复计算历史 attention。
    """
    cot_prompt = f"{question}\nLet's think step by step.\n"
    input_ids = tokenizer.encode(cot_prompt, return_tensors="pt").to(model.device)
    
    # past_key_values 缓存历史 K/V，避免每步重算
    past_key_values = None
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            outputs = model(
                input_ids if past_key_values is None else input_ids[:, -1:],
                past_key_values=past_key_values,
                use_cache=True
            )
            past_key_values = outputs.past_key_values
            next_token_logits = outputs.logits[:, -1, :]
            next_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            
            if next_token_id.item() == tokenizer.eos_token_id:
                break
            input_ids = torch.cat([input_ids, next_token_id], dim=-1)
    
    return tokenizer.decode(input_ids[0], skip_special_tokens=True)
```

### 5.1 代码逐行解释

1. `cot_prompt` 的构造是 CoT 的全部"魔法"——`"Let's think step by step."` 这句话将模型引导到"先写推理"的生成模式。
2. 自回归循环中，每次 `model(input_ids)` 都把**全部历史 token**（包括已生成的推理步骤）送入模型，模型通过 causal attention 利用这些中间结果。
3. `next_token_id` 被追加到 `input_ids`，这就是"工作记忆外化"的实现。
4. KV-Cache 版本中，`past_key_values` 缓存了历史 attention 的 Key/Value 矩阵，避免每步 $O(n^2)$ 的重复计算，对长 CoT 尤为重要。

## 6. 看代码时重点关注什么

- **CoT 的成功依赖于模型规模**：小模型加 CoT 提示可能适得其反。在代码中如果发现小模型 CoT 后准确率下降，这是正常现象，不是 bug。
- **中间 token 的 attention 可视化**：用 attention 可视化工具观察模型在生成答案时 attend 到哪些中间步骤 token，能直观看到 CoT 的工作机制。
- **生成长度与 max_new_tokens**：CoT 推理链可能很长，`max_new_tokens` 设置过小会截断推理过程导致答案错误。实际应用中常设为 512~4096。
- **解码策略的影响**：贪心解码可能导致推理链走入"死胡同"；使用 temperature=0.7 + top-p=0.9 的采样配合 Self-Consistency 效果更佳。
- **EOS 检测**：模型可能在写完推理后忘记输出最终答案就生成 EOS。Few-shot 示例中明确展示"推理→答案"格式可缓解此问题。

## 7. 论文背景与动机

### 7.1 论文信息

- **标题**：*Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*
- **作者**：Jason Wei, Yi Tay, Rishi Bommasani 等（Google Research）
- **时间**：2022 年 1 月（NeurIPS 2022）

### 7.2 时代背景

2021-2022 年，GPT-3 等大模型已在许多 NLP 任务上表现优异，但在需要多步推理的任务（数学应用题 GSM8K、逻辑推理、符号操作）上表现仍然很差。GSM8K 上即使是最大的模型也只有 10-20% 的准确率。研究者发现：人类解决这些问题时不会一步到位，而是写出中间步骤。问题在于——如何让模型也这样做？

### 7.3 关键实验发现

- 在 PaLM-540B 上，CoT few-shot prompting 让 GSM8K 准确率从 17.7% 跃升至 56.9%。
- 在 10B 以下模型上，CoT 几乎无效果甚至有害——这是"涌现能力"的经典案例。
- CoT 对算术、常识、符号推理三类任务均有显著提升。

## 8. 工程实践与调参直觉

### 8.1 何时使用 CoT

| 场景 | 是否推荐 CoT |
| --- | --- |
| 多步数学/逻辑推理 | 强烈推荐 |
| 常识推理 | 推荐 |
| 简单事实问答 | 不推荐（浪费 token） |
| 翻译、摘要 | 不推荐 |
| 代码生成 | 推荐（类似规划） |

### 8.2 提示工程直觉

- **Zero-shot CoT**：`"Let's think step by step."` 简单有效，适合快速验证。
- **Few-shot CoT**：提供 2-4 个高质量推理示例，效果通常优于 zero-shot。
- **结构化推理**：要求模型用 `"Step 1: ... Step 2: ..."` 格式输出，可进一步提升可读性和准确率。
- **"Let's think carefully step by step"** 比 `"Let's think step by step"` 有时效果更好——"carefully"一词降低了 temperature 的等效效果。

### 8.3 与 Self-Consistency 配合

采样 $N=5\sim20$ 条推理链，取多数投票。这是几乎免费的准确率提升手段，代价是推理成本翻 $N$ 倍。

## 9. 常见误区与陷阱

### 9.1 "CoT 让所有任务都变好"

**错误**。CoT 对简单任务可能有害：它增加了输出长度和延迟，且对于不需要推理的任务（如"法国首都是哪里？"），中间步骤反而可能引入噪声。

### 9.2 "小模型加 CoT 也能提升"

**错误**。CoT 是涌现能力。7B 以下模型加 CoT 往往降低性能，因为模型无法生成正确的中间步骤，错误步骤会误导后续生成。

### 9.3 "推理链越长越好"

**不一定**。过长的推理链可能包含冗余或错误步骤，且消耗更多 token。研究表明存在"推理长度-准确率"的收益递减点。

### 9.4 "CoT 等于让模型真正理解了推理"

**过度解读**。CoT 提升的是"分步计算"的可靠性，但模型仍可能在简单逻辑上犯错（如符号推理中的错误传递）。CoT 是工具而非万能药。

## 10. 与其他方法对比

| 方法 | 核心思想 | 搜索空间 | 计算开销 | 适用场景 |
| --- | --- | --- | --- | --- |
| 直接回答 | 一步到位 | 单条路径 | 最低 | 简单任务 |
| CoT | 线性逐步推理 | 单条路径 | 中 | 多步推理 |
| Self-Consistency | 多条 CoT 投票 | $N$ 条独立路径 | $N\times$ | 高准确率需求 |
| Tree of Thoughts | 树搜索+回溯 | 树状路径 | 高 | 需要规划/搜索的任务 |
| ReAct | CoT + 工具调用 | 带外部反馈的路径 | 中-高 | 需要外部信息 |
| Process Reward Model | 对每步推理打分 | 带过程奖励的路径 | 高（需训练PRM） | 训练推理模型 |

### 10.1 CoT vs Tree of Thoughts

CoT 是"一条路走到底"，没有回溯；ToT 允许在中间步骤评估、剪枝、回溯，适合需要前瞻和搜索的任务（如 24 点游戏、创意写作），但计算开销大得多。

### 10.2 CoT vs ReAct

CoT 的推理完全在模型内部进行，无法获取外部信息；ReAct 在推理过程中插入工具调用（搜索、计算器等），将外部观察纳入上下文，适合需要实时信息或精确计算的任务。

## 11. 扩展阅读

- **原始论文**：Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models", NeurIPS 2022
- **Zero-shot CoT**：Kojima et al., "Large Language Models are Zero-Shot Reasoners", NeurIPS 2022
- **Self-Consistency**：Wang et al., "Self-Consistency Improves Chain of Thought Reasoning in Language Models", ICLR 2023
- **涌现能力**：Wei et al., "Emergent Abilities of Large Language Models", TMLR 2022
- **过程奖励**：Lightman et al., "Let's Verify Step by Step", ICLR 2024
- **推理模型综述**：Survey on Reasoning with Language Models (2024)
- **相关博客**：Google Research Blog "Chain-of-Thought Prompting"
