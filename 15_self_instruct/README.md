# 15 Self-Instruct (Instruction Bootstrapping)

## 1. 这个模块在做什么

Self-Instruct 是 Tong et al.（华盛顿大学 + Meta + NYU）于 2022 年底提出的方法，论文标题为 "Self-Instruct: Aligning Language Models with Self-Generated Instructions"。它的核心思想极其简洁而优雅：**让语言模型自己生成训练数据来微调自己**，从而以极低的成本将一个普通预训练模型转化为能遵循指令的助手模型。

**核心问题**：2022 年，InstructGPT/ChatGPT 展示了指令微调的威力，但高质量的"指令-回答"对数据极其稀缺。人工编写一条高质量指令数据可能需要 10~30 分钟，构建数万条数据集（如 InstructGPT 的 SFT 数据）成本数万美元。Self-Instruct 的洞察是：**一个预训练语言模型（即使是 GPT-3 级别）已经"见过"海量的指令式文本（如论坛问答、教程、FAQ），它有能力自己生成类似的指令数据**。

**Self-Instruct 的四步流程**：

1. **种子任务（Seed Tasks）**：人工编写少量（约 175 条）高质量的"指令-输入-输出"三元组作为种子，覆盖分类、生成、翻译、问答等多种任务类型。
2. **指令生成（Instruction Generation）**：以种子任务为 few-shot 示例，让语言模型生成新的指令。
3. **指令过滤（Instruction Filtering）**：用 ROUGE-L 相似度过滤掉与已有指令过于相似的新指令，保证多样性。
4. **输入输出生成（Instance Generation）**：对保留下的新指令，让模型生成对应的输入和输出，再经过格式过滤和去重，得到最终的训练数据。

用这些自动生成的数据微调基础模型，即可得到一个能遵循指令的模型。Self-Instruct 论文显示，用 GPT-3 自动生成的 5 万条数据微调 LLaMA，得到的 Alpaca 模型在人类评估中接近 InstructGPT 的效果——而成本仅约 500 美元（API 调用费）。

在 Transformer 发展史中，Self-Instruct 的地位是：**它开创了"数据自我合成（data self-synthesis）"范式**，证明了指令微调的数据瓶颈可以用模型自身能力来突破。此后 Alpaca、Vicuna、BELLE、Unnatural Instructions 等大量工作都直接采用或改进了 Self-Instruct 流程。

## 2. 所需数学知识

| 数学知识 | 在本文中的作用 |
| --- | --- |
| 最长公共子序列 (LCS, Longest Common Subsequence) | ROUGE-L 指标的底层算法，衡量两条指令的文本相似度 |
| ROUGE-L 指标 | 过滤冗余指令，确保新生成指令的多样性 |
| 精确率 $P$ 与召回率 $R$ | ROUGE-L 的两个组件，衡量匹配的方向性 |
| F-measure / F-beta 分数 | ROUGE-L 的最终聚合形式，平衡精确率和召回率 |
| 动态规划 (Dynamic Programming) | LCS 的高效计算方法 |
| Few-shot Prompting | 以种子任务作为上下文示例引导模型生成 |
| 交叉熵损失 | 用生成的指令数据微调模型的训练目标 |

### 2.1 最长公共子序列 (LCS)

给定两个序列 $X = [x_1, \dots, x_m]$ 和 $Y = [y_1, \dots, y_n]$，LCS 是同时出现在 $X$ 和 $Y$ 中的最长子序列（不要求连续，但要求顺序一致）。例如 $X = \text{"ABCBDAB"}$, $Y = \text{"BDCAB"}$，LCS 为 "BCAB" 或 "BDAB"，长度为 4。

LCS 用动态规划计算，时间复杂度 $O(mn)$：

$$\text{LCS}(i,j) = \begin{cases} 0 & \text{if } i=0 \text{ or } j=0 \\ \text{LCS}(i-1, j-1) + 1 & \text{if } x_i = y_j \\ \max(\text{LCS}(i-1, j), \text{LCS}(i, j-1)) & \text{if } x_i \neq y_j \end{cases}$$

### 2.2 ROUGE-L 指标

ROUGE-L 基于 LCS 衡量文本相似度。设候选文本 $I_{new}$ 长度为 $|I_{new}|$，参考文本 $I_{old}$ 长度为 $|I_{old}|$，LCS 长度为 $L$：

- 召回率（Recall）：$R_L = \frac{L}{|I_{old}|}$，衡量参考文本中有多少被候选覆盖。
- 精确率（Precision）：$P_L = \frac{L}{|I_{new}|}$，衡量候选文本中有多少匹配到参考。
- F-measure：$F_\beta = \frac{(1+\beta^2) R_L P_L}{R_L + \beta^2 P_L}$

当 $\beta = 1$ 时为 F1 分数。Self-Instruct 中 $\beta$ 通常取 1.2（略偏召回率）。

### 2.3 为什么用 ROUGE-L 而非编辑距离或 BLEU

- **BLEU** 主要用于机器翻译评估，侧重精确率（n-gram 匹配），不适合指令去重。
- **编辑距离** 计算成本高（$O(mn)$ 但常数更大），且对词序敏感度不如 LCS。
- **ROUGE-L** 基于 LCS，对词序有一定容忍度，且同时考虑精确率和召回率，适合衡量"两条指令是否在表达相似的任务"。

## 3. 核心公式

### 3.1 ROUGE-L 计算

设新生成指令 $I_{new}$，已有指令池 $\mathbf{I}_{pool} = \{I_1, I_2, \dots, I_N\}$。对每条已有指令 $I_{old}$，计算 ROUGE-L：

$$R_L = \frac{\text{LCS}(I_{new}, I_{old})}{|I_{old}|}, \qquad P_L = \frac{\text{LCS}(I_{new}, I_{old})}{|I_{new}|}$$

$$\text{ROUGE-L}(I_{new}, I_{old}) = \frac{(1 + \beta^2) R_L P_L}{R_L + \beta^2 P_L}$$

### 3.2 过滤决策

计算新指令与池中所有指令的最大相似度：

$$\text{sim}_{max} = \max_{I_{old} \in \mathbf{I}_{pool}} \text{ROUGE-L}(I_{new}, I_{old})$$

如果 $\text{sim}_{max} < \tau$（阈值通常 $\tau \approx 0.7$），则将 $I_{new}$ 加入指令池；否则丢弃。

### 3.3 LCS 动态规划递推

$$\text{dp}[i][j] = \begin{cases} 0 & i=0 \text{ 或 } j=0 \\ \text{dp}[i-1][j-1] + 1 & I_{new}[i] = I_{old}[j] \\ \max(\text{dp}[i-1][j], \text{dp}[i][j-1]) & I_{new}[i] \neq I_{old}[j] \end{cases}$$

最终 $\text{LCS} = \text{dp}[m][n]$。

### 3.4 指令微调的损失函数

用生成的指令数据集 $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^M$ 微调模型，损失为标准语言模型交叉熵（只在回答部分计算）：

$$\mathcal{L}_{SFT}(\theta) = -\sum_{i=1}^M \sum_{t=1}^{|y_i|} \log \pi_\theta(y_{i,t} | x_i, y_{i,<t})$$

### 3.5 多样性度量

整个指令池的多样性可以用平均 pairwise 距离衡量：

$$\text{Diversity}(\mathbf{I}_{pool}) = \frac{1}{N^2} \sum_{i \neq j} \left(1 - \text{ROUGE-L}(I_i, I_j)\right)$$

ROUGE-L 过滤的目标就是维持高多样性。

## 4. 小例子

### 4.1 ROUGE-L 手算

**新指令** $I_{new}$ = "请帮我写一封感谢信"（分词后：`[请, 帮, 我, 写, 一, 封, 感, 谢, 信]`，长度 9）

**已有指令** $I_{old}$ = "帮我给老师写一封感谢信"（分词后：`[帮, 我, 给, 老, 师, 写, 一, 封, 感, 谢, 信]`，长度 11）

**LCS 计算**（简化展示）：

| | | 帮 | 我 | 给 | 老 | 师 | 写 | 一 | 封 | 感 | 谢 | 信 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **请** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **帮** | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| **我** | 0 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| **写** | 0 | 1 | 2 | 2 | 2 | 2 | 3 | 3 | 3 | 3 | 3 | 3 |
| **一** | 0 | 1 | 2 | 2 | 2 | 2 | 3 | 4 | 4 | 4 | 4 | 4 |
| **封** | 0 | 1 | 2 | 2 | 2 | 2 | 3 | 4 | 5 | 5 | 5 | 5 |
| **感** | 0 | 1 | 2 | 2 | 2 | 2 | 3 | 4 | 5 | 6 | 6 | 6 |
| **谢** | 0 | 1 | 2 | 2 | 2 | 2 | 3 | 4 | 5 | 6 | 7 | 7 |
| **信** | 0 | 1 | 2 | 2 | 2 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |

LCS = 8（"帮我写一封感谢信"）。

- $R_L = 8 / 11 \approx 0.727$
- $P_L = 8 / 9 \approx 0.889$
- $\text{ROUGE-L} = \frac{(1+1) \times 0.727 \times 0.889}{0.727 + 0.889} = \frac{1.293}{1.616} \approx 0.800$

由于 $0.800 > \tau = 0.7$，该新指令被**丢弃**（与已有指令过于相似）。

### 4.2 过滤决策对比

| 新指令 | 已有指令 | ROUGE-L | 决策 ($\tau=0.7$) |
| --- | --- | --- | --- |
| "请帮我写一封感谢信" | "帮我给老师写一封感谢信" | 0.80 | 丢弃 |
| "解释量子纠缠的原理" | "帮我给老师写一封感谢信" | 0.05 | 保留 |
| "将以下英文翻译为中文" | "把下面的中文翻译成英文" | 0.65 | 保留 |
| "翻译以下英文为中文" | "将以下英文翻译为中文" | 0.92 | 丢弃 |

### 4.3 数据量与成本估算

Self-Instruct 论文的典型配置：
- 种子任务：175 条（人工编写，约 10 小时）
- 生成轮次：每轮生成 8 条新指令，约 5000 轮
- 过滤后保留：约 50,000 条指令（过滤率约 50%）
- 每条指令生成 1 个实例，最终约 50,000 条训练数据
- API 成本（用 GPT-3）：约 $500

对比 InstructGPT 的人工标注：约 $100,000+。Self-Instruct 成本降低约 200 倍。

## 5. PyTorch 实现要点

### 5.1 LCS 计算

```python
def lcs_length(x, y):
    """
    计算两个序列的最长公共子序列长度
    x, y: list of tokens (或字符串列表)
    返回: LCS 长度
    """
    m, n = len(x), len(y)
    # dp[i][j] = x[:i] 和 y[:j] 的 LCS 长度
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if x[i-1] == y[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    return dp[m][n]
```

### 5.2 ROUGE-L 计算

```python
def rouge_l(new_tokens, old_tokens, beta=1.2):
    """
    计算 ROUGE-L 分数
    new_tokens, old_tokens: 分词后的 token 列表
    """
    lcs_len = lcs_length(new_tokens, old_tokens)
    if lcs_len == 0:
        return 0.0
    
    # 召回率：LCS / 参考文本长度
    recall = lcs_len / len(old_tokens)
    # 精确率：LCS / 候选文本长度
    precision = lcs_len / len(new_tokens)
    
    # F-beta 分数
    beta_sq = beta ** 2
    if recall + precision == 0:
        return 0.0
    return (1 + beta_sq) * recall * precision / (recall + beta_sq * precision)
```

### 5.3 指令过滤

```python
def should_keep(new_instruction, instruction_pool, tau=0.7, beta=1.2):
    """
    判断新指令是否应加入池中
    返回: (是否保留, 最大相似度)
    """
    new_tokens = list(new_instruction)  # 简化：按字符分词
    
    max_sim = 0.0
    for old_instruction in instruction_pool:
        old_tokens = list(old_instruction)
        sim = rouge_l(new_tokens, old_tokens, beta)
        max_sim = max(max_sim, sim)
    
    return max_sim < tau, max_sim
```

### 5.4 Self-Instruct 生成流程

```python
def self_instruct_pipeline(model, tokenizer, seed_tasks, num_rounds=5000, 
                           tau=0.7, gen_per_round=8):
    """
    Self-Instruct 完整流程（简化版）
    """
    instruction_pool = [task['instruction'] for task in seed_tasks]
    dataset = list(seed_tasks)  # 初始包含种子任务
    
    for round_idx in range(num_rounds):
        # 1. 随机采样 few-shot 示例
        examples = random.sample(seed_tasks, min(8, len(seed_tasks)))
        
        # 2. 构造生成提示词
        prompt = format_instruction_prompt(examples)
        
        # 3. 让模型生成新指令
        new_instructions = model.generate(prompt, num_return_sequences=gen_per_round)
        
        for inst in new_instructions:
            # 4. 过滤：ROUGE-L 去重
            keep, sim = should_keep(inst, instruction_pool, tau)
            if keep:
                instruction_pool.append(inst)
                
                # 5. 生成对应的输入和输出
                instance = generate_instance(model, tokenizer, inst)
                if instance is not None:
                    dataset.append(instance)
    
    return dataset
```

### 5.5 用生成数据微调

```python
def finetune_with_self_instruct(model, dataset, optimizer, epochs=3):
    """用 Self-Instruct 生成的数据微调模型"""
    for epoch in range(epochs):
        for item in dataset:
            # 构造输入：指令 + 输入 + 输出
            input_text = format_input(item['instruction'], item.get('input', ''))
            output_text = item['output']
            full_text = input_text + output_text
            
            # 只在输出部分计算损失
            inputs = tokenizer(full_text, return_tensors="pt")
            labels = tokenizer(full_text, return_tensors="pt")["input_ids"]
            # 将输入部分标签设为 -100（不计算损失）
            input_len = len(tokenizer(input_text)["input_ids"])
            labels[0, :input_len] = -100
            
            outputs = model(**inputs, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
```

## 6. 看代码时重点关注什么

1. **LCS 的分词粒度**：ROUGE-L 在词级别还是字符级别计算会影响结果。中文通常按字符分词（因为中文分词本身有歧义），英文按空格分词。论文中英文用词级别。
2. **$\tau$ 阈值的调节**：$\tau$ 太低（如 0.5）会导致大量相似指令通过，多样性不足；$\tau$ 太高（如 0.9）会过度过滤，数据量不足。论文推荐 0.7。
3. **few-shot 示例的采样策略**：每次生成时从种子任务中随机采样 6~8 条作为示例。采样策略影响生成指令的分布——如果种子任务偏向某类任务（如分类），生成的指令也会偏向该类。需要确保种子任务覆盖多样类型。
4. **指令格式过滤**：除了 ROUGE-L 过滤，还需要过滤掉格式不合法的指令（如包含特殊字符、过长/过短、不是祈使句等）。论文中有一系列启发式规则。
5. **输入输出生成的一致性**：生成输入和输出时，需要确保输出确实"回答"了输入。可以用模型自评（让模型判断输出是否正确回答了输入）来过滤低质量实例。
6. **生成温度**：指令生成阶段用较高温度（$T \approx 0.7$）以增加多样性；输入输出生成阶段用较低温度（$T \approx 0.3$）以保证质量。
7. **分类任务 vs 生成任务的处理**：分类任务的输出是固定标签集，生成任务的输出是自由文本。Self-Instruct 在生成实例时需要区分这两类，对分类任务确保输出在合法标签集内。
8. **去重的计算成本**：对每条新指令，需要与池中所有已有指令计算 ROUGE-L。当池增长到数万条时，计算成本显著。可以用 MinHash 或 LSH 做近似去重加速。

## 7. 论文背景与动机

**论文**：Wang et al., "Self-Instruct: Aligning Language Models with Self-Generated Instructions", 2022 (ACL 2023 Outstanding Paper).

**时代背景**：2022 年下半年，InstructGPT 和 FLAN 证明了指令微调的有效性，但高质量指令数据极度稀缺。FLAN 用了 1,836 个标注任务（人工整理），InstructGPT 用了约 13,000 条 SFT 数据。对于资源有限的研究者，构建类似规模的数据集几乎不可能。

**核心动机**：
1. **数据民主化**：让任何拥有 API 访问权限的人都能构建指令数据集，降低对齐研究的门槛。
2. **利用模型已有知识**：预训练模型已经见过海量指令式文本，不需要从零教它"什么是指令"，只需激活和引导这种能力。
3. **多样性自动化**：人工编写指令容易陷入思维定势（都写类似的问题），模型生成更容易覆盖长尾多样性。

**后续影响**：
- **Alpaca**（Stanford）：用 Self-Instruct 从 GPT-3.5 生成 52K 数据微调 LLaMA，成本 $500，效果接近 GPT-3.5。
- **Vicuna**：用 ShareGPT 的真实对话数据（也是用户与 ChatGPT 的交互），部分受 Self-Instruct 启发。
- **BELLE**：中文版本的 Self-Instruct。
- **Unnatural Instructions**：改进 Self-Instruct 的生成策略，生成更多样化的指令。

## 8. 工程实践与调参直觉

1. **种子任务的设计**：
   - 数量：100~200 条即可，不需要太多。
   - 覆盖度：确保覆盖分类、生成、翻译、摘要、问答、推理、数学、创意写作等多种任务类型。
   - 质量：每条种子任务应有清晰的指令、输入和标准输出。质量比数量重要——低质量种子会"污染"生成过程。
2. **生成数量与过滤率**：通常过滤率在 40%~60%。如果过滤率太低（<20%），说明 $\tau$ 太低或种子多样性不足；如果太高（>80%），说明生成模型太弱或 $\tau$ 太高。
3. **数据规模**：5 万~10 万条指令数据通常足以微调出一个不错的指令模型。更多数据收益递减。
4. **模型选择**：生成数据用的模型应足够强（如 GPT-3.5/GPT-4 或 LLaMA-2-70B）。用太弱的模型生成的数据质量差，微调效果反而下降。
5. **微调策略**：用标准 SFT 即可，不需要 RLHF。学习率 $2\times 10^{-5}$，3~5 个 epoch，batch size 64~128。
6. **迭代 Self-Instruct**：可以用微调后的模型再次生成数据（第二轮 Self-Instruct），质量可能更高。但要注意防止"模型坍缩"（生成的数据越来越同质化）。
7. **混合真实数据**：如果有少量真实人类标注数据，混合到 Self-Instruct 数据中可以显著提升质量。

## 9. 常见误区与陷阱

1. **"Self-Instruct 生成的数据质量等于人工数据"**——不完全。Self-Instruct 数据在"格式"和"多样性"上接近人工，但在"深度"和"准确性"上可能不足，尤其是需要专业知识的任务（如数学推理、代码生成）。
2. **"种子任务越多越好"**——错误。种子任务的作用是提供 few-shot 示例，太多反而可能限制生成的多样性（模型更倾向于模仿种子模式）。100~200 条精心设计的种子通常优于 1000 条随意的种子。
3. **"ROUGE-L 阈值越高越好"**——错误。$\tau$ 过高会丢弃大量合理指令（因为很多自然语言指令在措辞上相似但语义不同），导致数据量不足。
4. **忽视生成模型的偏差**：如果生成模型本身有偏差（如偏好生成英语指令、偏好生成分类任务），生成的数据集也会有偏差。需要监控任务类型分布。
5. **"Self-Instruct 可以完全替代人工标注"**——夸大。Self-Instruct 适合快速构建原型和降低成本，但对于生产级模型，仍需要人工审核和质量控制。
6. **指令与输入/输出的不一致**：模型可能生成"指令是翻译任务，但输出是摘要"这种不一致数据。需要格式校验。
7. **LCS 计算的效率陷阱**：对长指令（>100 tokens），LCS 的 $O(mn)$ 复杂度可能成为瓶颈。实际中可以先做快速预筛（如 Jaccard 相似度），只对预筛通过的指令计算 ROUGE-L。

## 10. 与其他方法对比

| 方法 | 数据来源 | 成本 | 数据规模 | 质量 | 代表模型 |
| --- | --- | --- | --- | --- | --- |
| 人工标注 | 人类编写 | 极高 | 1~5万 | 高 | InstructGPT |
| Self-Instruct | 模型自生成 | 极低 | 5~10万 | 中 | Alpaca |
| FLAN | 公开数据集整理 | 中 | 1,836任务 | 高 | FLAN-T5 |
| ShareGPT | 用户真实对话 | 低 | 7万+ | 中高 | Vicuna |
| Unnatural Instructions | 改进Self-Instruct | 低 | 24万 | 中 | - |
| Dolly 15K | 员工人工编写 | 中 | 1.5万 | 高 | Dolly |

**Self-Instruct vs FLAN**：FLAN 依赖已有的公开 NLP 数据集（如 MNLI、SQuAD），将其重新格式化为指令形式。Self-Instruct 完全从模型生成，不依赖已有数据集。FLAN 质量更高但覆盖面窄（限于已有 NLP 任务），Self-Instruct 覆盖面广但质量参差。

**Self-Instruct vs Constitutional AI**：CAI 用 AI 反馈生成偏好数据（排序），Self-Instruct 用 AI 生成指令数据（指令-回答对）。两者互补：Self-Instruct 适合 SFT 阶段，CAI 适合 RM/RL 阶段。

**Self-Instruct vs Evol-Instruct**：Evol-Instruct（WizardLM）在 Self-Instruct 基础上引入"进化"机制——通过提示词让指令逐步变得更复杂、更难，从而覆盖更难的任务。

## 11. 扩展阅读

- **Self-Instruct 论文**：Wang et al., "Self-Instruct: Aligning Language Models with Self-Generated Instructions", ACL 2023.
- **Alpaca**：Taori et al., "Stanford Alpaca: An Instruction-following LLaMA Model", 2023.
- **FLAN**：Wei et al., "Finetuned Language Models are Zero-Shot Learners", ICLR 2022.
- **Unnatural Instructions**：Honovich et al., "Unnatural Instructions: Tuning Language Models with (Almost) No Human Labor", ACL 2023.
- **Evol-Instruct**：Xu et al., "WizardLM: Empowering Large Language Models to Follow Complex Instructions", 2023.
- **BELLE**：BELLE: Be Everyone's Large Language model Engine, 中文 Self-Instruct.
- **ROUGE**：Lin, "ROUGE: A Package for Automatic Evaluation of Summaries", ACL 2004.
- **代码参考**：Self-Instruct 官方仓库 `https://github.com/yizhongw/self-instruct`。
