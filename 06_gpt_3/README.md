# 06 GPT-3 (In-Context Learning)

## 1. 这个模块在做什么

GPT-3 是 OpenAI 在 2020 年发布的**1750 亿参数**自回归语言模型，它是当时最大的语言模型，也是 Scaling Laws 的首次大规模工程验证。GPT-3 最重大的发现不是"更大更好"（这在 GPT-2 已有迹象），而是一个全新的能力：**上下文学习（In-Context Learning, ICL）**——模型无需任何参数更新或微调，仅通过在输入提示中提供几个示例（few-shot exemplars），就能学会执行新任务。

这一发现彻底改变了人机交互范式：从"为每个任务微调一个模型"变为"用一个模型 + 不同 prompt 完成所有任务"，直接催生了后来的 Prompt Engineering、Chain-of-Thought、ChatGPT 等整个生态。

### 1.1 要解决的核心问题

GPT-2 证明了零样本（zero-shot）可行，但效果有限——很多任务零样本表现远低于微调模型。GPT-3 想回答：

> **能否不微调，仅靠在 prompt 中给几个例子，就让大模型达到接近微调的效果？**

答案是肯定的。GPT-3 发现，当模型足够大（数十亿到千亿参数），在 prompt 中提供 1~几十个任务示例，模型能"理解"任务模式并泛化到新输入。这被称为 **few-shot in-context learning**。

### 1.2 核心思想：In-Context Learning

GPT-3 定义了三种任务适应模式（按 prompt 中示例数量递增）：

1. **Zero-shot**：prompt 只含任务描述，无示例。如"Translate English to French: cheese =>"。
2. **One-shot**：prompt 含 1 个示例。如"Translate English to French: sea => mer; cheese =>"。
3. **Few-shot**：prompt 含多个示例（通常 10~100）。示例越多效果越好，但受上下文长度限制。

关键：**所有这些模式都不更新模型参数**。模型权重完全冻结，任务知识"激活"于前向传播中的注意力机制。

### 1.3 在 Transformer 发展史中的位置

- **GPT-1（2018）**：预训练 + 微调。
- **GPT-2（2019）**：零样本，规模带来初步泛化。
- **Scaling Laws（2020.01）**：理论上预测规模带来性能。
- **GPT-3（2020.05）**：175B 参数，验证 Scaling Laws，发现上下文学习。
- **InstructGPT/ChatGPT（2022）**：用 RLHF 对齐，让 ICL 更可控。
- **CoT/Agent（2022+）**：基于 ICL 发展出思维链、工具调用等。

GPT-3 是"规模带来质变"的标志性证据，上下文学习是现代 LLM 使用的基石。

### 1.4 GPT-3 的规模细节

| 配置 | 值 |
| --- | --- |
| 参数量 | 175B |
| 层数 | 96 |
| $d_{\text{model}}$ | 12288 |
| 注意力头数 | 96 |
| 上下文长度 | 2048 |
| 训练数据 | ~570GB（Common Crawl + WebText2 + Books + Wikipedia） |
| 训练 tokens | ~300B（按 Chinchilla 标准训练不足） |
| 训练算力 | ~3.14 × 10^23 FLOPs |

GPT-3 的架构基本沿用 GPT-2（Pre-LN Decoder + 因果掩码），主要变化是**稠密注意力改为稀疏注意力**（部分层用交替稀疏模式）以处理更长上下文。

## 2. 所需数学知识

| 数学知识 | 在本文中的作用 |
| --- | --- |
| 条件概率与贝叶斯直觉 | 理解 ICL 如何通过前文示例"激活"任务相关的条件分布 |
| 自回归分解 | GPT-3 仍是自回归模型，ICL 是在条件概率中注入任务信号 |
| 联想记忆（Associative Memory） | 注意力机制类比联想记忆，用示例"检索"任务模式 |
| 梯度下降 vs 前向推断 | 理解 ICL 与微调的本质区别：ICL 是"前向推断中隐式学习" |
| 涌现现象（Emergence） | 理解为什么 ICL 只在大模型上显著出现 |
| 期望与方差（规模效应） | 理解模型规模如何影响 ICL 的稳定性和准确率 |

### 2.1 条件概率视角

GPT-3 本质仍是自回归模型，预测：

$$P(y \mid \text{prompt}) = \prod_t P(y_t \mid \text{prompt}, y_{<t})$$

ICL 的"魔法"在于：当 prompt 包含示例 $C = \{(x_1,y_1),\dots,(x_k,y_k)\}$ 时，条件分布 $P(y \mid C, x^*)$ 被"塑造"成任务所需的分布。模型在**不更新参数**的情况下，通过注意力机制将示例信息融入对 $x^*$ 的表示。

### 2.2 联想记忆类比

注意力机制 $\text{Attn}(Q, K, V)$ 可视为一种**软性联想记忆**：$K$ 是"键"（示例输入），$V$ 是"值"（示例输出），$Q$ 是查询（当前输入）。当查询 $x^*$ 与某个示例 $x_i$ 相似时，注意力权重高，对应的 $y_i$ 被"检索"并影响输出。这是 ICL 的机制之一。

### 2.3 ICL vs 微调的数学区别

- **微调**：更新参数 $\theta \to \theta'$，使 $P_{\theta'}(y \mid x)$ 适配任务。改变的是模型本身。
- **ICL**：参数 $\theta$ 不变，但条件概率 $P_\theta(y \mid C, x^*)$ 因 $C$ 不同而不同。改变的是"输入上下文"。

数学上，ICL 可视为模型在**前向传播中隐式地"学习"了一个任务函数**。有研究（如 Von Oswald et al. 2022）指出，Transformer 的前向传播在数学上等价于一步梯度下降——即 ICL 是"前向中的隐式梯度下降"。

## 3. 核心公式

### 3.1 Few-shot 推理的目标

给定示例集 $C = \{(x_1, y_1), \dots, (x_k, y_k)\}$ 和查询 $x^*$，模型输出：

$$y^* = \arg\max_{y} P(y \mid C, x^*) = \arg\max_{y} \prod_{t=1}^{T} P\left(w_t \mid C, x^*, w_{<t}\right)$$

其中 $y = (w_1, \dots, w_T)$ 是候选输出序列。这是标准自回归生成，只是条件中多了示例 $C$。

### 3.2 Prompt 的序列化

将 $C$ 和 $x^*$ 拼接成单一文本序列：

$$\text{prompt} = x_1 \oplus y_1 \oplus x_2 \oplus y_2 \oplus \dots \oplus x_k \oplus y_k \oplus x^*$$

其中 $\oplus$ 表示文本拼接（含分隔符）。模型对 prompt 做自回归续写，生成 $y^*$。

### 3.3 注意力机制如何实现 ICL

在最后一层，查询位置（$x^*$）的注意力输出：

$$h_{x^*}^{(L)} = \sum_{j} \alpha_{x^*, j} \cdot h_j^{(L-1)}$$

其中 $\alpha_{x^*, j}$ 是 $x^*$ 对位置 $j$ 的注意力权重。当 $j$ 对应某个示例 $(x_i, y_i)$ 且 $x_i$ 与 $x^*$ 相似时，$\alpha$ 较大，$y_i$ 的信息被"检索"到 $h_{x^*}^{(L)}$，进而影响输出分布。

### 3.4 涌现能力的数学描述

ICL 能力随模型规模 $N$ 的增长并非平滑，而是存在"门槛"。设任务准确率 $A(N)$：

$$A(N) \approx \begin{cases} \text{随机水平} & N < N_c \\ \text{快速上升} & N \geq N_c \end{cases}$$

其中 $N_c$ 是任务相关的临界规模。Wei et al. 2022 发现，算术、推理等任务在 $N \sim 10^{10}$~$10^{11}$ 时突然出现。这与 Scaling Laws 的平滑 Loss 下降不同——Loss 平滑下降，但**能力**可能涌现。

### 3.5 ICL 的规模效应经验公式

GPT-3 论文观察到，few-shot 性能随模型规模近似幂律提升：

$$\text{Accuracy}(N) \propto N^{\beta}$$

其中 $\beta$ 依赖任务。部分任务（如翻译）平滑提升，部分任务（如算术）呈涌现式跳跃。

## 4. 小例子

### 4.1 Few-shot 颜色推理

Prompt：
```text
苹果 -> 红色
香蕉 -> 黄色
草莓 -> 红色
西瓜 -> 
```

模型读取后，注意力头将"西瓜"与历史示例关联：

1. "西瓜"的 Query 与"苹果"、"草莓"的 Key 相似（都是水果），注意力权重高。
2. 对应 Value（"红色"）的信息被聚合到"西瓜"的表示。
3. 但"西瓜"也与"香蕉"有一定相似度，"黄色"也被部分激活。
4. 预训练知识中"西瓜"是绿色，加上示例中"水果→颜色"的模式，模型最终输出"绿色"。

### 4.2 条件概率手算

假设词表中"绿色"、"红色"、"黄色"的 logit 受 ICL 影响如下：

| 词 | 基础 logit | ICL 加成 | 总 logit | 概率 |
| --- | --- | --- | --- | --- |
| 绿色 | 3.0 | +2.5（预训练知识） | 5.5 | 0.78 |
| 红色 | 1.0 | +1.5（示例中"红色"多） | 2.5 | 0.04 |
| 黄色 | 0.5 | +0.8（"香蕉"示例） | 1.3 | 0.01 |

Softmax 后"绿色"概率最高（0.78），模型输出"绿色"。ICL 的加成体现在示例激活了"水果→颜色"的任务模式，而具体颜色由预训练知识决定。

### 4.3 Zero-shot vs Few-shot 对比

任务：情感分类

**Zero-shot**：
```text
Please classify the sentiment: "This movie is great" => 
```
模型可能输出"good"而非"positive"（标签格式不确定）。

**Few-shot**：
```text
"This is terrible" => negative
"I love it" => positive
"This movie is great" => 
```
模型看到"positive/negative"标签格式，输出"positive"。Few-shot 通过示例**规范了输出格式**，这是其优于 zero-shot 的关键之一。

## 5. PyTorch 实现要点

ICL 不改变模型结构，关键在于 prompt 构造和生成控制。

### 5.1 Few-shot Prompt 构造

```python
def get_few_shot_prompt(exemplars, query, input_key='input', output_key='output'):
    """构造 few-shot prompt"""
    prompt = ""
    for ex in exemplars:
        prompt += f"{ex[input_key]} -> {ex[output_key]}\n"
    prompt += f"{query} ->"
    return prompt

# 示例
exemplars = [
    {'input': '苹果', 'output': '红色'},
    {'input': '香蕉', 'output': '黄色'},
    {'input': '草莓', 'output': '红色'},
]
query = '西瓜'
prompt = get_few_shot_prompt(exemplars, query)
print(prompt)
# 苹果 -> 红色
# 香蕉 -> 黄色
# 草莓 -> 红色
# 西瓜 ->
```

### 5.2 冻结参数的推理

```python
import torch

def inference(model, prompt_ids, max_new_tokens=10):
    """ICL 推理：参数完全冻结"""
    model.eval()
    # 关键：不计算梯度，参数不更新
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(prompt_ids)  # [1, L, vocab_size]
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            prompt_ids = torch.cat([prompt_ids, next_token], dim=1)
    return prompt_ids

# 所有参数 requires_grad=False
for param in model.parameters():
    param.requires_grad = False
```

### 5.3 用 HuggingFace 实现 GPT-3 式 ICL

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

# 用开源大模型模拟 GPT-3 的 ICL
tokenizer = AutoTokenizer.from_pretrained("bigscience/bloom-560m")
model = AutoModelForCausalLM.from_pretrained("bigscience/bloom-560m")

prompt = """苹果 -> 红色
香蕉 -> 黄色
草莓 -> 红色
西瓜 ->"""

inputs = tokenizer(prompt, return_tensors="pt")
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=3, do_sample=False)
print(tokenizer.decode(outputs[0]))
# ...西瓜 -> 绿色
```

### 5.4 批量 few-shot 评估

```python
def evaluate_few_shot(model, tokenizer, task_examples, test_inputs):
    """批量评估 few-shot 性能"""
    results = []
    for query in test_inputs:
        prompt = get_few_shot_prompt(task_examples, query)
        inputs = tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=5, do_sample=False)
        pred = tokenizer.decode(out[0][inputs['input_ids'].shape[1]:])
        results.append(pred.strip())
    return results
```

## 6. 看代码时重点关注什么

1. **参数完全冻结**：`requires_grad=False` + `torch.no_grad()`，ICL 不更新任何参数。如果看到梯度更新，那就不是 ICL 而是微调。
2. **Prompt 格式一致性**：示例和查询的格式必须一致（如都用"X -> Y"），否则模型可能无法识别任务模式。
3. **上下文长度限制**：GPT-3 上下文 2048 tokens，示例 + 查询不能超此长度。示例越多，留给生成的空间越少。
4. **示例顺序敏感**：ICL 对示例顺序敏感（"recency bias"），靠近查询的示例影响更大。调换顺序可能改变结果。
5. **生成参数**：ICL 评估通常用 greedy（`do_sample=False`）保证可复现；创意任务用 sampling。
6. **停止条件**：生成需在合适位置停止（如遇到换行符或 EOS），否则模型可能继续生成多余内容。
7. **注意力掩码**：ICL 仍是因果掩码，示例和查询都在同一序列中，模型对示例的"学习"发生在前向传播的注意力计算中。

## 7. 论文背景与动机

- **论文**：Brown et al., "Language Models are Few-Shot Learners", NeurIPS 2020（arXiv:2005.14165）
- **时代背景**：GPT-2 零样本效果有限，Scaling Laws 预测规模带来性能。OpenAI 想验证：足够大的模型能否通过 few-shot 达到实用水平。
- **动机**：验证 Scaling Laws 的外推预测，同时探索规模带来的新能力（ICL）。
- **规模决策**：基于 Kaplan Scaling Laws，选择 175B 参数 + 300B tokens（按当时认知是计算最优，后被 Chinchilla 修正）。
- **关键发现**：
  - Few-shot 性能随规模显著提升，远超 zero-shot。
  - 在翻译、QA、推理等任务上接近或超过微调模型。
  - ICL 是"涌现"能力，小模型上不明显。
- **影响**：确立了"大模型 + prompt"范式，催生 Prompt Engineering、CoT、In-Context Learning 理论研究。

## 8. 工程实践与调参直觉

- **示例数量**：通常 3~10 个示例即可显著提升效果。更多示例边际收益递减且受上下文长度限制。
- **示例选择**：与查询相似的示例效果更好（"retrieval-augmented ICL"）。随机选示例可能引入噪声。
- **示例多样性**：示例应覆盖任务的不同子类型，避免模型过拟合到单一模式。
- **Prompt 格式**：清晰的分隔符（如"###"、"->"）帮助模型识别任务结构。GPT-3 用自然语言格式，InstructGPT 后用"Human/Assistant"格式。
- **温度参数**：分类任务用 temperature=0（greedy）；生成任务用 0.7~1.0。
- **规模选择**：简单任务（如情感分类）10B 参数即可；复杂任务（如推理）需 70B+；极难任务（如数学）需 175B+ 或 CoT。
- **ICL 的成本**：每次推理都要处理完整 prompt（含示例），长 prompt 推理成本高。KV-cache 可缓解。

## 9. 常见误区与陷阱

1. **"ICL 是微调"**：错。ICL 不更新参数，是前向推断中的隐式学习。微调改变模型权重，ICL 改变输入上下文。
2. **"示例越多一定越好"**：不一定。超过一定数量后边际收益递减，且可能超出上下文长度。此外，低质量示例会降低性能。
3. **"ICL 在小模型上也工作"**：ICL 在小模型上很弱，是涌现能力。GPT-3 论文显示 1B 以下模型 few-shot 提升有限。
4. **"示例顺序无所谓"**：错。ICL 对顺序敏感，靠近查询的示例影响更大（recency bias）。
5. **"ICL 等于记忆"**：不完全。ICL 能泛化到训练中未见过的任务（如新造的映射规则），说明不仅是记忆，但机制仍不完全清楚。
6. **"GPT-3 是计算最优训练"**：按 Chinchilla 标准，GPT-3 严重训练不足（175B 应训 3.5T tokens，实际只 300B）。GPT-3 的成功部分因"大模型 + 少数据"在固定推理预算下仍优于"小模型 + 多数据"。
7. **"Few-shot 总是优于 zero-shot"**：多数情况是，但简单任务或模型已"知道"格式时，zero-shot 可能足够，few-shot 反而引入噪声。

## 10. 与其他方法对比

| 维度 | Zero-shot | Few-shot (ICL) | Fine-tuning | RLHF |
| --- | --- | --- | --- | --- |
| 参数更新 | 否 | 否 | 是 | 是 |
| 需要标注数据 | 否 | 少量示例 | 大量 | 偏好数据 |
| 任务适应速度 | 即时 | 即时 | 需训练 | 需训练 |
| 效果 | 基础 | 接近微调 | 最强（特定任务） | 对齐人类偏好 |
| 成本 | 低 | 中（长 prompt） | 高（训练） | 极高 |
| 灵活性 | 高 | 高 | 低（每任务一模型） | 中 |

**ICL vs Fine-tuning**：ICL 灵活、无需训练，但效果上限略低于微调；微调效果最强但每任务需训练。现代趋势是"大模型 ICL + 少量指令微调"兼顾两者。

**ICL vs Retrieval-Augmented Generation (RAG)**：RAG 从外部知识库检索文档注入 prompt，ICL 用任务示例注入 prompt。两者可结合：检索相关示例做 ICL（retrieval-augmented ICL）。

**ICL vs Chain-of-Thought (CoT)**：CoT 是 ICL 的特殊形式，示例中包含推理步骤，引导模型"逐步思考"。CoT 在推理类任务上显著提升 ICL 效果。

## 11. 扩展阅读

- **GPT-3 论文**：Brown et al., "Language Models are Few-Shot Learners", NeurIPS 2020, arXiv:2005.14165
- **涌现能力**：Wei et al., "Emergent Abilities of Large Language Models", TMLR 2022
- **ICL 理论**：Von Oswald et al., "Transformers learn in-context by gradient descent", ICML 2023
- **ICL 机制分析**：Olsson et al., "In-context Learning and Induction Heads", Anthropic 2022
- **Chain-of-Thought**：Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models", NeurIPS 2022
- **InstructGPT/RLHF**：Ouyang et al., "Training language models to follow instructions with human feedback", NeurIPS 2022
- **可视化**：Jay Alammar, "How GPT3 Works - Visualizations and Animations"
- **开源替代**：BLOOM、OPT、Llama 系列提供 GPT-3 级别能力的开源模型，可复现 ICL 实验
