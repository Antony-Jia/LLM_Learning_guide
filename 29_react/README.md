# 29 ReAct

## 1. 这个模块在做什么

`ReAct`（Reasoning and Acting）是一种将大语言模型的**推理**（Reasoning）与**行动**（Acting）交织在一起的智能体框架。它促使模型生成"思考 → 动作 → 观察"（Thought-Action-Observation）的循环链条：

- **Thought（思考）**：模型进行推理，决定下一步该做什么。
- **Action（动作）**：模型输出一个外部工具调用（如搜索、计算器、数据库查询）。
- **Observation（观察）**：外部环境执行动作后返回的结果，被追加到上下文中。

这个循环反复进行，直到模型认为已收集足够信息，输出最终答案。ReAct 打通了"模型内部推理"与"外部世界交互"的闭环，是 LLM Agent 范式的奠基之作。

### 1.1 背景与动机

CoT 让模型在内部进行推理，但模型的知识是静态的、有截止日期的，且无法进行精确计算或获取实时信息。例如：

- "今天北京的天气如何？"——模型不知道"今天"是哪天。
- "123 × 456 等于多少？"——大模型在精确算术上容易出错。
- "苹果公司最新的财报数据？"——模型训练数据中没有最新信息。

ReAct 的动机是：**让模型在推理过程中能够调用外部工具，将外部信息纳入推理链，从而弥补模型知识的不足。**

### 1.2 核心思想

ReAct 将推理和行动视为互补的两种能力：

- **推理（Reasoning）**：帮助模型制定计划、追踪进度、处理错误。
- **行动（Acting）**：让模型与外部环境交互，获取信息、执行操作。

二者交替进行：推理指导行动，行动的观察反馈给推理，形成闭环。

### 1.3 在 Transformer 发展史中的位置

- 2022 年 10 月，Yao 等人发表《ReAct: Synergizing Reasoning and Acting in Language Models》。
- ReAct 是 LLM Agent 浪潮的起点：后续的 AutoGPT、BabyAGI、LangChain、OpenAI Function Calling 都受其启发。
- 在现代大模型中，ReAct 的思想被内化为"工具调用"（tool use / function calling）能力，模型被训练为能直接输出结构化的工具调用格式。

## 2. 所需数学知识

| 数学知识 | 用途 |
| --- | --- |
| 外部状态转移 | 模型决策动作后，环境返回新状态，改变后续生成的条件概率分布 |
| 条件概率与上下文增长 | 每次观察 $o_t$ 被追加到上下文，改变后续 token 的条件概率 |
| 马尔可夫决策过程 (MDP) | ReAct 循环可形式化为 MDP：状态→动作→奖励→新状态 |
| 自回归生成与外部注入 | 生成过程中插入外部 token（观察），而非由模型自身生成 |
| 序列拼接与注意力 | 观察 token 与推理 token 拼接后统一参与 attention 计算 |

### 2.1 马尔可夫决策过程视角

ReAct 可形式化为一个 MDP $(\mathcal{S}, \mathcal{A}, T, R)$：

- **状态** $\mathcal{S}$：当前上下文（问题 + 历史思考 + 历史动作 + 历史观察）。
- **动作** $\mathcal{A}$：模型可选择的工具调用（Search、Calculate、Lookup、Finish 等）。
- **转移** $T(s' \mid s, a)$：执行动作 $a$ 后，环境返回观察 $o$，新状态 $s' = s \oplus a \oplus o$。
- **奖励** $R$：最终答案的正确性（在训练场景中）。

与标准 MDP 的区别：ReAct 的"策略"是 LLM 的条件概率分布，而非显式训练的策略网络。

### 2.2 条件概率与外部注入

标准自回归生成中，每个 token 都由模型输出。ReAct 中，观察 token $o_t$ 是**外部注入**的——不由模型生成，而由环境返回。这打破了纯自回归的框架，但数学上仍可用条件概率描述：

$$P(\text{thought}_{t+1}, a_{t+1} \mid x, \text{thought}_{1:t}, a_{1:t}, o_{1:t})$$

其中 $o_{1:t}$ 是外部注入的，不是从模型分布中采样的。

## 3. 核心公式

### 3.1 标准 ReAct 生成

在 ReAct 中，第 $t$ 步的思考和动作由模型根据全部历史生成：

$$\boxed{a_t, \text{thought}_t \sim P_{\text{LLM}}\left(\cdot \mid x, \text{thought}_{1:t-1}, a_{1:t-1}, o_{1:t-1}\right)}$$

其中：
- $x$ 是用户问题。
- $\text{thought}_{1:t-1}$ 是历史思考序列。
- $a_{1:t-1}$ 是历史动作序列。
- $o_{1:t-1}$ 是历史观察序列。

### 3.2 环境反馈

动作 $a_t$ 执行后，环境返回观察：

$$o_t = \text{Environment}(a_t)$$

### 3.3 上下文增长

下一次生成的输入是当前上下文追加动作和观察：

$$\text{Input}_{t+1} = \text{Input}_t \parallel a_t \parallel o_t$$

其中 $\parallel$ 表示序列拼接。

### 3.4 完整 ReAct 轨迹的概率

一条完整的 ReAct 轨迹 $(\text{thought}_1, a_1, o_1, \dots, \text{thought}_T, a_T, o_T, \text{answer})$ 的概率为：

$$P = \prod_{t=1}^{T} P_{\text{LLM}}(\text{thought}_t, a_t \mid x, h_{<t}) \times P_{\text{LLM}}(\text{answer} \mid x, h_{1:T})$$

其中 $h_{<t} = (\text{thought}_{1:t-1}, a_{1:t-1}, o_{1:t-1})$ 是历史，且 $o_t$ 由环境决定（非模型分布）。

### 3.5 ReAct vs CoT 的概率对比

CoT 的生成完全在模型内部：

$$P_{\text{CoT}}(Y \mid X) = \prod_i P(r_i \mid X, r_{<i}) \cdot P(Y \mid X, R)$$

ReAct 引入了外部观察 $o_t$，使得后续推理可以基于**真实世界信息**：

$$P_{\text{ReAct}}(Y \mid X) = \prod_t P(\text{thought}_t, a_t \mid X, h_{<t}) \cdot P(Y \mid X, h_{1:T})$$

关键区别：$h_{<t}$ 中包含了外部观察 $o_{1:t-1}$，这些信息可能不在模型训练数据中。ReAct 通过工具调用扩展了模型的知识边界。

## 4. 小例子

### 4.1 天气查询

**问题**：`中国现在的天气温度怎么样？`

**ReAct 轨迹**：

```
Thought 1: 我不知道现在的日期和天气，需要使用搜索工具查询。
Action 1: Search[中国今天天气]
Observation 1: 北京今天晴转多云，气温26度；上海多云，气温28度。
Thought 2: 搜索结果给出了北京和上海的天气。用户问"中国"，我以首都北京为代表。
Action 2: Finish[中国北京现在的天气温度是26度，晴转多云。]
```

### 4.2 多步推理+计算

**问题**：`苹果公司2023年营收是多少？比2022年增长百分之几？`

```
Thought 1: 我需要查询苹果公司2023和2022年的营收数据。
Action 1: Search[Apple 2023 revenue]
Observation 1: Apple's total revenue for fiscal year 2023 was $383.3 billion.
Thought 2: 得到2023年营收3833亿美元。现在需要2022年的数据。
Action 2: Search[Apple 2022 revenue]
Observation 2: Apple's total revenue for fiscal year 2022 was $394.3 billion.
Thought 3: 2023年3833亿，2022年3943亿。计算增长率：(383.3 - 394.3) / 394.3 × 100%。
Action 3: Calculate[(383.3 - 394.3) / 394.3 * 100]
Observation 3: -2.79
Thought 4: 增长率为 -2.79%，即下降了约2.79%。
Action 4: Finish[苹果2023年营收3833亿美元，比2022年的3943亿美元下降约2.79%。]
```

### 4.3 手算条件概率变化

假设简化场景，观察前模型对答案的概率分布：

| 答案 | $P(\cdot \mid X)$（无观察） | $P(\cdot \mid X, o_1)$（有观察） |
| --- | --- | --- |
| "26度" | 0.15 | 0.80 |
| "28度" | 0.10 | 0.15 |
| "不知道" | 0.60 | 0.01 |
| 其他 | 0.15 | 0.04 |

观察 $o_1$ = "北京26度" 将 "26度" 的概率从 0.15 拉到 0.80。这正是 ReAct 的威力——外部信息直接重塑了答案的条件概率分布。

## 5. PyTorch 实现要点

ReAct 是推理工作流逻辑，核心是"生成 → 拦截动作 → 执行工具 → 注入观察 → 继续生成"的循环。

```python
import torch
import re
from typing import Dict, Callable

class ReActAgent:
    def __init__(self, model, tokenizer, tools: Dict[str, Callable], 
                 max_steps=10, max_new_tokens=200):
        """
        tools: 工具名到执行函数的映射，如 {"Search": search_api, "Calculate": calc}
        """
        self.model = model
        self.tokenizer = tokenizer
        self.tools = tools
        self.max_steps = max_steps
        self.max_new_tokens = max_new_tokens

    def format_prompt(self, question, history=""):
        """构造 ReAct few-shot prompt"""
        prompt = f"""You are a helpful assistant. Use the following format:

Question: [the question]
Thought 1: [your reasoning]
Action 1: [tool_name[input]]
Observation 1: [tool output]
...
Thought N: [your reasoning]
Action N: Finish[final answer]

Available tools: {list(self.tools.keys())}

Question: {question}
{history}"""
        return prompt

    def parse_action(self, text):
        """从生成文本中解析出 Action 调用"""
        # 匹配 Action: ToolName[Input]
        match = re.search(r'Action \d+:\s*(\w+)\[([^\]]+)\]', text)
        if match:
            tool_name = match.group(1)
            tool_input = match.group(2)
            return tool_name, tool_input
        return None, None

    def execute_tool(self, tool_name, tool_input):
        """执行工具调用，返回观察结果"""
        if tool_name == "Finish":
            return tool_input  # 最终答案
        if tool_name in self.tools:
            return self.tools[tool_name](tool_input)
        return f"Error: Unknown tool '{tool_name}'"

    def generate_until_action(self, prompt):
        """
        自回归生成，直到遇到 'Action N:' 或 'Finish[' 时停止。
        关键：生成过程中检测 Action 关键字，触发工具调用。
        """
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.model.device)
        generated = ""
        
        with torch.no_grad():
            for _ in range(self.max_new_tokens):
                outputs = self.model(input_ids)
                next_token_logits = outputs.logits[:, -1, :]
                next_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                
                if next_token_id.item() == self.tokenizer.eos_token_id:
                    break
                
                input_ids = torch.cat([input_ids, next_token_id], dim=-1)
                generated = self.tokenizer.decode(input_ids[0], skip_special_tokens=True)
                
                # 检测是否生成了完整的 Action 行
                if re.search(r'Action \d+:\s*\w+\[[^\]]+\]', generated):
                    break  # 停止生成，执行工具
        
        return generated

    def run(self, question):
        """ReAct 主循环"""
        history = ""
        
        for step in range(self.max_steps):
            prompt = self.format_prompt(question, history)
            
            # 1. 生成 Thought + Action
            output = self.generate_until_action(prompt)
            
            # 2. 解析 Action
            tool_name, tool_input = self.parse_action(output)
            
            if tool_name is None:
                # 没有解析到 Action，直接返回
                return output
            
            # 3. 执行工具，获取 Observation
            observation = self.execute_tool(tool_name, tool_input)
            
            if tool_name == "Finish":
                return observation  # 返回最终答案
            
            # 4. 将 Thought + Action + Observation 追加到历史
            history = output + f"\nObservation {step+1}: {observation}\n"
        
        return "Reached max steps without finishing."
```

### 5.1 代码逐行解释

1. `format_prompt`：构造 ReAct 格式的 few-shot prompt，明确 `Thought/Action/Observation` 的结构。
2. `parse_action`：用正则表达式从生成文本中提取 `ToolName[Input]` 格式的工具调用。
3. `generate_until_action`：**核心**——自回归生成过程中实时检测 `Action` 关键字，一旦检测到完整 Action 行就停止生成。这是 ReAct 的"动作拦截"机制。
4. `execute_tool`：调用对应的 Python 函数执行工具，返回观察结果。
5. `run`：主循环——生成→解析→执行→注入观察→继续生成，直到 `Finish` 或达到最大步数。

## 6. 看代码时重点关注什么

- **动作拦截机制**：当模型输出 `Action:` 关键字时，推理引擎必须**立即挂起生成**，执行外部工具，然后将观察结果作为新 token 注入上下文，再恢复生成。这是 ReAct 与纯 CoT 的根本区别。
- **上下文拼接**：观察 token 是外部注入的，不是模型生成的。在实现中，`history = output + observation` 将外部信息追加到上下文，下次生成时模型通过 attention 利用这些信息。
- **错误处理**：工具调用可能失败（网络超时、工具不存在等）。需要将错误信息作为 Observation 返回，让模型自行处理错误。
- **上下文长度管理**：ReAct 的多轮交互会快速消耗上下文窗口。长对话需要截断历史或使用摘要。
- **Finish 动作**：模型通过 `Finish[answer]` 表示任务完成。需要正确解析并终止循环。
- **工具描述的清晰度**：prompt 中对可用工具的描述越清晰，模型越能正确选择和调用工具。

## 7. 论文背景与动机

### 7.1 论文信息

- **标题**：*ReAct: Synergizing Reasoning and Acting in Language Models*
- **作者**：Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, Yuan Cao（Princeton & Google）
- **时间**：2022 年 10 月（ICLR 2023）

### 7.2 时代背景

2022 年，CoT 已证明推理能力，但模型是"闭门造车"——无法获取外部信息。同时，基于 LLM 的工具调用研究（如 WebGPT、Toolformer）开始出现。ReAct 的贡献在于将"推理"和"行动"统一到一个框架中，证明二者协同效果优于单独使用。

### 7.3 关键发现

- **推理+行动协同**：ReAct（推理+行动）优于纯推理（CoT）和纯行动（无思考的工具调用）。
- **减少幻觉**：外部观察为推理提供事实基础，显著减少模型编造信息。
- **可解释性**：Thought 步骤让模型的决策过程可追溯、可调试。

## 8. 工程实践与调参直觉

### 8.1 工具设计原则

| 原则 | 说明 |
| --- | --- |
| 工具名称清晰 | `Search`、`Calculate`、`Lookup` 比 `tool1`、`tool2` 好 |
| 输入格式简单 | `Search[query]` 比 JSON 格式更容易被模型正确生成 |
| 返回信息精炼 | 观察结果过长会浪费上下文窗口 |
| 错误信息有用 | 返回 "City not found" 比 "Error 404" 更利于模型推理 |

### 8.2 Few-shot 示例设计

- 提供 2-3 个覆盖不同工具的示例。
- 示例中展示"遇到错误如何处理"（如搜索无结果后换关键词重试）。
- 示例的 Thought 应展示清晰的推理过程，而非直接跳到 Action。

### 8.3 最大步数控制

- 简单任务：`max_steps=3`。
- 复杂任务（多跳推理）：`max_steps=5~10`。
- 设置上限防止无限循环（模型反复调用同一工具）。

## 9. 常见误区与陷阱

### 9.1 "ReAct 就是工具调用"

**不完全**。ReAct 的核心是 Thought-Action-Observation 的**循环**，强调推理与行动的交织。简单的函数调用（如 OpenAI Function Calling）不包含显式的 Thought 步骤，更接近"纯行动"模式。

### 9.2 "观察结果越长越好"

**错误**。过长的观察结果消耗上下文窗口，且可能包含无关信息干扰推理。应精炼工具返回内容。

### 9.3 "模型一定能正确解析工具格式"

**不一定**。小模型可能生成格式错误的 Action（如 `Action: search weather` 而非 `Action: Search[weather]`）。需要健壮的解析和错误恢复机制。

### 9.4 忽略循环依赖

模型可能陷入"搜索→不满意→再搜索同样的词"的死循环。需要检测重复动作并强制终止或提示模型换策略。

## 10. 与其他方法对比

| 方法 | 推理 | 工具调用 | 外部信息 | 可解释性 | 典型场景 |
| --- | --- | --- | --- | --- | --- |
| 直接回答 | 无 | 无 | 无 | 低 | 简单问答 |
| CoT | 有 | 无 | 无 | 中 | 多步推理 |
| ReAct | 有 | 有 | 有 | 高 | 需要外部信息的推理 |
| Toolformer | 隐式 | 有 | 有 | 中 | 工具调用（训练内化） |
| Function Calling | 无显式 | 有 | 有 | 低 | 结构化工具调用 |
| AutoGPT | 有 | 有 | 有 | 中 | 自主任务执行 |

### 10.1 ReAct vs CoT

CoT 完全在模型内部推理，无法获取外部信息；ReAct 在推理过程中插入工具调用，将外部观察纳入上下文。ReAct 适合需要实时信息或精确计算的任务，CoT 适合纯知识推理。

### 10.2 ReAct vs Toolformer

Toolformer 在训练阶段就让模型学会何时、如何调用工具，工具调用能力被内化到模型参数中；ReAct 通过 prompt 引导工具调用，不需要训练但依赖模型的指令遵循能力。

### 10.3 ReAct vs Function Calling

现代 Function Calling（如 OpenAI 的工具调用接口）将工具调用结构化为 JSON 输出，更可靠但不包含显式推理步骤。ReAct 的 Thought 步骤提供了更好的可解释性。

## 11. 扩展阅读

- **原始论文**：Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models", ICLR 2023
- **Toolformer**：Schick et al., "Toolformer: Language Models Can Teach Themselves to Use Tools", NeurIPS 2023
- **WebGPT**：Nakano et al., "WebGPT: Browser-assisted question-answering with human feedback", 2021
- **AutoGPT**：Significant Gravitas, "AutoGPT", 2023（开源项目）
- **LangChain**：https://langchain.com（ReAct 的工程化实现）
- **Agent 综述**："A Survey on Large Language Model based Autonomous Agents", 2023
