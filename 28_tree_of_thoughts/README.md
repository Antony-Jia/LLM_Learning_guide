# 28 Tree of Thoughts

## 1. 这个模块在做什么

`思维树`（Tree of Thoughts, ToT）是思维链（CoT）的树状泛化。CoT 是一条线性的推理链——从问题出发，一步步推到答案，中间没有分支也没有回溯。但现实中的复杂问题（如 24 点游戏、填字游戏、创意写作规划）往往需要在多个可能方向上探索、评估、剪枝和回溯。ToT 将大语言模型的推理过程建模为一棵**搜索树**：

- **节点（Thought）**：一个中间思维块，是一段连贯的推理片段（如 "13 - 9 = 4"）。
- **边**：从一个思维状态到下一个思维状态的转移（由模型生成 $K$ 个候选下一步）。
- **评估器**：模型自身充当评价器，对当前路径的可行性打分。
- **搜索算法**：使用 DFS（深度优先）或 BFS（广度优先）在树上搜索，支持回溯和剪枝。

### 1.1 背景与动机

CoT 的局限在于它是"一条路走到黑"：如果某一步推理出错，后续所有步骤都建立在错误基础上，无法纠正。ToT 的动机是：

1. **多路径探索**：在每一步生成多个候选思维，不把鸡蛋放在一个篮子里。
2. **状态评估**：让模型评估当前路径是否值得继续，及早发现死胡同。
3. **回溯能力**：当一条路径被判定为不可行时，回退到上一层尝试其他分支。

### 1.2 核心思想

ToT 将推理过程抽象为四个关键操作的循环：

| 操作 | 含义 |
| --- | --- |
| **Thought Decomposition** | 将推理过程分解为离散的思维步骤 |
| **Thought Generation** | 从当前状态生成 $K$ 个候选下一步思维 |
| **State Evaluation** | 评估当前状态的价值（数值打分或排序） |
| **Search Algorithm** | 用 DFS/BFS 在思维树上搜索，结合评估进行剪枝和回溯 |

### 1.3 在 Transformer 发展史中的位置

- 2023 年 5 月，Yao 等人发表《Tree of Thoughts: Deliberate Problem Solving with Large Language Models》，将经典 AI 搜索算法（DFS/BFS/A*）重新引入 LLM 推理框架。
- ToT 是 CoT → Self-Consistency → 搜索增强推理的自然演进：CoT 是单条路径，Self-Consistency 是多条独立路径投票，ToT 则是路径间有结构关系的树搜索。
- 后续工作如 Graph of Thoughts（GoT）进一步将树推广为图，允许思维节点之间的合并与循环。

## 2. 所需数学知识

| 数学知识 | 用途 |
| --- | --- |
| 树搜索算法 (DFS/BFS) | 在中间状态节点的生成树上遍历搜索最佳推导链路 |
| 启发式搜索 | 利用模型自身评估状态价值，作为搜索的启发函数 |
| 状态空间搜索 | 将推理建模为状态空间中的路径寻找问题 |
| 剪枝 (Pruning) | 当状态评估得分低于阈值时截断搜索分支，节省计算 |
| 采样与多样性 | 从模型中采样 $K$ 个候选思维时需要温度控制保证多样性 |
| 贝叶斯评分模型 | 将模型对状态的评估视为后验概率估计 |

### 2.1 状态空间搜索详解

将推理过程形式化为状态空间搜索：

- **状态空间** $\mathcal{S}$：所有可能的中间推理状态（思维序列）的集合。
- **初始状态** $s_0$：空推理链，只有问题 $X$。
- **目标状态** $s^* \in \mathcal{S}$：包含最终答案的状态。
- **转移函数** $T(s) = \{s_1, \dots, s_K\}$：从状态 $s$ 生成 $K$ 个后继状态（由 LLM 生成）。
- **评估函数** $V(s) \in \mathbb{R}$：状态 $s$ 的价值估计（由 LLM 评估）。

搜索目标：找到从 $s_0$ 到 $s^*$ 的路径，使得路径上状态的价值最大化。

### 2.2 启发式搜索中的评估函数

经典 A* 算法使用 $f(s) = g(s) + h(s)$，其中 $g(s)$ 是已花费代价，$h(s)$ 是到目标的估计代价。ToT 中的评估函数 $V(s)$ 类似于 $h(s)$——它估计从当前状态到达正确答案的可能性。

## 3. 核心公式

### 3.1 思维生成

在搜索的第 $t$ 层，从当前状态（思维路径）$s_t = [z^{(1)}, \dots, z^{(t)}]$ 生成 $K$ 个候选下一步思维：

$$\{z^{(t+1)}_1, \dots, z^{(t+1)}_K\} \sim P_{\text{LLM}}(\cdot \mid X, z^{(1)}, \dots, z^{(t)})$$

其中 $X$ 是原始问题，$z^{(i)}$ 是第 $i$ 步的思维。采样方式可以是贪心、temperature 采样或 few-shot 提示。

### 3.2 状态评估

对当前路径 $[z^{(1)}, \dots, z^{(t)}]$，模型评估其可行性。有两种评估方式：

**数值评估（Value）**：

$$v_t = P_{\text{LLM}}(\text{Value} \mid X, z^{(1)}, \dots, z^{(t)})$$

输出等级映射为分数，如 `[Sure / Maybe / Impossible]` $\to [1.0, 0.5, 0.0]$。

**投票评估（Vote）**：

$$v_t = \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}[\text{LLM}_i \text{ votes for } s_t]$$

让模型比较多个候选状态，投票选出最有希望的一个。

### 3.3 BFS 搜索

在 BFS 中，每层保留 $b$ 个最优状态（beam width）：

$$S_{t+1} = \text{Top-}b\left(\{s \oplus z_k : s \in S_t, k \in \{1,\dots,K\}\}, V\right)$$

其中 $s \oplus z_k$ 表示在状态 $s$ 后追加思维 $z_k$，$\text{Top-}b$ 按 $V$ 值选取前 $b$ 个。

### 3.4 DFS 搜索与回溯

DFS 递归探索：从当前状态 $s_t$ 生成候选 $z^{(t+1)}_k$，评估 $v_{t+1}$：

- 若 $v_{t+1} > v_{\text{threshold}}$（如 $v > 0$），继续向下探索。
- 若 $v_{t+1} \leq v_{\text{threshold}}$（如 `Impossible`），**剪枝**，回溯到 $s_t$ 尝试下一个候选。
- 若所有候选都被剪枝，回溯到上一层 $s_{t-1}$。

### 3.5 完整目标

ToT 的目标是找到价值最高的完整推理路径：

$$\boxed{s^* = \arg\max_{s \in \text{Leaves}(\mathcal{T})} \sum_{t=1}^{T} v_t(s)}$$

其中 $\mathcal{T}$ 是搜索树，$\text{Leaves}(\mathcal{T})$ 是叶子节点（包含最终答案的状态）。

## 4. 小例子

### 4.1 24 点游戏

**问题**：用 4, 9, 10, 13 四个数字，通过加减乘除得到 24。

**CoT 模式**（单条路径，可能失败）：
```
13 - 9 = 4, 4 × 4 = 16, 16 + 10 = 26... 不对，失败了。
```
CoT 无法回溯，只能接受错误。

**ToT 模式**（树搜索+评估）：

**第 1 层**：生成 $K=3$ 个候选第一步操作：

| 候选 | 操作 | 剩余数字 | 评估 |
| --- | --- | --- | --- |
| $z_1$ | 13 - 9 = 4 | {4, 10, 4} | Maybe (0.5) |
| $z_2$ | 13 × 9 = 117 | {117, 10, 4} | Impossible (0.0) → 剪枝 |
| $z_3$ | 10 - 4 = 6 | {6, 9, 13} | Maybe (0.5) |

**第 2 层**（从 $z_1$ 继续）：剩余 {4, 10, 4}

| 候选 | 操作 | 剩余数字 | 评估 |
| --- | --- | --- | --- |
| $z_{1,1}$ | 10 - 4 = 6 | {4, 6} | Maybe (0.5) |
| $z_{1,2}$ | 10 × 4 = 40 | {4, 40} | Impossible (0.0) → 剪枝 |

**第 3 层**（从 $z_{1,1}$ 继续）：剩余 {4, 6}

| 候选 | 操作 | 结果 | 评估 |
| --- | --- | --- | --- |
| $z_{1,1,1}$ | 6 × 4 = 24 | 24 ✓ | Sure (1.0) |

**找到解**：$(13-9) \times (10-4) = 4 \times 6 = 24$。

### 4.2 搜索过程可视化

```
                        [4,9,10,13]
                       /     |      \
              13-9=4   13×9=117   10-4=6
              (Maybe)  (Impossible)  (Maybe)
              /  \         ✗剪枝       /  \
        10-4=6  10×4=40           13-9=4  ...
        (Maybe)  (✗剪枝)          (Maybe)
        /    \
    6×4=24  6+4=10
    (Sure!)  (Maybe)
```

ToT 通过评估和剪枝，避免了在"13×9=117"这种明显不可行的路径上浪费计算，最终找到了正确解。

## 5. PyTorch 实现要点

ToT 是运行在 LLM 推理引擎之上的控制逻辑，不涉及模型参数修改。以下是核心框架：

```python
import torch
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class ThoughtNode:
    """思维树节点"""
    thought: str           # 当前思维内容
    state: str             # 完整推理路径（从根到当前）
    children: List = field(default_factory=list)
    value: float = 0.0     # 评估得分
    is_terminal: bool = False

class TreeOfThoughts:
    def __init__(self, model, tokenizer, 
                 num_branches=3,       # 每步生成 K 个候选
                 max_depth=5,          # 最大搜索深度
                 value_threshold=0.1,  # 剪枝阈值
                 beam_width=3):        # BFS beam 宽度
        self.model = model
        self.tokenizer = tokenizer
        self.K = num_branches
        self.max_depth = max_depth
        self.value_threshold = value_threshold
        self.b = beam_width

    def generate_thoughts(self, problem, current_state, k):
        """从当前状态生成 k 个候选下一步思维"""
        prompt = f"""
Problem: {problem}
Current reasoning: {current_state}
Generate {k} different next steps:
"""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        # 采样 k 次（temperature > 0 保证多样性）
        thoughts = []
        with torch.no_grad():
            for _ in range(k):
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=50,
                    temperature=0.7,
                    do_sample=True,
                    top_p=0.9
                )
                thought = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                thoughts.append(thought)
        return thoughts

    def evaluate_state(self, problem, state):
        """评估当前推理状态的价值"""
        prompt = f"""
Problem: {problem}
Current reasoning: {state}
Evaluate if this reasoning path can lead to a correct solution.
Output: Sure / Maybe / Impossible
"""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=10)
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 映射为数值分数
        score_map = {"Sure": 1.0, "Maybe": 0.5, "Impossible": 0.0}
        for key, val in score_map.items():
            if key.lower() in response.lower():
                return val
        return 0.5  # 默认

    def dfs_search(self, problem, node, depth):
        """DFS 搜索 + 回溯"""
        if depth >= self.max_depth or node.is_terminal:
            return node
        
        # 生成 K 个候选思维
        candidates = self.generate_thoughts(problem, node.state, self.K)
        
        for candidate in candidates:
            child_state = node.state + "\n" + candidate
            value = self.evaluate_state(problem, child_state)
            
            # 剪枝：价值低于阈值则跳过该分支
            if value < self.value_threshold:
                continue  # 回溯到下一个候选
            
            child = ThoughtNode(thought=candidate, state=child_state, value=value)
            node.children.append(child)
            
            # 递归向下搜索
            result = self.dfs_search(problem, child, depth + 1)
            if result and result.is_terminal:
                return result  # 找到解，提前返回
        
        return None  # 所有候选都失败，回溯到上一层

    def bfs_search(self, problem):
        """BFS 搜索 + beam"""
        frontier = [ThoughtNode(thought="", state=problem)]
        
        for depth in range(self.max_depth):
            all_candidates = []
            for node in frontier:
                thoughts = self.generate_thoughts(problem, node.state, self.K)
                for t in thoughts:
                    state = node.state + "\n" + t
                    value = self.evaluate_state(problem, state)
                    all_candidates.append(ThoughtNode(thought=t, state=state, value=value))
            
            # 保留 beam_width 个最优状态
            all_candidates.sort(key=lambda x: x.value, reverse=True)
            frontier = all_candidates[:self.b]
            
            # 检查是否找到解
            for node in frontier:
                if node.is_terminal:
                    return node
        
        return frontier[0] if frontier else None
```

### 5.1 代码逐行解释

1. `ThoughtNode` 数据类：用树结构记录每个思维节点及其子节点、评估值。
2. `generate_thoughts`：用 `temperature=0.7, do_sample=True` 采样 $K$ 次，保证候选的多样性。
3. `evaluate_state`：构造评估 prompt，让模型输出 `Sure/Maybe/Impossible`，映射为数值。
4. `dfs_search`：递归 DFS，`value < threshold` 时 `continue`（剪枝），递归返回则回溯。
5. `bfs_search`：每层生成所有候选，按价值排序后保留 `beam_width` 个最优。

## 6. 看代码时重点关注什么

- **剪枝阈值的选择**：`value_threshold` 过高会过度剪枝，可能丢失正确路径；过低则失去剪枝效果，退化为暴力搜索。实践中常设为 0.1~0.3。
- **$K$ 和 beam_width 的平衡**：$K$（分支数）和 $b$（beam 宽度）的乘积决定每层 LLM 调用次数，直接关系到计算成本。$K \times b = 9$ 意味着每层 9 次模型调用。
- **评估器的可靠性**：ToT 的效果高度依赖状态评估的准确性。如果模型评估能力弱（给坏路径高分），搜索会被误导。
- **最大深度限制**：`max_depth` 防止无限递归，但过小可能找不到解。需要根据问题复杂度调整。
- **终止条件检测**：如何判断一个状态是"终态"（包含最终答案）？通常通过检查是否包含答案格式标记或满足问题约束。

## 7. 论文背景与动机

### 7.1 论文信息

- **标题**：*Tree of Thoughts: Deliberate Problem Solving with Large Language Models*
- **作者**：Shunyu Yao, Dian Yu, Jeffrey Zhao, Izhak Shafran, Thomas L. Griffiths, Yuan Cao, Karthik Narasimhan（Princeton & Google DeepMind）
- **时间**：2023 年 5 月（NeurIPS 2023）

### 7.2 时代背景

CoT 和 Self-Consistency 在 2022 年取得成功后，研究者发现它们仍局限于"前馈式"推理——没有回溯、没有前瞻、没有中间评估。而经典 AI（如博弈树搜索、A* 算法）早已证明搜索在复杂问题中的威力。ToT 的贡献在于将经典搜索范式与 LLM 的生成和评估能力结合，让 LLM "三思而后行"（deliberate problem solving）。

### 7.3 关键实验结果

- **24 点游戏**：GPT-4 + CoT 成功率 4%，GPT-4 + ToT 成功率 74%。
- **创意写作**：ToT 生成的故事连贯性和质量显著优于 CoT。
- **填字游戏**：ToT 在 New York Times 填字游戏上大幅超越 CoT。

## 8. 工程实践与调参直觉

### 8.1 何时使用 ToT

| 场景 | 是否推荐 ToT |
| --- | --- |
| 需要搜索/规划的任务（24点、填字、迷宫） | 强烈推荐 |
| 创意写作（需要探索多个方向） | 推荐 |
| 标准数学题（有明确推理路径） | CoT 通常足够 |
| 简单事实问答 | 不推荐（开销过大） |

### 8.2 参数选择直觉

- **$K$（分支数）**：3~5 是常用值。$K$ 太少缺乏多样性，太多则计算爆炸。
- **beam_width $b$**：与 $K$ 相当或略小。BFS 中 $b=3$ 是常见选择。
- **max_depth**：根据问题需要的推理步数设定。24 点通常 3 层（3 次运算）。
- **temperature**：生成思维时用 0.7~1.0 保证多样性；评估时用 0.0 保证一致性。

### 8.3 成本估算

ToT 的 LLM 调用次数约为 $O(K^D)$（DFS）或 $O(K \times b \times D)$（BFS）。对于 $K=3, D=4$ 的 DFS，最多需 $3^4 = 81$ 次调用，远高于 CoT 的 1 次。

## 9. 常见误区与陷阱

### 9.1 "ToT 总是比 CoT 好"

**错误**。对于有明确推理路径的任务（如标准数学题），CoT 已足够，ToT 的搜索开销可能带来边际收益甚至无收益。ToT 的优势在于需要探索和回溯的任务。

### 9.2 "评估器一定可靠"

**不一定**。ToT 的评估器就是 LLM 自身，它可能给错误路径高分（尤其在小模型上）。评估器的可靠性是 ToT 成功的关键瓶颈。

### 9.3 "ToT 就是暴力搜索"

**错误**。ToT 的核心是启发式剪枝——通过评估函数提前截断不可行路径，避免暴力枚举所有可能。没有有效评估的 ToT 退化为指数级暴力搜索。

### 9.4 忽略计算成本

ToT 的 LLM 调用次数是 CoT 的数十到数百倍。在生产环境中，必须权衡准确率提升与推理成本。

## 10. 与其他方法对比

| 方法 | 搜索结构 | 回溯 | 评估 | 计算开销 | 典型任务 |
| --- | --- | --- | --- | --- | --- |
| 直接回答 | 无 | 无 | 无 | 1× | 简单问答 |
| CoT | 线性链 | 无 | 无 | 1× | 多步推理 |
| Self-Consistency | $N$ 条独立链 | 无 | 投票 | $N\times$ | 数学题 |
| ToT (DFS) | 树 | 有 | 逐状态 | $O(K^D)$ | 24点、填字 |
| ToT (BFS) | 树+beam | 有 | 逐层beam | $O(KbD)$ | 创意写作 |
| Graph of Thoughts | 图 | 有 | 节点合并 | 高 | 复杂推理 |

### 10.1 ToT vs Self-Consistency

Self-Consistency 采样 $N$ 条**独立**的 CoT 路径再投票，路径之间没有结构关系；ToT 的路径构成一棵**树**，共享前缀，允许在中间步骤评估和回溯。Self-Consistency 更简单高效，ToT 更适合需要搜索的任务。

### 10.2 ToT vs Graph of Thoughts (GoT)

GoT 将树推广为图，允许思维节点的合并（将多条路径的中间结果组合）和循环（迭代改进）。GoT 适合需要综合多个推理分支的复杂任务，但实现复杂度更高。

## 11. 扩展阅读

- **原始论文**：Yao et al., "Tree of Thoughts: Deliberate Problem Solving with Large Language Models", NeurIPS 2023
- **Graph of Thoughts**：Besta et al., "Graph of Thoughts: Solving Elaborate Problems with Large Language Models", AAAI 2024
- **LLM + Search 综述**："Language Models as Search Engines: A Survey"
- **经典搜索算法**：Russell & Norvig, *Artificial Intelligence: A Modern Approach*（A*、DFS、BFS 基础）
- **相关项目**：https://github.com/princeton-nlp/tree-of-thought-llm
