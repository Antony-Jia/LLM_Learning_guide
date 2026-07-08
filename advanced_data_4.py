# -*- coding: utf-8 -*-
# Advanced Chapters data for topics 31 to 37

ADVANCED_TOPICS_4 = {}

# 31 ORPO
ADVANCED_TOPICS_4["31"] = {
    "folder_name": "31_orpo",
    "title": "ORPO",
    "readme": r"""# 31 ORPO (Odds Ratio Preference Optimization)

## 1. 这个模块在做什么
ORPO 是一种将“监督微调”（SFT）与“偏好对齐”（Alignment）一步融合的无参考模型微调算法。在传统的 DPO 中，我们依旧需要额外的冻结基参考模型（Reference Model）进行 KL 约束，这增加了训练时的显存。而 ORPO 抛弃了参考模型，通过在标准 SFT 交叉熵损失中加入一项“几率比”（Odds Ratio）惩罚，实现了轻量化且极为稳定的偏好对齐。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 几率比 (Odds Ratio) | 衡量生成 Chosen 答案的几率（Odds）相比生成 Rejected 答案的几率的相对比值 |

## 3. 核心公式
几率（Odds）定义：
$$\text{odds}(y \mid x) = \frac{P_\theta(y \mid x)}{1 - P_\theta(y \mid x)}$$
几率比（Odds Ratio）：
$$\text{OR}_\theta(y_w, y_l \mid x) = \frac{\text{odds}(y_w \mid x)}{\text{odds}(y_l \mid x)}$$
ORPO 损失函数：
$$\mathcal{L}_{ORPO}(\theta) = \mathcal{L}_{SFT}(\theta) - \alpha \cdot \log \sigma \left( \log \text{OR}_\theta(y_w, y_l \mid x) \right)$$
其中 $\mathcal{L}_{SFT}$ 是对 Chosen 答案 $y_w$ 进行的标准自回归交叉熵损失。

## 4. 小例子
如果模型输出 Chosen 答案的平均概率为 $0.8$，Rejected 答案概率为 $0.2$：
- Chosen 几率为 $0.8 / (1-0.8) = 4.0$。
- Rejected 几率为 $0.2 / (1-0.2) = 0.25$。
- 几率比为 $4.0 / 0.25 = 16.0$。
- 几率比的对数值 $\log(16.0) \approx 2.77$ 很大，经 Sigmoid 后其负对数值很小，无需额外基模型就能强力拉开正负样本的差距。

## 5. PyTorch 实现要点
```python
import torch
import torch.nn.functional as F

def orpo_loss(sft_loss, policy_chosen_logps, policy_rejected_logps, alpha=0.1):
    # 将对数概率转为概率并计算几率 Odds
    chosen_probs = torch.exp(policy_chosen_logps)
    rejected_probs = torch.exp(policy_rejected_logps)
    
    odds_chosen = chosen_probs / (1.0 - chosen_probs + 1e-8)
    odds_rejected = rejected_probs / (1.0 - rejected_probs + 1e-8)
    
    # 几率比 odds ratio
    odds_ratio = odds_chosen / (odds_rejected + 1e-8)
    # 惩罚项
    or_penalty = -F.logsigmoid(torch.log(odds_ratio + 1e-8))
    
    return sft_loss + alpha * or_penalty.mean()
```

## 6. 看代码时重点关注什么
- ORPO 只需要在当前的 Policy 模型上跑一次前向传播算出 $y_w$ 和 $y_l$ 的 log 概率即可，不需要运行任何 $\pi_{ref}$ 模型的参数计算，显存优化显著。
""",
    "demo_code": """import torch
import torch.nn.functional as F

alpha = 0.1

# 模拟当前 Policy 模型对 chosen/rejected 回答的平均 log 概率
log_p_w = torch.tensor([-0.22])  # 对应概率约 80%
log_p_l = torch.tensor([-1.60])  # 对应概率约 20%
sft_loss = torch.tensor([0.25])  # 模拟交叉熵损失

# 1. 转化为概率
p_w = torch.exp(log_p_w)
p_l = torch.exp(log_p_l)

# 2. 计算 odds
odds_w = p_w / (1.0 - p_w + 1e-7)
odds_l = p_l / (1.0 - p_l + 1e-7)

# 3. 计算几率比 Odds Ratio
odds_ratio = odds_w / (odds_l + 1e-7)
log_or = torch.log(odds_ratio + 1e-7)

# 4. 计算惩罚项
or_penalty = -F.logsigmoid(log_or)
total_loss = sft_loss + alpha * or_penalty

print("ORPO Loss Steps:")
print("  Odds Chosen:  ", odds_w.item())
print("  Odds Rejected:", odds_l.item())
print("  Log Odds Ratio:", log_or.item())
print("  OR Penalty:   ", or_penalty.item())
print("  Total Loss:   ", total_loss.item())
""",
    "playground": """
        <div class="card">
            <h3>ORPO Odds Ratio Margin Calculator</h3>
            <p class="description">ORPO 通过几率比惩罚项来对比 Chosen 与 Rejected。调节 Chosen 与 Rejected 的生成概率，观察 Odds 变化。</p>

            <div class="control-grid-2">
                <div class="control-group">
                    <label for="orpo-pw">Chosen 答案概率: <span id="orpo-pw-val">0.70</span></label>
                    <input type="range" id="orpo-pw" min="0.30" max="0.95" step="0.05" value="0.70">
                </div>
                <div class="control-group">
                    <label for="orpo-pl">Rejected 答案概率: <span id="orpo-pl-val">0.30</span></label>
                    <input type="range" id="orpo-pl" min="0.05" max="0.60" step="0.05" value="0.30">
                </div>
            </div>

            <div style="display:grid; grid-template-columns: 1fr 1fr; gap:15px; margin-top:20px;">
                <div class="card math-block" style="background: rgba(255,255,255,0.015); text-align:center;">
                    <h5>几率比 Odds Ratio</h5>
                    <div id="orpo-ratio-out" style="font-size:2rem; font-weight:bold; color:var(--accent);">5.44</div>
                </div>
                <div class="card math-block" style="background: rgba(0, 255, 135, 0.05); text-align:center; border-color:var(--success);">
                    <h5 style="color:var(--success);">几率比损失 penalty</h5>
                    <div id="orpo-penalty-out" style="font-size:2rem; font-weight:bold; color:var(--success);">0.15</div>
                </div>
            </div>
        </div>
        <script>
            function runOrpoSim() {
                const pw = parseFloat(document.getElementById('orpo-pw').value);
                const pl = parseFloat(document.getElementById('orpo-pl').value);

                document.getElementById('orpo-pw-val').textContent = pw.toFixed(2);
                document.getElementById('orpo-pl-val').textContent = pl.toFixed(2);

                const odds_w = pw / (1.0 - pw);
                const odds_l = pl / (1.0 - pl);
                const ratio = odds_w / odds_l;

                const log_ratio = Math.log(ratio);
                // -log(1 / (1 + exp(-x)))
                const penalty = -Math.log(1 / (1 + Math.exp(-log_ratio)));

                document.getElementById('orpo-ratio-out').textContent = ratio.toFixed(2);
                document.getElementById('orpo-penalty-out').textContent = penalty.toFixed(4);
            }

            document.getElementById('orpo-pw').addEventListener('input', runOrpoSim);
            document.getElementById('orpo-pl').addEventListener('input', runOrpoSim);
            runOrpoSim();
        </script>
    """
}

# 32 GRPO
ADVANCED_TOPICS_4["32"] = {
    "folder_name": "32_grpo",
    "title": "GRPO (DeepSeek-V3 Alignment)",
    "readme": r"""# 32 GRPO (Group Relative Policy Optimization)

## 1. 这个模块在做什么
GRPO 是 DeepSeek 团队在其多代大模型（如 DeepSeek-V3 / DeepSeek-R1）对齐中使用的强化学习算法。为了摆脱传统 PPO 算法中极其耗费显存的“批评者模型”（Critic Model，价值网络），GRPO 提出：**针对每一个输入，策略模型同时输出一组 $G$ 个候选回答。通过在这组候选的 Reward 奖励得分之间做“群相对归一化”来直接估计优势函数 (Advantage)**，从而省去了 Critic 网络的参数开销。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 样本标准化 (Z-score Normalization) | 针对同一个输入的一组输出奖励分数进行去均值和标准差缩放，实现群内相对评分 |

## 3. 核心公式
对问题 $q$ 采样生成一组 $G$ 个输出 $\{o_1, \dots, o_G\}$。通过奖励模型（或规则检验）打分得到原得分 $\{r_1, \dots, r_G\}$。
第 $i$ 个动作的相对优势函数 $A_i$ 计算为：
$$A_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G) + \epsilon}$$
GRPO 的策略梯度更新目标为：
$$\mathcal{L}_{GRPO}(\theta) = \frac{1}{G} \sum_{i=1}^G \left[ \min\left( \frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{old}}(o_i \mid q)} A_i, \, \text{clip}\left( \frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{old}}(o_i \mid q)}, 1-\epsilon, 1+\epsilon \right) A_i \right) - \beta D_{KL}\left( \pi_\theta \parallel \pi_{ref} \right) \right]$$

## 4. 小例子
对于一道数学题，模型生成 3 个回答：
- 回答 1（正确）：打分 $r_1 = 1.0$。
- 回答 2（字迹潦草，但结果对）：打分 $r_2 = 0.5$。
- 回答 3（错答案）：打分 $r_3 = -1.0$。
- 平均分 $0.167$，标准差 $0.85$。
- 归一化后的优势值 $A = [0.98, 0.39, -1.37]$。
- 正相对优势驱动模型强化回答 1 和 2，负相对优势对回答 3 施加了极大惩罚。

## 5. PyTorch 实现要点
```python
import torch

def grpo_advantage_step(rewards):
    # rewards 形状: [batch_size, group_size]
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True)
    # 群内归一化
    advantages = (rewards - mean) / (std + 1e-8)
    return advantages
```

## 6. 看代码时重点关注什么
- GRPO 中优势值的平均数是 0。这意味着在一组生成的候选答案中，必定有惩罚（$A_i < 0$）和有奖励（$A_i > 0$），迫使模型进行对比式自我进化。
""",
    "demo_code": """import torch

# 模拟 GRPO 对一组 4 个候选输出计算优势值
rewards = torch.tensor([[1.0, 0.8, -0.5, -0.9]]) # 1x4 向量

mean = rewards.mean(dim=-1, keepdim=True)
std = rewards.std(dim=-1, keepdim=True)

# 计算优势 Advantage
advantages = (rewards - mean) / (std + 1e-8)

print("Original Reward Scores:", rewards[0].tolist())
print(f"Group Mean: {mean.item():.4f}, Group Std: {std.item():.4f}")
print("GRPO Relative Advantages (relative feedback):")
print(advantages[0].tolist())
# 正值代表高于平均，应强化；负值代表低于平均，应削弱
""",
    "playground": """
        <div class="card">
            <h3>GRPO Relative Advantage Calculator</h3>
            <p class="description">GRPO 针对一组回答进行内归一化，得到相对优势值 $A_i$。调节 4 个回答的原始打分，查看优势值的变化。</p>

            <div class="control-grid-2">
                <div class="control-group">
                    <label for="gr-r1">回答 1 得分: <span id="gr-r1-val">1.0</span></label>
                    <input type="range" id="gr-r1" min="-2.0" max="2.0" step="0.2" value="1.0">
                </div>
                <div class="control-group">
                    <label for="gr-r2">回答 2 得分: <span id="gr-r2-val">0.5</span></label>
                    <input type="range" id="gr-r2" min="-2.0" max="2.0" step="0.2" value="0.5">
                </div>
                <div class="control-group">
                    <label for="gr-r3">回答 3 得分: <span id="gr-r3-val">-0.5</span></label>
                    <input type="range" id="gr-r3" min="-2.0" max="2.0" step="0.2" value="-0.5">
                </div>
                <div class="control-group">
                    <label for="gr-r4">回答 4 得分: <span id="gr-r4-val">-1.0</span></label>
                    <input type="range" id="gr-r4" min="-2.0" max="2.0" step="0.2" value="-1.0">
                </div>
            </div>

            <div class="card math-block" style="background: rgba(16, 185, 129, 0.05); border-color: var(--success); margin-top:20px;">
                <h5>计算得到的群优势值 (Advantages):</h5>
                <div style="font-family:monospace; font-size:0.85rem; line-height:1.8;">
                    回答 1 Advantage: <span id="gr-a1" style="font-weight:bold;">...</span><br>
                    回答 2 Advantage: <span id="gr-a2" style="font-weight:bold;">...</span><br>
                    回答 3 Advantage: <span id="gr-a3" style="font-weight:bold;">...</span><br>
                    回答 4 Advantage: <span id="gr-a4" style="font-weight:bold;">...</span>
                </div>
            </div>
        </div>
        <script>
            function runGrpo() {
                const r1 = parseFloat(document.getElementById('gr-r1').value);
                const r2 = parseFloat(document.getElementById('gr-r2').value);
                const r3 = parseFloat(document.getElementById('gr-r3').value);
                const r4 = parseFloat(document.getElementById('gr-r4').value);

                document.getElementById('gr-r1-val').textContent = r1.toFixed(1);
                document.getElementById('gr-r2-val').textContent = r2.toFixed(1);
                document.getElementById('gr-r3-val').textContent = r3.toFixed(1);
                document.getElementById('gr-r4-val').textContent = r4.toFixed(1);

                const arr = [r1, r2, r3, r4];
                const mean = arr.reduce((a,b)=>a+b, 0) / 4;
                const variance = arr.reduce((sum, v) => sum + Math.pow(v - mean, 2), 0) / 4;
                const std = Math.sqrt(variance) || 1e-8;

                const a1 = (r1 - mean) / std;
                const a2 = (r2 - mean) / std;
                const a3 = (r3 - mean) / std;
                const a4 = (r4 - mean) / std;

                const renderAdv = (elId, val) => {
                    const el = document.getElementById(elId);
                    el.textContent = val.toFixed(3);
                    el.style.color = val >= 0 ? 'var(--success)' : 'var(--accent-pink)';
                };

                renderAdv('gr-a1', a1);
                renderAdv('gr-a2', a2);
                renderAdv('gr-a3', a3);
                renderAdv('gr-a4', a4);
            }

            document.getElementById('gr-r1').addEventListener('input', runGrpo);
            document.getElementById('gr-r2').addEventListener('input', runGrpo);
            document.getElementById('gr-r3').addEventListener('input', runGrpo);
            document.getElementById('gr-r4').addEventListener('input', runGrpo);

            runGrpo();
        </script>
    """
}

# 33 Mixture of Experts
ADVANCED_TOPICS_4["33"] = {
    "folder_name": "33_mixture_of_experts",
    "title": "Mixture of Experts",
    "readme": r"""# 33 Mixture of Experts (MoE & Gating network)

## 1. 这个模块在做什么
MoE（专家混合）是一种稀疏激活网络设计。它保留了极大的模型参数容量，但在每一次前向传播中，**只激活部分专家参数**来处理当前的输入 Token。这通过一个“门控路由器”（Gating Router）实现，使得模型可以在推理成本几乎不增加的前提下，大幅增加知识参数量（如 Switch Transformer、DeepSeek-V3 等）。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 稀疏路由选择 (Top-K) | 根据 Softmax 分数保留值最大的前 $k$ 个专家索引并进行概率加权 |

## 3. 核心公式
设有 $E$ 个专家网络 $\{FFN_1, \dots, FFN_E\}$。
门控网络输出对各个专家的打分概率（经 Softmax）：
$$G(x) = \text{softmax}(x W_g)$$
只保留最大的前 $k$ 个专家（通常 $k=1$ 或 $k=2$）：
$$\text{Topk}(G(x))_i = \begin{cases} G(x)_i & \text{if } G(x)_i \text{ is in TopK} \\ 0 & \text{otherwise} \end{cases}$$
最终混合输出为选中专家的输出加权和：
$$y = \sum_{i=1}^E \text{Topk}(G(x))_i \cdot FFN_i(x)$$

## 4. 小例子
输入 Token 词是 `牛顿`：
- 路由器权重将这个 Token 分流：$FFN_1$（数学专家）分数为 0.72；$FFN_2$（音乐专家）分数为 0.05；$FFN_3$（物理专家）分数为 0.23。
- 选择 Top-2 专家：$FFN_1$ (数学) 和 $FFN_3$ (物理)。
- 输出 $y = 0.72 \cdot FFN_1(x) + 0.23 \cdot FFN_3(x)$。音乐专家处于完全关闭（零计算量）状态。

## 5. PyTorch 实现要点
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SparseMoE(nn.Module):
    def __init__(self, d_model, num_experts=8, k=2):
        super().__init__()
        self.k = k
        self.router = nn.Linear(d_model, num_experts)
        self.experts = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(num_experts)])
        
    def forward(self, x):
        # 1. 路由器打分
        logits = self.router(x)
        probs = F.softmax(logits, dim=-1)
        # 2. 选出 top-k
        topk_probs, topk_indices = torch.topk(probs, self.k, dim=-1)
        # 3. 循环或并行分发给专家计算并合并
        # ...
        pass
```

## 6. 看代码时重点关注什么
- `torch.topk` 用于返回最大的数值和索引。
- 辅助损失（Auxiliary Loss）：通常在训练时加入专家均衡损失，防止某个专家被频繁选中导致过拟合，而其他专家处于闲置（闲置专家无法获得梯度更新）。
""",
    "demo_code": """import torch
import torch.nn.functional as F

torch.manual_seed(42)

dim = 4
num_experts = 4
k = 2

# 输入 Token 表示
x = torch.tensor([[0.5, 1.2, -0.4, 0.8]]) # 1 x 4
# 路由器网络参数
W_g = torch.randn(dim, num_experts)

# 1. 路由得分
logits = torch.matmul(x, W_g)
probs = F.softmax(logits, dim=-1)
print("Router original probabilities:")
print(probs[0].detach().numpy())

# 2. 过滤提取 Top-2 专家
topk_probs, topk_indices = torch.topk(probs, k, dim=-1)
print(f"\\nTop-{k} Expert indices chosen:", topk_indices[0].tolist())
print(f"Top-{k} Expert weights:       ", topk_probs[0].tolist())

# 3. 归一化权重使之和为 1
topk_probs_normalized = topk_probs / topk_probs.sum(dim=-1, keepdim=True)
print("Normalized weights for blending:", topk_probs_normalized[0].tolist())
""",
    "playground": """
        <div class="card">
            <h3>MoE Sparse Routing Simulator</h3>
            <p class="description">门控网络把输入 Token 分发给最合适的专家。点击不同的输入 Token，查看路由器是如何调整专家概率分配的。</p>

            <div class="control-group">
                <label>选择输入 Token 类型:</label>
                <div style="display:flex; gap:10px;">
                    <button class="btn btn-secondary moe-token-btn active" onclick="setMoeToken('math')">"微分积分"</button>
                    <button class="btn btn-secondary moe-token-btn" onclick="setMoeToken('music')">"贝多芬交响曲"</button>
                    <button class="btn btn-secondary moe-token-btn" onclick="setMoeToken('code')">"冒泡排序 Python"</button>
                </div>
            </div>

            <div style="display:grid; grid-template-columns: 1fr 1.2fr; gap:15px; margin-top:20px;">
                <div>
                    <h5>专家组状态 (Top-2 激活):</h5>
                    <div style="display:flex; flex-direction:column; gap:8px;">
                        <div class="vocab-tag" id="moe-e1">专家 1 (数学模型)</div>
                        <div class="vocab-tag" id="moe-e2">专家 2 (文艺创作)</div>
                        <div class="vocab-tag" id="moe-e3">专家 3 (编程逻辑)</div>
                        <div class="vocab-tag" id="moe-e4">专家 4 (通用问答)</div>
                    </div>
                </div>
                
                <div style="display:flex; flex-direction:column; justify-content:center;">
                    <div class="card math-block" style="background: rgba(255,255,255,0.015); border-color:var(--border);">
                        <h5>路由器分配概率 (Router Log):</h5>
                        <div id="moe-log" style="font-family:monospace; font-size:0.85rem; line-height:1.6;"></div>
                    </div>
                </div>
            </div>
        </div>
        <script>
            const moeData = {
                "math": {
                    probs: [0.75, 0.05, 0.02, 0.18],
                    topk: [0, 3],
                    log: "数学专家: 75%<br>通用专家: 18%<br><br><span style='color:var(--success)'>✔ 激活专家 1 和 专家 4，专家 2/3 处于休眠状态以节约算力。</span>"
                },
                "music": {
                    probs: [0.03, 0.82, 0.05, 0.10],
                    topk: [1, 3],
                    log: "文艺专家: 82%<br>通用专家: 10%<br><br><span style='color:var(--success)'>✔ 激活专家 2 和 专家 4，专家 1/3 休眠。</span>"
                },
                "code": {
                    probs: [0.12, 0.03, 0.78, 0.07],
                    topk: [2, 0],
                    log: "编程专家: 78%<br>数学专家: 12%<br><br><span style='color:var(--success)'>✔ 激活专家 3 和 专家 1，专家 2/4 休眠。</span>"
                }
            };

            function setMoeToken(key) {
                document.querySelectorAll('.moe-token-btn').forEach(btn => btn.classList.remove('active'));
                event.target.classList.add('active');

                const data = moeData[key];
                
                // Set expert tags
                for(let i=0; i<4; i++) {
                    const tag = document.getElementById(`moe-e${i+1}`);
                    const isActive = data.topk.includes(i);
                    const pct = (data.probs[i] * 100).toFixed(0);
                    
                    tag.innerHTML = `专家 ${i+1}: ${tag.textContent.split(':')[0].replace(/专家 \\d+ \\(/, '').replace(/\\)/, '').trim()} (${pct}%)`;
                    
                    if (isActive) {
                        tag.style.borderColor = 'var(--success)';
                        tag.style.backgroundColor = 'rgba(16, 185, 129, 0.15)';
                    } else {
                        tag.style.borderColor = 'var(--border)';
                        tag.style.backgroundColor = 'rgba(255,255,255,0.01)';
                    }
                }

                document.getElementById('moe-log').innerHTML = data.log;
            }

            setMoeToken('math');
        </script>
    """
}

# 34 DeepSeekMoE
ADVANCED_TOPICS_4["34"] = {
    "folder_name": "34_deepseek_moe",
    "title": "DeepSeekMoE",
    "readme": r"""# 34 DeepSeekMoE (Fine-Grained Experts)

## 1. 这个模块在做什么
DeepSeekMoE 改进了传统的 MoE 设计。传统的 MoE 专家的职责划分过于粗糙，容易发生知识重叠或路由冗余。DeepSeekMoE 的核心设计分为两部分：一是把专家“细粒度化”（Fine-Grained Experts），将原本一个专家的通道切分给 $N$ 个更小的专家；二是设置“共享专家”（Shared Experts），专门吸纳共性通用知识，从而实现极其高效的高精度知识隔离。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 专家参数划分 | 将标准的 FFN 维度划分为独立的多个超小子矩阵，实现细粒度融合 |

## 3. 核心公式
设有 $N_s$ 个共享专家 $\{FFN_1^{(s)}, \dots, FFN_{N_s}^{(s)}\}$ 和 $N_r$ 个需要路由的细粒度专家 $\{FFN_1^{(r)}, \dots, FFN_{N_r}^{(r)}\}$。
前向输出公式：
$$y = \sum_{i=1}^{N_s} FFN_i^{(s)}(x) + \sum_{j \in \text{TopK}} g_j FFN_j^{(r)}(x)$$
其中：
- 共享专家始终被激活参与计算，负责沉淀跨领域的共性知识。
- 细粒度专家只被 Top-K 选通，主要积累定制化垂直专业知识。

## 4. 小例子
对于 1 个经典 MoE 的大专家，其隐层维度为 2048：
- DeepSeekMoE 会将它拆成 8 个维度为 256 的独立细粒度专家。
- 参数总量相同，但是专家路由组合数暴增，这使模型能用更精准的子通道组合处理信息。

## 5. PyTorch 实现要点
```python
import torch
import torch.nn as nn

class DeepSeekMoELayer(nn.Module):
    def __init__(self, d_model, n_shared=2, n_routed=8, r_dim=256):
        super().__init__()
        # 共享专家始终被运行
        self.shared_experts = nn.ModuleList([nn.Linear(d_model, r_dim) for _ in range(n_shared)])
        # 细粒度路由专家
        self.routed_experts = nn.ModuleList([nn.Linear(d_model, r_dim) for _ in range(n_routed)])
        self.router = nn.Linear(d_model, n_routed)
        
    def forward(self, x):
        # 1. 共享专家直接累加
        shared_out = sum(exp(x) for exp in self.shared_experts)
        # 2. 路由选通 Top-K 细粒度专家并合并
        # ...
        return shared_out + routed_out
```

## 6. 看代码时重点关注什么
- 共享专家的输出是不乘以路由权重的，直接累加。这形成了稳定的共性知识基座。
""",
    "demo_code": """import torch
import torch.nn as nn

# 模拟 DeepSeekMoE 共享专家与细粒度专家融合
torch.manual_seed(10)

dim = 4
num_shared = 2
num_routed = 4
r_dim = 4

# 输入
x = torch.randn(1, dim)

# 1. 共享专家输出（始终激活）
shared_w = torch.randn(num_shared, dim, r_dim)
shared_out = torch.zeros(1, r_dim)
for i in range(num_shared):
    shared_out += torch.matmul(x, shared_w[i])

# 2. 细粒度路由专家（只激活 Top-1）
routed_w = torch.randn(num_routed, dim, r_dim)
router_logits = torch.randn(num_routed) # 模拟得分

# 选出 Top-1 细粒度专家索引
top1_idx = torch.argmax(router_logits).item()
routed_out = torch.matmul(x, routed_w[top1_idx])

# 3. 最终融合
output = shared_out + routed_out
print("Shared Expert Output:", shared_out.detach().numpy())
print(f"Routed Expert Chosen: Index {top1_idx}")
print("Final Combined Output:", output.detach().numpy())
""",
    "playground": """
        <div class="card">
            <h3>DeepSeekMoE Topology Visualizer</h3>
            <p class="description">观察共享专家与细粒度专家的并行计算图。细粒度专家被分拆成多块，允许极精准的特异性组合。</p>

            <div style="display:flex; justify-content:center; gap:40px; margin-top:20px; align-items:stretch;">
                <!-- Shared -->
                <div class="card" style="border-color:var(--success); background:rgba(16,185,129,0.05); flex:1; text-align:center;">
                    <h5 style="color:var(--success);">共享专家 (始终运行)</h5>
                    <div style="font-size:0.75rem; color:var(--text-muted); margin-top:10px;">
                        • Shared 1 (常识)<br>
                        • Shared 2 (语法)
                    </div>
                </div>

                <!-- Addition -->
                <div style="display:flex; align-items:center; font-size:1.5rem;">➕</div>

                <!-- Routed -->
                <div class="card" style="border-color:var(--accent); background:rgba(0,242,254,0.05); flex:1.2; text-align:center;">
                    <h5 style="color:var(--accent);">细粒度专家 (Top-2 路由)</h5>
                    <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap:4px; margin-top:10px;">
                        <div class="grid-cell active" style="font-size:0.6rem; padding:4px 2px;">E1</div>
                        <div class="grid-cell" style="font-size:0.6rem; padding:4px 2px;">E2</div>
                        <div class="grid-cell active" style="font-size:0.6rem; padding:4px 2px;">E3</div>
                        <div class="grid-cell" style="font-size:0.6rem; padding:4px 2px;">E4</div>
                        <div class="grid-cell" style="font-size:0.6rem; padding:4px 2px;">E5</div>
                        <div class="grid-cell" style="font-size:0.6rem; padding:4px 2px;">E6</div>
                        <div class="grid-cell" style="font-size:0.6rem; padding:4px 2px;">E7</div>
                        <div class="grid-cell" style="font-size:0.6rem; padding:4px 2px;">E8</div>
                    </div>
                </div>
            </div>
        </div>
    """
}

# 35 KV Cache Compression
ADVANCED_TOPICS_4["35"] = {
    "folder_name": "35_kv_cache_optimization",
    "title": "KV Cache Compression (H2O)",
    "readme": r"""# 35 KV Cache Compression & Eviction (H2O)

## 1. 这个模块在做什么
随着大语言模型上下文窗口的极具增大，KV Cache 所占用的显存大小也会呈线性暴增。`H2O`（Heavy Hitter Oracle）算法发现，注意力矩阵中的注意力分布高度稀疏，绝大部分的注意力始终被极少数称为“Heavy Hitters”（重度关注词）的 Token 霸占。因此，H2O 通过在缓存队列中维护局部高注意力窗口，定期淘汰低关注的冗余 Token 缓存，实现高达 50-80% 的 KV 缓存压缩。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 累积注意力权重贡献 | 对历史各个 Token 的 attention 权重得分进行累加，识别高频 Heavy Hitters |

## 3. 核心公式
设历史生成 Token 索引为 $t$，其历史累积注意力得分为：
$$S(t) = \sum_{\tau=t_{current\_min}}^{t_{current\_max}} A_{\tau, t}$$
缓存替换策略：
当缓存队列大小超过阈值 $K$ 时，我们只保留三部分：
1. **Recent Window**：最近生成的 $W$ 个 Token（保留局部流畅度）。
2. **Heavy Hitters (H2)**：除了 Recent 外，历史累积注意力得分 $S(t)$ 最高的前 $K - W$ 个 Token。
3. **Others**：其余低分 Token 的 KV 缓存直接被永久丢弃（Evicted）。

## 4. 小例子
生成句子：`Apple is a great company and it produces excellent phones...`
- `Apple` 被多次强力关注，累积 Attention 分数 2.41 (Heavy Hitter)。
- 介词 `a`, `and` 累积得分只有 0.05 (被判定为无用噪点)。
- 缓存超额时，`a` 和 `and` 的 KV 缓存被直接擦除，而 `Apple` 被长久存留。

## 5. PyTorch 实现要点
```python
import torch

def h2o_eviction_step(kv_cache, accum_scores, capacity=4, window=2):
    # kv_cache: [seq_len, dim]
    if len(kv_cache) <= capacity:
        return kv_cache
        
    # 保留最近的 window 个
    recent_indices = list(range(len(kv_cache) - window, len(kv_cache)))
    # 对前面剩余的进行排序寻找 Heavy Hitters
    candidate_indices = list(range(0, len(kv_cache) - window))
    candidate_scores = accum_scores[candidate_indices]
    
    # 选出 Top-K
    topk_vals, topk_sub_idx = torch.topk(candidate_scores, capacity - window)
    heavy_hitter_indices = [candidate_indices[i] for i in topk_sub_idx.tolist()]
    
    # 合并保留索引并重构缓存
    keep_indices = sorted(heavy_hitter_indices + recent_indices)
    return kv_cache[keep_indices]
```

## 6. 看代码时重点关注什么
- 被删除（Evicted）的 Token 位置的注意力权重在未来的 Attention 计算中必须被遮蔽（Mask），因为它们已经没有 Key 和 Value 向量可供匹配。
""",
    "demo_code": """import torch

# 模拟 H2O 缓存淘汰机制
capacity = 4
window = 2

# 模拟 6 个 Token 的累积 Attention 得分
accum_scores = torch.tensor([2.8, 0.1, 0.3, 1.2, 0.4, 0.9])
# 索引对应 Token:
tokens = ["Apple", "is", "a", "tech", "firm", "now"]

# 1. 最近的 window=2 个 Token 强制保留 (firm, now)
recent_idx = [4, 5]

# 2. 候选淘汰池 (Apple, is, a, tech) -> 索引 0, 1, 2, 3
candidates_idx = [0, 1, 2, 3]
candidates_scores = accum_scores[candidates_idx]

# 3. 寻找 Heavy Hitters (容量剩余 4 - 2 = 2)
# 在候选池中选出最大的 2 个
topk_vals, topk_loc = torch.topk(candidates_scores, k=capacity-window)
heavy_idx = [candidates_idx[i] for i in topk_loc.tolist()]

# 4. 合并保留的 Token
keep_idx = sorted(heavy_idx + recent_idx)
print("Heavy Hitters chosen:", [tokens[i] for i in heavy_idx])
print("Recent Windows kept: ", [tokens[i] for i in recent_idx])
print("Final Kept KV Cache Tokens: ", [tokens[i] for i in keep_idx])
print("Evicted (Deleted) Tokens:  ", [tokens[i] for i in range(6) if i not in keep_idx])
""",
    "playground": """
        <div class="card">
            <h3>H2O Cache Eviction Simulator</h3>
            <p class="description">模拟 Heavy Hitter Oracle (H2O) 缓存淘汰。生成序列超出容量限制时，系统自动裁撤历史低注意力噪点。</p>

            <div class="control-group">
                <label>输入句子序列: ["Apple", "is", "a", "tech", "company", "and", "it", "makes", "iPhone"]</label>
            </div>

            <div style="display:flex; gap:10px; margin-bottom: 20px;">
                <button class="btn" id="h2o-btn">模拟运行 H2O 淘汰 (Compress Cache)</button>
            </div>

            <div style="display:grid; grid-template-columns: 1fr 1fr; gap:15px;">
                <div class="card" style="background:rgba(255,255,255,0.015);">
                    <h5>原始缓存 Token 链:</h5>
                    <div id="h2o-orig" class="vocab-tags"></div>
                </div>
                <div class="card" style="background:rgba(255,255,255,0.015); border-color:var(--success);">
                    <h5>压缩保留后缓存 (Capacity=5):</h5>
                    <div id="h2o-compressed" class="vocab-tags"></div>
                </div>
            </div>
        </div>
        <script>
            const h2oTokens = [
                { text: "Apple", score: 2.5, type: "Heavy" },
                { text: "is", score: 0.1, type: "Evicted" },
                { text: "a", score: 0.2, type: "Evicted" },
                { text: "tech", score: 1.8, type: "Heavy" },
                { text: "company", score: 0.3, type: "Evicted" },
                { text: "and", score: 0.05, type: "Evicted" },
                { text: "it", score: 0.1, type: "Evicted" },
                { text: "makes", score: 0.9, type: "Recent" },
                { text: "iPhone", score: 1.2, type: "Recent" }
            ];

            function renderH2oOrig() {
                const orig = document.getElementById('h2o-orig');
                orig.innerHTML = '';
                h2oTokens.forEach(t => {
                    const span = document.createElement('span');
                    span.className = 'vocab-tag';
                    span.textContent = `${t.text} (${t.score})`;
                    orig.appendChild(span);
                });
            }

            function compressH2o() {
                const comp = document.getElementById('h2o-compressed');
                comp.innerHTML = '';
                
                h2oTokens.forEach(t => {
                    if (t.type === "Heavy" || t.type === "Recent") {
                        const span = document.createElement('span');
                        span.className = 'vocab-tag';
                        span.style.borderColor = t.type === "Recent" ? 'var(--accent)' : 'var(--success)';
                        span.style.backgroundColor = t.type === "Recent" ? 'rgba(0,242,254,0.1)' : 'rgba(16,185,129,0.1)';
                        span.textContent = `${t.text} (${t.score})`;
                        comp.appendChild(span);
                    }
                });
            }

            document.getElementById('h2o-btn').addEventListener('click', compressH2o);
            renderH2oOrig();
        </script>
    """
}

# 36 Test-time Scaling
ADVANCED_TOPICS_4["36"] = {
    "folder_name": "36_test_time_scaling",
    "title": "Test-time Compute Scaling",
    "readme": r"""# 36 Test-time Scaling Laws (推理时扩展)

## 1. 这个模块在做什么
`推理时扩展定律`（Test-time Scaling Laws，如 OpenAI o1 / DeepSeek-R1 的核心思路）指出，为了让模型能够解决困难的推理任务，与其盲目扩大训练模型参数，不如**在推理（Inference）阶段给模型分配更多的计算预算**。这通过让模型在输出前生成大量的“思维链”推理 Token、生成多个候选路径并结合树搜索评估来实现在推理阶段的性能飞跃。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 蒙特卡洛树搜索 (MCTS) / 多数投票 | 多路径采样与状态值函数评价的搜索期望优化 |

## 3. 核心公式
在经典解码中，生成是单路径的。在推理扩展（Test-time Scaling）中，系统通过采样多个候选链：
$$Y_{best} = \arg\max_{Y} \sum_{i=1}^M \text{Verifier}(Y_i) \cdot P(Y_i \mid X)$$
或者通过运行束搜索（Beam Search）或 MCTS，计算中间思维步的价值函数 $Q(s, a)$，引导模型探索最有希望的分支。推理计算成本随着采样生成 Token 总数 $N_{infer}$ 呈线性增加，性能与之形成对数比例向上突破。

## 4. 小例子
让一个 7B 模型解一道奥数题：
- 经典模式：直接输出答案，准确率 15%。
- 推理时扩展模式：运行 10 秒钟，在后台探索生成了 5000 个思考 Token（自我发现并纠正了 3 次逻辑漏洞），最终输出正确解答，准确率暴增至 80%。

## 5. PyTorch 实现要点
```python
# 推理扩展是运行在大模型之上的蒙特卡洛/并行采样控制架构
import torch

def parallel_speculative_verification(model, prompt, num_paths=4):
    # 模拟并行采样 num_paths 条推理通路
    # 并计算 Verifier(y) 引导打分，保留得分最高的通路
    pass
```

## 6. 看代码时重点关注什么
- 推理扩展的关键在于模型必须具备在长思维上下文中自我纠错（Self-Correction）的能力，否则生成更多 Token 只会带来误差累加。
""",
    "demo_code": """# 模拟推理扩展中的多数投票 (Majority Vote) 验证机制
import collections

# 模拟 5 个独立采样出的推理思维链路及最终预测值
# Verifier 给出可信度打分
sampled_predictions = [
    {"ans": "12", "score": 0.95}, # Path 1
    {"ans": "12", "score": 0.88}, # Path 2
    {"ans": "14", "score": 0.92}, # Path 3
    {"ans": "12", "score": 0.90}, # Path 4
    {"ans": "15", "score": 0.10}  # Path 5 (低可信度)
]

# 按得分加权进行投票统计
votes = collections.defaultdict(float)
for path in sampled_predictions:
    votes[path["ans"]] += path["score"]

# 选出最高票
best_ans = max(votes, key=votes.get)
print("Weighted Vote results:")
for ans, weight in votes.items():
    print(f"  Answer: {ans} -> Cumulative confidence weight: {weight:.2f}")
print(f"\\nChosen Answer: {best_ans}")
""",
    "playground": """
        <div class="card">
            <h3>Test-time Compute Explorer</h3>
            <p class="description">增加推理计算预算（即推理时生成的 Token 数量），观察推理树是如何自动扩增深度与广度，从而提高最终解答成功率的。</p>

            <div class="control-group">
                <label for="tt-budget">推理计算预算 (Tokens Limit): <span id="tt-budget-val">1000</span></label>
                <input type="range" id="tt-budget" min="500" max="4000" step="500" value="1000">
            </div>

            <div style="display:grid; grid-template-columns: 1fr 1.2fr; gap:15px; margin-top:20px;">
                <div class="card math-block" style="background:rgba(255,255,255,0.015); border-color:var(--border); text-align:center;">
                    <h5>预测奥数题成功概率</h5>
                    <div id="tt-prob-out" style="font-size:2.2rem; font-weight:bold; color:var(--success);">35%</div>
                </div>
                <div style="display:flex; flex-direction:column; justify-content:center;">
                    <div class="card math-block" style="background: rgba(0, 242, 254, 0.05); border-color: var(--accent); font-size:0.85rem;">
                        <strong>推理扩展定律：</strong><br>
                        当允许模型生成更长的思维链（CoT）或采样多条搜索路径时，正确答案的概率会像训练 Scaling Law 一样稳步向上扩展。
                    </div>
                </div>
            </div>
        </div>
        <script>
            function runTtSim() {
                const budget = parseInt(document.getElementById('tt-budget').value);
                document.getElementById('tt-budget-val').textContent = budget;

                // Simple simulated accuracy scaling: y = 20 + 20 * log2(budget/500)
                const logRatio = Math.log2(budget / 500);
                const acc = Math.min(95, 25 + 22 * logRatio);

                document.getElementById('tt-prob-out').textContent = acc.toFixed(0) + "%";
            }

            document.getElementById('tt-budget').addEventListener('input', runTtSim);
            runTtSim();
        </script>
    """
}

# 37 Muon Optimizer
ADVANCED_TOPICS_4["37"] = {
    "folder_name": "37_muon_optimizer",
    "title": "Muon Optimizer",
    "readme": r"""# 37 Muon Optimizer (Orthogonal Matrix Updates)

## 1. 这个模块在做什么
Muon 是一种专门针对大模型中所有 2D 权重矩阵（如 Linear 映射）开发的新型二阶优化器。传统的 AdamW 只做简单的坐标缩放，而 Muon 提出：**使参数更新矩阵始终保持“正交性”（Orthogonality）**。通过使用快速 Newton-Schulz 迭代对梯度矩阵进行正交化投影，Muon 在多项大模型预训练基准上实现了比 AdamW 快 2-3 倍的收敛速度。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 极分解 / 正交矩阵投影 | 将任意梯度矩阵投影到最接近它的正交矩阵空间（特征值全部为 1） |
| 牛顿-舒尔茨迭代 | 避免昂贵的 SVD 奇异值分解，在 GPU 上使用纯矩阵乘加快速完成正交化逼近 |

## 3. 核心公式
Newton-Schulz 迭代更新矩阵 $X_k$ 逼近 $G$ 的正交投影：
$$X_0 = \frac{G}{\|G\|}$$
$$X_{k+1} = \frac{1}{2} X_k \left(3I - X_k^T X_k\right)$$
通常经过 5-6 次乘加迭代，奇特值就已完成收敛。
Muon 优化器参数更新：
$$W \leftarrow W - \eta \cdot \text{NewtonSchulz}(G)$$

## 4. 小例子
如果一个梯度矩阵的所有行向量方向不一致，发生了尺度扭曲：
- Newton-Schulz 迭代能够将它们相互“拉开”，使行与行之间两两垂直，内积为 0。
- 这项正交化确保了更新对各向维度的探索步幅一致，极大缓解了权重方向塌陷。

## 5. PyTorch 实现要点
```python
import torch

def newton_schulz_orthogonalize(G, steps=10):
    # G: [M, N] 梯度矩阵
    # 归一化初始
    X = G / (G.norm() + 1e-7)
    
    for _ in range(steps):
        # 核心迭代公式: 0.5 * X * (3I - X^T * X)
        XTX = torch.mm(X.t(), X)
        I = torch.eye(XTX.shape[0], device=XTX.device)
        X = 0.5 * torch.mm(X, 3.0 * I - XTX)
    return X
```

## 6. 看代码时重点关注什么
- Newton-Schulz 迭代只需要使用 GPU 擅长的 `torch.mm` 乘法即可，完全不需要使用 CPU 阻塞的 SVD（奇异值分解），从而达成了极高运算效率。
""",
    "demo_code": """import torch

# 验证 Newton-Schulz 快速正交投影算法
dim = 3
torch.manual_seed(10)

# 生成一个非正交的梯度随机矩阵
G = torch.randn(dim, dim)
print("Original G matrix:")
print(G.numpy())

# Newton-Schulz 迭代
X = G / G.norm()
I = torch.eye(dim)

for _ in range(10):
    XTX = torch.mm(X.t(), X)
    X = 0.5 * torch.mm(X, 3.0 * I - XTX)

print("\\nOrthogonalized Matrix X:")
print(X.numpy())

# 验证正交性: X^T * X 应极其接近单位矩阵 I
verification = torch.mm(X.t(), X)
print("\\nX^T * X verification (should be close to Identity):")
print(verification.detach().numpy())
print("Is Orthogonal?", torch.allclose(verification, I, atol=1e-3))
""",
    "playground": """
        <div class="card">
            <h3>Newton-Schulz Orthogonalizer Solver</h3>
            <p class="description">Muon 优化器利用 Newton-Schulz 迭代快速将非正交梯度转换为正交矩阵。点击“执行迭代步骤”，观察矩阵 $X^T X$ 逼近单位矩阵 $I$ 的渐变过程。</p>

            <div style="display:flex; gap:10px;">
                <button class="btn" id="muon-step-btn">开始 Newton-Schulz 迭代 (Iterate)</button>
                <button class="btn btn-secondary" id="muon-reset-btn">重置</button>
            </div>

            <div style="display:grid; grid-template-columns: 1fr 1fr; gap:15px; margin-top:20px;">
                <div class="card" style="background:rgba(255,255,255,0.015);">
                    <h5>当前矩阵内积 X^T * X (3 x 3)</h5>
                    <div id="muon-grid" class="matrix-grid" style="grid-template-columns: repeat(3, 1fr);"></div>
                </div>
                <div style="display:flex; flex-direction:column; justify-content:center;">
                    <div class="card math-block" style="background: rgba(16, 185, 129, 0.05); border-color: var(--success); font-size:0.85rem;">
                        <span id="muon-log">点击迭代观察变迁...</span>
                    </div>
                </div>
            </div>
        </div>
        <script>
            let muonIter = 0;
            // Simulated matrices progression towards Identity
            const muonSteps = [
                [
                    [0.45, 0.25, 0.12],
                    [0.25, 0.62, 0.08],
                    [0.12, 0.08, 0.33]
                ],
                [
                    [0.72, 0.11, 0.04],
                    [0.11, 0.85, 0.02],
                    [0.04, 0.02, 0.68]
                ],
                [
                    [0.91, 0.03, 0.01],
                    [0.03, 0.96, 0.00],
                    [0.01, 0.00, 0.89]
                ],
                [
                    [1.00, 0.00, 0.00],
                    [0.00, 1.00, 0.00],
                    [0.00, 0.00, 1.00]
                ]
            ];

            function renderMuon() {
                const stepIdx = Math.min(muonSteps.length - 1, muonIter);
                const mat = muonSteps[stepIdx];

                const grid = document.getElementById('muon-grid');
                grid.innerHTML = '';

                for(let r=0; r<3; r++) {
                    for(let c=0; c<3; c++) {
                        const cell = document.createElement('div');
                        cell.className = 'matrix-cell';
                        const val = mat[r][c];
                        cell.textContent = val.toFixed(3);
                        
                        // Color: green for diagonal near 1, dark for non-diagonal near 0
                        if (r === c) {
                            cell.style.backgroundColor = `rgba(16, 185, 129, ${val * 0.7})`;
                        } else {
                            cell.style.backgroundColor = `rgba(239, 68, 68, ${Math.abs(val) * 0.7})`;
                        }
                        grid.appendChild(cell);
                    }
                }

                const log = document.getElementById('muon-log');
                if (muonIter === 0) {
                    log.innerHTML = `<strong>初始矩阵:</strong> 明显的非正交状态，对角线不为 1，且非对角线存在耦合噪点。`;
                } else if (muonIter < 3) {
                    log.innerHTML = `<strong>第 ${muonIter} 次迭代:</strong> 对角线开始向 1 收缩，非对角线的耦合偏置值迅速衰减。`;
                } else {
                    log.innerHTML = `<strong>正交化成功 (Identity Matrix)!</strong><br>对角线精确收敛至 1.000，其余位置为 0.000。梯度正交更新通道打通！`;
                }
            }

            document.getElementById('muon-step-btn').addEventListener('click', () => {
                renderMuon();
                muonIter++;
            });

            document.getElementById('muon-reset-btn').addEventListener('click', () => {
                muonIter = 0;
                renderMuon();
            });

            renderMuon();
        </script>
    """
}
