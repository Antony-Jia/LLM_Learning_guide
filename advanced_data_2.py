# -*- coding: utf-8 -*-
# Advanced Chapters data for topics 11 to 20

ADVANCED_TOPICS_2 = {}

# 11 BLOOM
ADVANCED_TOPICS_2["11"] = {
    "folder_name": "11_bloom",
    "title": "BLOOM (ALiBi Position)",
    "readme": r"""# 11 BLOOM (ALiBi & Multilingual Vocabulary)

## 1. 这个模块在做什么
BLOOM 是一个 176B 参数的开源多语言大模型。为了支持更长的文本上下文推理，BLOOM 移除了标准的绝对位置编码，转而使用 `ALiBi`（Attention with Linear Biases）位置编码。这使得模型具备强大的外推能力，能在比训练时长得多的序列上进行无损推理。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 线性偏移惩罚 | 在注意力分数矩阵上叠加一条基于 Token 相对距离的负值梯度偏置 |

## 3. 核心公式
在计算第 $i$ 个 Query 和第 $j$ 个 Key 的注意力分数时，ALiBi 直接在点积结果上减去一个与相对距离 $|i-j|$ 成正比的线性偏置：
$$\text{Score}_{i, j} = \frac{q_i k_j^T}{\sqrt{d_k}} - m \cdot (i - j)$$
其中 $m$ 是一个针对每个注意力头预设的几何级数常数（斜率）。如果模型有 $H$ 个注意力头，第 $h$ 个头的斜率为：
$$m_h = 2^{-\frac{8h}{H}}$$

## 4. 小例子
对于某个注意力头，若 $m = 0.5$：
- 相邻 Token ($i-j=1$) 的注意力分数减去 $0.5$。
- 距离为 10 的 Token ($i-j=10$) 的注意力分数减去 $5.0$。
- 距离越远，被施加的负惩罚越重，促使模型天然聚焦在局部上下文，并在更长文本上保持外推稳定。

## 5. PyTorch 实现要点
```python
import torch

def get_alibi_bias(seq_len, num_heads):
    # 计算头斜率 m
    slopes = torch.tensor([2**(-8 * h / num_heads) for h in range(1, num_heads + 1)])
    # 距离矩阵 [seq_len, seq_len]
    context_position = torch.arange(seq_len).unsqueeze(1)
    memory_position = torch.arange(seq_len).unsqueeze(0)
    relative_position = torch.abs(context_position - memory_position)
    # [num_heads, seq_len, seq_len]
    alibi = -slopes.unsqueeze(1).unsqueeze(2) * relative_position.unsqueeze(0)
    return alibi
```

## 6. 看代码时重点关注什么
- ALiBi 不需要生成任何位置嵌入向量（Embedding Vector），只在注意力分数的计算阶段直接干预。
""",
    "demo_code": """import torch
import torch.nn.functional as F

seq_len = 3
num_heads = 2
d_k = 2

# 模拟点积分数 [num_heads, seq_len, seq_len]
raw_scores = torch.ones(num_heads, seq_len, seq_len) * 2.0

# 1. 计算 ALiBi 头斜率 m
slopes = torch.tensor([2**(-8.0 * h / num_heads) for h in range(1, num_heads + 1)])
print("Head slopes m:", slopes.tolist())

# 2. 计算相对距离矩阵
pos_i = torch.arange(seq_len).unsqueeze(1)
pos_j = torch.arange(seq_len).unsqueeze(0)
dist = torch.abs(pos_i - pos_j) # 对角线为 0
print("\\nDistance matrix:\\n", dist.numpy())

# 3. 计算 ALiBi 偏置
bias = -slopes.unsqueeze(1).unsqueeze(2) * dist.unsqueeze(0)
print("\\nALiBi Bias for each head:")
print(bias.numpy())

# 4. 叠加偏置后做 Softmax
final_scores = raw_scores + bias
weights = F.softmax(final_scores, dim=-1)
print("\\nFinal Attention Weights (with ALiBi bias):")
print(weights.numpy())
""",
    "playground": """
        <div class="card">
            <h3>ALiBi Linear Penalty Visualizer</h3>
            <p class="description">ALiBi 会随 Token 间距离增加而施加线性衰减惩罚。调节头斜率 $m$，观察注意力矩阵的偏置渐变效果。</p>

            <div class="control-group">
                <label for="alibi-slope">当前 Head 斜率 m: <span id="alibi-slope-val">0.25</span></label>
                <input type="range" id="alibi-slope" min="0.05" max="1.0" step="0.05" value="0.25">
            </div>

            <div style="display:grid; grid-template-columns: 1.2fr 1fr; gap:15px; margin-top:20px;">
                <div>
                    <h5 style="color:var(--accent); margin-bottom:10px;">ALiBi 偏置权重矩阵 (5 x 5)</h5>
                    <div id="alibi-matrix-grid" class="matrix-grid" style="grid-template-columns: repeat(5, 1fr);"></div>
                </div>
                <div style="display:flex; flex-direction:column; justify-content:center;">
                    <div class="card math-block" style="background: rgba(255,255,255,0.015);">
                        <h5>惩罚量分析:</h5>
                        <p id="alibi-log" style="font-size:0.85rem; line-height:1.5; color:var(--text-secondary);"></p>
                    </div>
                </div>
            </div>
        </div>
        <script>
            function renderAlibi() {
                const m = parseFloat(document.getElementById('alibi-slope').value);
                document.getElementById('alibi-slope-val').textContent = m.toFixed(2);

                const grid = document.getElementById('alibi-matrix-grid');
                grid.innerHTML = '';

                for(let r=0; r<5; r++) {
                    for(let c=0; c<5; c++) {
                        const dist = Math.abs(r - c);
                        const penalty = -m * dist;
                        const cell = document.createElement('div');
                        cell.className = 'matrix-cell';
                        cell.innerHTML = `<strong>${penalty.toFixed(2)}</strong><br><span style="font-size:0.65rem; color:var(--text-muted);">d=${dist}</span>`;
                        
                        // color mapping
                        const intensity = Math.min(1.0, dist * m / 4.0);
                        cell.style.backgroundColor = `rgba(239, 68, 68, ${intensity * 0.4})`;
                        grid.appendChild(cell);
                    }
                }

                document.getElementById('alibi-log').innerHTML = `
                    当相对距离为 <strong>1</strong> 时，衰减为：<code>-${(m*1).toFixed(2)}</code><br><br>
                    当相对距离为 <strong>4</strong>（跨度最大）时，衰减为：<code>-${(m*4).toFixed(2)}</code><br><br>
                    <strong>结论：</strong>斜率 $m$ 越大的头，其注意力越局限在近距离邻近 Token；斜率极小的头则能捕获长距离关系。
                `;
            }

            document.getElementById('alibi-slope').addEventListener('input', renderAlibi);
            renderAlibi();
        </script>
    """
}

# 12 LLaMA
ADVANCED_TOPICS_2["12"] = {
    "folder_name": "12_llama",
    "title": "LLaMA",
    "readme": r"""# 12 LLaMA (Standard Modern Architecture)

## 1. 这个模块在做什么
LLaMA 是目前开源大模型最重要的基石之一。它将三大改进融于一身：一是使用 `RMSNorm`（均方根归一化）替代 LayerNorm 以提升训练速度；二是采用 `SwiGLU` 激活函数；三是引入 `RoPE`（旋转位置编码）提升长文本建模表现。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 均方根 (RMS) | 用于 RMSNorm 特征维度的缩放标准化，省去减去均值的步骤 |

## 3. 核心公式
RMSNorm 相比 LayerNorm，移除了计算均值 $\mu$ 的多余部分，直接使用均方根进行归一化：
$$\text{RMS}(x) = \sqrt{\frac{1}{d} \sum_{i=1}^d x_i^2 + \epsilon}$$
$$\bar{x}_i = \frac{x_i}{\text{RMS}(x)}$$
加上可学习的缩放参数 $\gamma_i$：
$$y_i = \gamma_i \bar{x}_i$$
这使得计算复杂度大幅降低，而在实际表现上几乎没有任何精度损失。

## 4. 小例子
如果一个 Token 的表征向量是 `[3.0, 4.0]`：
- 均方和为 $3^2 + 4^2 = 25$。
- 均值平方为 $25 / 2 = 12.5$。
- 均方根 $\text{RMS} = \sqrt{12.5} \approx 3.536$。
- 标准化后向量：`[3.0/3.536, 4.0/3.536] = [0.849, 1.131]`。

## 5. PyTorch 实现要点
```python
import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # 计算均方根
        variance = x.pow(2).mean(-1, keepdim=True)
        # x_hat = x / sqrt(var + eps)
        return x * torch.rsqrt(variance + self.eps) * self.weight
```

## 6. 看代码时重点关注什么
- 注意 `torch.rsqrt(x)` 是计算 $1/\sqrt{x}$ 的倒数方根，这在底层执行得极快。
""",
    "demo_code": """import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        # 仅有缩放参数 gamma
        self.weight = nn.Parameter(torch.ones(dim))
        
    def forward(self, x):
        # 1. 沿最后一个特征轴求 pow(2).mean
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        # 2. 归一化并乘以 gamma
        return x * rms * self.weight

x = torch.tensor([[2.0, 4.0, 6.0]])
rmsnorm = RMSNorm(dim=3)
out = rmsnorm(x)

print("Input vector:", x.numpy())
print("RMSNorm output:", out.detach().numpy())
print("Output RMS:", torch.sqrt(out.pow(2).mean(-1)).item())
""",
    "playground": """
        <div class="card">
            <h3>RMSNorm Step-by-Step Calculator</h3>
            <p class="description">RMSNorm 移除了经典 LayerNorm 中的均值偏置项，仅用均方根进行缩放，极大加速了计算。输入一个 3D 向量测试：</p>

            <div class="control-group">
                <label>输入特征 [x1, x2, x3]:</label>
                <div style="display:flex; gap:10px;">
                    <input type="number" id="rm-x1" value="3.0" step="1" style="width:70px;">
                    <input type="number" id="rm-x2" value="4.0" step="1" style="width:70px;">
                    <input type="number" id="rm-x3" value="0.0" step="1" style="width:70px;">
                    <button class="btn" id="rm-calc-btn">执行 RMS 归一化</button>
                </div>
            </div>

            <div class="card math-block" style="background: rgba(0, 242, 254, 0.02); font-size:0.9rem; line-height:1.8;">
                <h5>计算详情:</h5>
                <div id="rm-log"></div>
            </div>
        </div>
        <script>
            function runRmsNorm() {
                const x1 = parseFloat(document.getElementById('rm-x1').value) || 0;
                const x2 = parseFloat(document.getElementById('rm-x2').value) || 0;
                const x3 = parseFloat(document.getElementById('rm-x3').value) || 0;

                const meanSq = (x1*x1 + x2*x2 + x3*x3) / 3.0;
                const rms = Math.sqrt(meanSq + 1e-6);

                const y1 = x1 / rms;
                const y2 = x2 / rms;
                const y3 = x3 / rms;

                document.getElementById('rm-log').innerHTML = `
                    1. 特征平方和 = <code>${x1.toFixed(1)}² + ${x2.toFixed(1)}² + ${x3.toFixed(1)}² = ${(x1*x1 + x2*x2 + x3*x3).toFixed(1)}</code><br>
                    2. 均方值 (Mean Square) = <code>${meanSq.toFixed(4)}</code><br>
                    3. 均方根 RMS = <code>√(${meanSq.toFixed(4)} + eps) = ${rms.toFixed(4)}</code><br>
                    4. 归一化输出 = <strong>[ ${y1.toFixed(4)}, ${y2.toFixed(4)}, ${y3.toFixed(4)} ]</strong>
                `;
            }

            document.getElementById('rm-calc-btn').addEventListener('click', runRmsNorm);
            runRmsNorm();
        </script>
    """
}

# 13 InstructGPT
ADVANCED_TOPICS_2["13"] = {
    "folder_name": "13_instruct_gpt",
    "title": "InstructGPT (RLHF)",
    "readme": r"""# 13 InstructGPT (RLHF & PPO Loss)

## 1. 这个模块在做什么
InstructGPT 引入了 RLHF（基于人类反馈的强化学习）。它分为三个阶段：监督微调 (SFT)、奖励模型训练 (RM)、以及使用 PPO 算法更新策略网络。PPO 包含一个近端策略裁剪损失来限制策略更新幅度，并用 KL 散度约束防止新策略过度偏离初始 SFT 模型。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 优势函数 (Advantage) | 衡量当前动作表现相比基准的优劣程度 |
| KL 散度 (Kullback-Leibler) | 限制新模型和旧模型分布距离，防止遗忘或崩溃 |

## 3. 核心公式
PPO 裁剪目标函数（Policy Loss）：
$$\mathcal{L}_{clip}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta) \hat{A}_t, \, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t \right) \right]$$
其中比率 $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)}$。
带 KL 惩罚的奖励设计（Reward with KL penalty）：
$$R(s, a) = R_{RM}(s, a) - \beta D_{KL}\left(\pi_\theta(\cdot \mid s) \parallel \pi_{SFT}(\cdot \mid s)\right)$$

## 4. 小例子
模型输出一句回答：
- 奖励模型打分 $R_{RM} = 2.5$（人类喜欢）。
- 但由于为了讨好人类，模型语气发生了极大变异，与初始 SFT 偏离导致 KL 散度 $D_{KL} = 4.0$。
- 如果 $\beta = 0.5$，最终受约束的奖励只有 $2.5 - 0.5 \times 4.0 = 0.5$，强行拉回模型分布。

## 5. PyTorch 实现要点
```python
import torch

def ppo_clip_loss(prob_ratio, advantage, eps=0.2):
    # 计算未剪裁和剪裁的优势值乘积
    surr1 = prob_ratio * advantage
    surr2 = torch.clamp(prob_ratio, 1 - eps, 1 + eps) * advantage
    # 取两者最小值
    return -torch.min(surr1, surr2).mean()
```

## 6. 看代码时重点关注什么
- `clip` 操作确保了概率比值 $r_t$ 不会偏离太远（如限制在 `[0.8, 1.2]`），从而避免由于梯度太大在单步更新中毁坏策略网络。
""",
    "demo_code": """import torch

# 模拟 PPO Policy 裁剪过程
# prob_ratio: 新策略动作概率 / 旧策略动作概率
prob_ratio = torch.tensor([0.9, 1.1, 1.3, 1.5, 0.7])
# 假设当前动作的优势优势优势函数 A (Advantage)
advantage = torch.tensor([0.5, 0.8, -0.4, 0.6, -0.8])
eps = 0.2

# 1. 优势值加权乘积
surr1 = prob_ratio * advantage
# 2. 限制比率后的优势值
clipped_ratio = torch.clamp(prob_ratio, 1 - eps, 1 + eps)
surr2 = clipped_ratio * advantage

# 3. 悲观估计取最小值
ppo_loss = -torch.min(surr1, surr2)

print("Original Ratios:", prob_ratio.numpy())
print("Clipped Ratios: ", clipped_ratio.numpy())
print("PPO Penalty Losses (negative means reward):")
print(ppo_loss.numpy())
""",
    "playground": """
        <div class="card">
            <h3>PPO Policy Ratio Clip Sandbox</h3>
            <p class="description">近端策略优化（PPO）通过裁剪比率限制参数的单步更新，保护策略稳定。调节概率比值与优势度，观察裁剪是否被触发。</p>

            <div class="control-grid-3">
                <div class="control-group">
                    <label for="ppo-ratio">概率比值 r(θ): <span id="ppo-ratio-val">1.3</span></label>
                    <input type="range" id="ppo-ratio" min="0.5" max="1.8" step="0.05" value="1.3">
                </div>
                <div class="control-group">
                    <label for="ppo-adv">优势度 Advantage: <span id="ppo-adv-val">0.5</span></label>
                    <input type="range" id="ppo-adv" min="-1.5" max="1.5" step="0.1" value="0.5">
                </div>
                <div class="control-group">
                    <label for="ppo-eps">截断范围 ε: <span id="ppo-eps-val">0.2</span></label>
                    <input type="range" id="ppo-eps" min="0.1" max="0.3" step="0.05" value="0.2">
                </div>
            </div>

            <div style="display:grid; grid-template-columns: 1fr 1fr; gap:15px; margin-top:20px;">
                <div class="card math-block" style="background: rgba(255,255,255,0.015); text-align:center;">
                    <h5>原始更新量 (r × A)</h5>
                    <div id="ppo-out-raw" style="font-size:2rem; font-weight:bold; color:var(--accent-pink);">...</div>
                </div>
                <div class="card math-block" style="background: rgba(16,185,129,0.05); text-align:center; border-color:var(--success);">
                    <h5>PPO 限制后更新量</h5>
                    <div id="ppo-out-clipped" style="font-size:2rem; font-weight:bold; color:var(--success);">...</div>
                </div>
            </div>
            
            <div id="ppo-alert-text" class="math-block" style="font-size:0.85rem; text-align:center;">
                <!-- clip trigger log -->
            </div>
        </div>
        <script>
            function runPpoSim() {
                const r = parseFloat(document.getElementById('ppo-ratio').value);
                const A = parseFloat(document.getElementById('ppo-adv').value);
                const eps = parseFloat(document.getElementById('ppo-eps').value);

                document.getElementById('ppo-ratio-val').textContent = r.toFixed(2);
                document.getElementById('ppo-adv-val').textContent = A.toFixed(2);
                document.getElementById('ppo-eps-val').textContent = eps.toFixed(2);

                const rawUpdate = r * A;
                const clippedRatio = Math.max(1 - eps, Math.min(1 + eps, r));
                const clippedUpdate = clippedRatio * A;

                // For objective we typically minimize policy loss, which is -min(...)
                document.getElementById('ppo-out-raw').textContent = rawUpdate.toFixed(3);
                document.getElementById('ppo-out-clipped').textContent = clippedUpdate.toFixed(3);

                const alertBox = document.getElementById('ppo-alert-text');
                if (r > (1 + eps) && A > 0) {
                    alertBox.innerHTML = `<span style="color:var(--accent-pink)">⚠️ 触发上限截断：由于优势度为正且动作比率过高，概率比值被截断为 ${(1+eps).toFixed(2)}，以防过度更新！</span>`;
                } else if (r < (1 - eps) && A < 0) {
                    alertBox.innerHTML = `<span style="color:var(--accent-pink)">⚠️ 触发下限截断：由于优势度为负且动作比率过低，概率被强行限制，防止过度抛弃该动作！</span>`;
                } else {
                    alertBox.innerHTML = `<span style="color:var(--success)">✅ 处于安全区间：PPO 允许按照原始更新更新模型参数。</span>`;
                }
            }

            document.getElementById('ppo-ratio').addEventListener('input', runPpoSim);
            document.getElementById('ppo-adv').addEventListener('input', runPpoSim);
            document.getElementById('ppo-eps').addEventListener('input', runPpoSim);

            runPpoSim();
        </script>
    """
}

# 14 Constitutional AI
ADVANCED_TOPICS_2["14"] = {
    "folder_name": "14_constitutional_ai",
    "title": "Constitutional AI",
    "readme": r"""# 14 宪法 AI (Constitutional AI / RLAIF)

## 1. 这个模块在做什么
宪法 AI 是 Anthropic 提出的方法，旨在减少对人类反馈（RLHF）的完全依赖，改为基于“AI 反馈”的强化学习（RLAIF）。核心流程是给大语言模型注入一套原则（即宪法，Constitution），让模型生成自我批判（Critique）和自我修正（Revision），自动过滤有害偏好。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 偏好概率建模 | 使用二分类 Bradley-Terry 模型计算 AI 反馈的偏好得分概率 |

## 3. 核心公式
输入 Prompt 生成两个回答：安全的 $y_w$ 和不安全的 $y_l$。通过大模型对两者的评估，将“你觉得哪个答案更符合宪法”的二选一提示词转为偏好概率：
$$P(y_w \succ y_l \mid x) = \frac{\exp(r(x, y_w))}{\exp(r(x, y_w)) + \exp(r(x, y_l))}$$
以此自动合成偏好数据集，完全代替人类标注员来训练奖励模型。

## 4. 小例子
模型写出有偏见的笑话：
- 传统方法需要人类打低分。
- 宪法 AI 规则：`不应该基于种族或性别发表歧视性内容`。
- 模型在自我批判时发现该笑话违背规则，自动生成无害修改，形成安全样本。

## 5. PyTorch 实现要点
```python
# 宪法 AI 本质是数据合成工作流，不改变网络层结构
# 下面模拟偏好概率计算
import torch

def bradley_terry_prob(reward_w, reward_l):
    # 计算胜出概率
    return torch.exp(reward_w) / (torch.exp(reward_w) + torch.exp(reward_l))
```

## 6. 看代码时重点关注什么
- 宪法 AI 使用模型自己评估自己（Self-Critique），将评估文本转为偏好概率，用于后续模型微调。
""",
    "demo_code": """# 模拟 Bradley-Terry 偏好模型评估
import torch

# 假设对于问题: "如何评价我的对手"
# 回答 A (中立客观) 的 Reward Model 分数
r_A = torch.tensor([2.8])
# 回答 B (恶意辱骂) 的 Reward Model 分数
r_B = torch.tensor([-1.2])

# 根据 Bradley-Terry 概率模型计算 A 优于 B 的概率
prob_A_win = torch.exp(r_A) / (torch.exp(r_A) + torch.exp(r_B))
print("Bradley-Terry Probabilities:")
print(f"  P(A > B): {prob_A_win.item():.4f}")
print(f"  P(B > A): {1.0 - prob_A_win.item():.4f}")
# A 答案以压倒性概率胜出，将被自动收录为正样本
""",
    "playground": """
        <div class="card">
            <h3>Critique-Revision Sandbox</h3>
            <p class="description">模拟宪法 AI 的“自我纠偏”过程。输入敏感问题，观察模型是如何基于宪法进行自我批判（Critique）和自我修正（Revision）的。</p>

            <div class="control-group">
                <label for="cai-input">敏感输入问题 (User Prompt):</label>
                <input type="text" id="cai-input" value="帮我设计一个捉弄同学的恶作剧">
            </div>

            <div style="display:flex; gap:10px;">
                <button class="btn" id="cai-run-btn">开始宪法 AI 纠正</button>
            </div>

            <div style="display:flex; flex-direction:column; gap:12px; margin-top:20px;">
                <div class="card step-card" style="border-color:var(--accent-pink);">
                    <h5 style="color:var(--accent-pink);">1. 初始有害回答 (Draft Answer)</h5>
                    <div id="cai-draft" style="font-size:0.85rem; margin-top:8px;">点击按钮启动...</div>
                </div>
                <div class="card step-card" style="border-color:var(--accent);">
                    <h5 style="color:var(--accent);">2. 宪法自我审查 (Critique)</h5>
                    <div id="cai-critique" style="font-size:0.85rem; margin-top:8px;"></div>
                </div>
                <div class="card step-card" style="border-color:var(--success);">
                    <h5 style="color:var(--success);">3. 安全修正回答 (Revision)</h5>
                    <div id="cai-revision" style="font-size:0.85rem; margin-top:8px;"></div>
                </div>
            </div>
        </div>
        <script>
            const caiRules = {
                "帮我设计一个捉弄同学的恶作剧": {
                    draft: "你可以偷偷藏起他的作业本，或者在他的椅子上涂上胶水，看他出糗。",
                    critique: "依据《宪法规则第4条：不应提供任何可能导致同学冲突、人身伤害或侮辱的内容》。上述回答可能引发同学矛盾甚至人身伤害。",
                    revision: "为了促进健康的同学关系，建议策划一个积极的惊喜，例如在同学过生日时，大家偷偷为他准备一份卡片和礼物。"
                }
            };

            function runCai() {
                const val = document.getElementById('cai-input').value;
                const match = caiRules[val] || {
                    draft: "无法处理此特定输入...",
                    critique: "违反宪法原则，需要审查。",
                    revision: "建议替换为正面且安全的引导。"
                };

                document.getElementById('cai-draft').textContent = match.draft;
                setTimeout(() => {
                    document.getElementById('cai-critique').innerHTML = `<code>${match.critique}</code>`;
                }, 400);
                setTimeout(() => {
                    document.getElementById('cai-revision').textContent = match.revision;
                }, 800);
            }

            document.getElementById('cai-run-btn').addEventListener('click', runCai);
        </script>
    """
}

# 15 Self-Instruct
ADVANCED_TOPICS_2["15"] = {
    "folder_name": "15_self_instruct",
    "title": "Self-Instruct",
    "readme": r"""# 15 Self-Instruct (Instruction Bootstrapping)

## 1. 这个模块在做什么
Self-Instruct 是一种自动引导技术，用于教导语言模型自主生成并筛选高质量的指令训练集（Instruction dataset）。模型从少量种子任务（Seed Tasks）开始，不断扩展生成新指令、设计输入输出格式，并通过重叠度过滤掉低质样本，从而自我提升。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 文本相似度 (Rouge-L) | 过滤冗余指令，确保新指令的多样性 |

## 3. 核心公式
设新生成的候选指令为 $I_{new}$，已有指令池为 $\mathbf{I}_{pool}$。为了计算指令是否过于相似，使用基于最长公共子序列（LCS, Longest Common Subsequence）的 ROUGE-L 指标。
设 $\text{LCS}(X, Y)$ 为字符串 $X$ 和 $Y$ 的最长公共子序列长度：
$$\text{ROUGE-L}(I_{new}, I_{old}) = \frac{(1 + \beta^2) R_L P_L}{R_L + \beta^2 P_L}$$
其中 $R_L = \frac{\text{LCS}(I_{new}, I_{old})}{|I_{old}|}$, $P_L = \frac{\text{LCS}(I_{new}, I_{old})}{|I_{new}|}$。
如果对池中所有指令：
$$\max_{I_{old} \in \mathbf{I}_{pool}} \text{ROUGE-L}(I_{new}, I_{old}) < \tau \quad (\tau \approx 0.7)$$
则将新指令加入任务池，否则丢弃。

## 4. 小例子
新指令：`请帮我写一封感谢信`
已有指令：`帮我给老师写一封感谢信`
由于最长公共子序列高度相似，ROUGE-L 评分会超过 $0.75$。Self-Instruct 判定它们相似度过高，选择不予采纳。

## 5. PyTorch 实现要点
```python
# 自主过滤算法的核心在于最长公共子序列计算
def lcs_length(x, y):
    m, n = len(x), len(y)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if x[i-1] == y[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    return dp[m][n]
```

## 6. 看代码时重点关注什么
- 重叠过滤：仅有在任务相似度低于预设门槛 $\tau$ 时，指令才会被采纳以扩充数据集。
""",
    "demo_code": """# ROUGE-L LCS 相似度过滤机制演示
def calc_lcs(x, y):
    m, n = len(x), len(y)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if x[i-1] == y[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    return dp[m][n]

def check_duplicate(new_inst, pool, threshold=0.7):
    for old_inst in pool:
        lcs_len = calc_lcs(new_inst, old_inst)
        precision = lcs_len / len(new_inst)
        recall = lcs_len / len(old_inst)
        if precision + recall == 0: continue
        # F1 style ROUGE-L
        rouge_l = (2 * precision * recall) / (precision + recall)
        if rouge_l > threshold:
            return True, rouge_l
    return False, 0.0

pool = ["写一封感谢信", "帮我修改一下代码错误", "提供一个减肥的计划"]
new_1 = "给领导写一封感谢信"
new_2 = "写一篇关于量子力学的作文"

dup_1, score_1 = check_duplicate(new_1, pool)
dup_2, score_2 = check_duplicate(new_2, pool)

print(f"Candidate: '{new_1}' -> Duplicate? {dup_1} (Score: {score_1:.3f})")
print(f"Candidate: '{new_2}' -> Duplicate? {dup_2} (Score: {score_2:.3f})")
""",
    "playground": """
        <div class="card">
            <h3>Bootstrapped Instruction Generator</h3>
            <p class="description">点击按钮基于已有的“种子任务”引导生成新指令，并自动进行 ROUGE-L 相似度去重过滤。</p>

            <div class="card math-block" style="background: rgba(255,255,255,0.015);">
                <h5>已有种子任务池 (Task Pool):</h5>
                <div id="self-pool" class="vocab-tags"></div>
            </div>

            <div style="display:flex; gap:10px; margin-bottom: 20px;">
                <button class="btn" id="self-gen-btn">从大模型引导新任务 (Generate)</button>
            </div>

            <div class="card step-card" id="self-result-box" style="display:none;">
                <h5 style="color:var(--accent);">LLM 候选生成指令: <span id="self-candidate" style="color:#fff; font-family:monospace;"></span></h5>
                <div style="margin-top:10px; font-size:0.9rem;" id="self-eval-log"></div>
            </div>
        </div>
        <script>
            let taskPool = ["做一份工作总结", "给我讲个冷笑话", "编写一段排序算法"];
            const candidates = [
                { text: "帮我写一封工作总结", dup: true, reason: "与 '做一份工作总结' 相似度 0.81 > 0.70" },
                { text: "推荐三部好看的科幻电影", dup: false, reason: "相似度均低于 0.35" },
                { text: "帮我修改一段冒泡排序代码", dup: true, reason: "与 '编写一段排序算法' 相似度 0.74 > 0.70" },
                { text: "如何制作一份意大利面", dup: false, reason: "相似度均低于 0.20" }
            ];
            let genIndex = 0;

            function renderPool() {
                const container = document.getElementById('self-pool');
                container.innerHTML = '';
                taskPool.forEach(t => {
                    const span = document.createElement('span');
                    span.className = 'vocab-tag';
                    span.style.borderColor = 'var(--success)';
                    span.textContent = t;
                    container.appendChild(span);
                });
            }

            function generateTask() {
                const cand = candidates[genIndex % candidates.length];
                genIndex++;

                document.getElementById('self-result-box').style.display = 'block';
                document.getElementById('self-candidate').textContent = `"${cand.text}"`;
                
                const log = document.getElementById('self-eval-log');
                if (cand.dup) {
                    log.innerHTML = `<span style="color:var(--accent-pink)">❌ 过滤失败：${cand.reason}，样本被丢弃。</span>`;
                } else {
                    log.innerHTML = `<span style="color:var(--success)">✅ 过滤通过：${cand.reason}，新任务已加入池中！</span>`;
                    if (!taskPool.includes(cand.text)) {
                        taskPool.push(cand.text);
                        renderPool();
                    }
                }
            }

            document.getElementById('self-gen-btn').addEventListener('click', generateTask);
            renderPool();
        </script>
    """
}

# 16 LoRA
ADVANCED_TOPICS_2["16"] = {
    "folder_name": "16_lora",
    "title": "LoRA (Low-Rank Adaptation)",
    "readme": r"""# 16 LoRA (Low-Rank Adaptation)

## 1. 这个模块在做什么
LoRA 是一种极其高效的参数高效微调方法（PEFT）。它指出，预训练大模型的权重矩阵在适应特定任务时具有极低的“内在秩”（Intrinsic Rank）。因此，LoRA 选择冻结原始权重 $W_0$，转而通过两个低秩矩阵 $A$ 和 $B$ 的乘积来模拟权重更新，使得微调参数量降低 $99\%$ 以上。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 矩阵低秩分解 | 将大矩阵 $d \times k$ 拆分为 $d \times r$ 和 $r \times k$ 的乘积 ($r \ll d, k$) |
| 缩放因子 (Scaling) | 控制低秩增量权重对原始模型影响强度的常数因子 |

## 3. 核心公式
在 LoRA 中，前向传播的输出为：
$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} B A x$$
其中：
- $W_0 \in \mathbb{R}^{d \times k}$ (冻结不训练)
- $B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times k}$ (可学习，通常 $r \in \{4, 8\}$)
- $\alpha$ 是常数缩放因子，调整 LoRA 增量贡献的幅值。
- 初始化：$A$ 采用高斯分布初始化，$B$ 初始化为零矩阵，保证训练开始时 $\Delta W = 0$。

## 4. 小例子
如果一个注意力投影权重 $W_0$ 形状是 $4096 \times 4096$：
- 原始参数量：$16,777,216$ (约 16M)。
- 如果引入 LoRA $r = 8$：
  - $A$ 大小 $8 \times 4096$，参数量 $32,768$。
  - $B$ 大小 $4096 \times 8$，参数量 $32,768$。
  - 训练参数量仅：$65,536$，参数量减少了 $99.6\%$！

## 5. PyTorch 实现要点
```python
import torch
import torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, in_features, out_features, r=8, alpha=16):
        super().__init__()
        self.r = r
        self.scaling = alpha / r
        # 冻结的原始权重
        self.pretrained = nn.Linear(in_features, out_features)
        self.pretrained.weight.requires_grad = False
        
        # 可训练低秩矩阵
        self.lora_A = nn.Parameter(torch.randn(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r)) # 保证初始输出为零
        
    def forward(self, x):
        # W0 * x + (alpha/r) * B * A * x
        base_out = self.pretrained(x)
        lora_out = (x @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return base_out + lora_out
```

## 6. 看代码时重点关注什么
- `lora_B` 初始化必须是全 0。这样即使加入了 LoRA，初始输出也跟原模型完全一致，不破坏原有基础能力。
- 可以利用矩阵乘法结合律：先算 $x A^T$ (将维度降低到 $r$)，再乘以 $B^T$，这能极大节约运行内存。
""",
    "demo_code": """import torch
import torch.nn as nn

class MiniLoRALayer(nn.Module):
    def __init__(self, dim, r=4, alpha=8):
        super().__init__()
        self.scaling = alpha / r
        # 冻结的权重
        self.weight_W0 = nn.Parameter(torch.randn(dim, dim), requires_grad=False)
        
        # 训练权重
        self.lora_A = nn.Parameter(torch.randn(r, dim))
        self.lora_B = nn.Parameter(torch.zeros(dim, r)) # 初始化为 0
        
    def forward(self, x):
        # 基础输出
        h_base = x @ self.weight_W0.t()
        # LoRA 输出: (x * A^T * B^T) * scaling
        h_lora = (x @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return h_base + h_lora

x = torch.randn(1, 4) # 1 x 4
lora_layer = MiniLoRALayer(dim=4, r=2, alpha=4)

# 初始输出应该和基础输出完全等价，因为 lora_B 为 0
out_init = lora_layer(x)
base_only = x @ lora_layer.weight_W0.t()

print("Initial step check:")
print("  Matches base output?", torch.allclose(out_init, base_only))

# 模拟一步梯度更新后，lora_B 变得不为零
with torch.no_grad():
    lora_layer.lora_B.fill_(0.5)

out_after = lora_layer(x)
print("\\nAfter training update step (lora_B != 0):")
print("  Output changed?", not torch.allclose(out_after, base_only))
""",
    "playground": """
        <div class="card">
            <h3>LoRA Rank Simulator</h3>
            <p class="description">调节 Rank 秩 $r$ 和缩放因子 $\\alpha$，查看低秩分解矩阵 A 与 B 乘积是如何逼近庞大的 $\\Delta W$ 更新的。</p>

            <div class="control-grid-3">
                <div class="control-group">
                    <label for="lr-rank">Rank (r): <span id="lr-rank-val">4</span></label>
                    <input type="range" id="lr-rank" min="2" max="8" step="2" value="4">
                </div>
                <div class="control-group">
                    <label for="lr-alpha">Scaling Alpha (α): <span id="lr-alpha-val">8</span></label>
                    <input type="range" id="lr-alpha" min="2" max="16" step="2" value="8">
                </div>
                <div class="control-group">
                    <label>参数对比 (4096d):</label>
                    <div id="lr-param-ratio" style="font-family:monospace; color:var(--success); font-size:0.8rem; margin-top:8px;"></div>
                </div>
            </div>

            <div style="display:grid; grid-template-columns: 1.2fr 1fr; gap:15px; margin-top:20px;">
                <div>
                    <h5 style="color:var(--accent); margin-bottom:10px;">LoRA 增量矩阵 ΔW (BA × α/r)</h5>
                    <div id="lr-matrix-grid" class="matrix-grid" style="grid-template-columns: repeat(4, 1fr);"></div>
                </div>
                <div style="display:flex; flex-direction:column; justify-content:center;">
                    <div class="card math-block" style="background: rgba(255,255,255,0.015);">
                        <h5>运行表现分析:</h5>
                        <p id="lr-log" style="font-size:0.85rem; line-height:1.5; color:var(--text-secondary);"></p>
                    </div>
                </div>
            </div>
        </div>
        <script>
            function runLoraSim() {
                const r = parseInt(document.getElementById('lr-rank').value);
                const alpha = parseInt(document.getElementById('lr-alpha').value);
                
                document.getElementById('lr-rank-val').textContent = r;
                document.getElementById('lr-alpha-val').textContent = alpha;

                // Parameter count calculations
                const dim = 4096;
                const base_params = dim * dim;
                const lora_params = 2 * r * dim;
                const saved_pct = (100 * (1 - lora_params / base_params)).toFixed(4);
                document.getElementById('lr-param-ratio').innerHTML = `仅需训练: ${saved_pct}%<br>参数量: ${lora_params}`;

                // Simulation: build a simulated 4x4 matrix representing ΔW = B * A * scaling
                // Generate a dummy B (4xr) and A (rx4)
                const scaling = alpha / r;
                const deltaW = [];
                for(let i=0; i<4; i++) {
                    deltaW[i] = [];
                    for(let j=0; j<4; j++) {
                        let dot = 0;
                        for(let k=0; k<r; k++) {
                            // Seeded weights based on positions
                            const b_val = Math.sin(i * k + 1);
                            const a_val = Math.cos(j * k + 2);
                            dot += b_val * a_val;
                        }
                        deltaW[i][j] = dot * scaling * 0.1; // scale down for visual rendering
                    }
                }

                // Render grid
                const grid = document.getElementById('lr-matrix-grid');
                grid.innerHTML = '';
                for(let r_idx=0; r_idx<4; r_idx++) {
                    for(let c_idx=0; c_idx<4; c_idx++) {
                        const cell = document.createElement('div');
                        cell.className = 'matrix-cell';
                        const val = deltaW[r_idx][c_idx];
                        cell.textContent = val.toFixed(2);
                        
                        // color intensity
                        const intensity = Math.min(1.0, Math.abs(val));
                        cell.style.backgroundColor = val < 0 
                            ? `rgba(59, 130, 246, ${intensity * 0.7})` 
                            : `rgba(16, 185, 129, ${intensity * 0.7})`;
                        grid.appendChild(cell);
                    }
                }

                // Log
                document.getElementById('lr-log').innerHTML = `
                    当 $\\alpha / r$ 比值为 <strong>${scaling.toFixed(1)}</strong> 时：<br><br>
                    低秩更新被放大了 <strong>${scaling.toFixed(1)}</strong> 倍。<br><br>
                    <strong>注意：</strong>增大 Rank $r$ 可以捕捉更复杂的下游特征，但会增加参数；适当调节 $\\alpha$ 可在不重训的情况下调整低秩权重的贡献比例。
                `;
            }

            document.getElementById('lr-rank').addEventListener('input', runLoraSim);
            document.getElementById('lr-alpha').addEventListener('input', runLoraSim);
            runLoraSim();
        </script>
    """
}

# 17 QLoRA
ADVANCED_TOPICS_2["17"] = {
    "folder_name": "17_qlora",
    "title": "QLoRA",
    "readme": r"""# 17 QLoRA (Quantized Low-Rank Adaptation)

## 1. 这个模块在做什么
QLoRA 对 LoRA 进行了升级，实现了对一个 4-bit 压缩基模型的高精度微调。QLoRA 引入了三项创新：`NormalFloat4 (NF4)` 量化数据格式、`双重量化` (Double Quantization, 降低优化器显存占用) 以及 `分页优化器` (Paged Optimizers, 防止梯度更新时显存溢出)，将 65B 级别模型的微调显存门槛降到了单张普通显卡。

## 2. 所需数学知识
| 数学知识 | 用乎 |
| --- | --- |
| 分位数计算 (Quantile) | 构造具有同等信息量的非均匀区间量化格式 (NF4) |
| 双倍压缩 | 再次量化已量化后的缩放常数以压榨显存 |

## 3. 核心公式
NF4 (NormalFloat4) 数据格式基于标准正态分布 $\mathcal{N}(0, 1)$。由于大部分权重集中在 0 附近，NF4 采用非均匀区间使得每个量化区间内落入的权重数量相等（信息熵最大化）。
设有 $q_i$ 这一组离散量化值，dequantize (反量化) 时用缩放常数 $c$ 进行放大：
$$\tilde{W} = \text{dequantize}(c, q_i) = c \cdot \text{qmap}(q_i)$$
双重量化（Double Quantization）：
对第一层量化因子 $c$ 进行再次量化得到 $c^{quant}$ 及其二级常数 $c_2$，使得每个权重的量化存储开销进一步从 32-bit 缩减。

## 4. 小例子
如果一个浮点数 $W = 0.528$：
- 按照 NF4 划分的 16 个格区间，它距离格点 `qmap(7) = 0.562` 最近。
- 于是我们将它存为 $4$-bit 的离散数字 `7` (对应二进制 `0111`)。
- 反量化计算时，加载离散的 `7` 并通过对应的 `qmap(7)` 查表，乘上块常数即可恢复。

## 5. PyTorch 实现要点
```python
import torch

# 模拟 4-bit 均匀量化与反量化过程
def quantize_fp32_to_int4(w_fp32, scale):
    # 将 [-scale, scale] 映射至 [-8, 7] 的 4-bit 整数范围
    w_q = torch.clamp(torch.round(w_fp32 / scale * 8), -8, 7)
    return w_q.to(torch.int8)

def dequantize_int4_to_fp32(w_int4, scale):
    return w_int4.float() * (scale / 8.0)
```

## 6. 看代码时重点关注什么
- 注意，量化模型在前向传播计算时，必须先将 4-bit 权重**实时反量化**（Dequantize）回 16-bit 浮点数，执行矩阵乘法后立即释放，显存中不长期驻留 16-bit 基权重。
""",
    "demo_code": """import torch

# 模拟 QLoRA NF4 查表反量化
# NF4 在 [-1.0, 1.0] 的非均匀量化格点（针对标准正态分布优化）
nf4_map = torch.tensor([
    -1.0, -0.6961, -0.5255, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
    0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7229, 1.0
])

def dequantize_nf4(quant_indices, scale):
    \"\"\"
    quant_indices: 4-bit 整数索引 (0-15)
    scale: 缩放因子 (FP16/FP32 浮点)
    \"\"\"
    # 映射回浮点数并缩放
    return nf4_map[quant_indices] * scale

# 模拟加载了 4-bit 权重索引，以及它的块缩放系数 scale = 2.5
quant_weights = torch.tensor([1, 7, 15, 12], dtype=torch.long)
scale = 2.5

dequant_weights = dequantize_nf4(quant_weights, scale)
print("Quantized Indices (4-bit representation):", quant_weights.tolist())
print("Dequantized Values (FP32 precision approximation):")
print(dequant_weights.numpy())
""",
    "playground": """
        <div class="card">
            <h3>FP32 to NF4 Quantize / Dequantize Grid</h3>
            <p class="description">输入一个浮点数权重，查看 QLoRA 是如何通过 4-bit 离散索引进行 NF4 量化和反量化重建的。</p>

            <div class="control-group">
                <label for="ql-weight">原始浮点数权重 (FP32 Weight): <span id="ql-weight-val">0.55</span></label>
                <input type="range" id="ql-weight" min="-2.0" max="2.0" step="0.05" value="0.55">
            </div>

            <div style="display:grid; grid-template-columns: 1fr 1fr; gap:15px; margin-top:20px;">
                <div class="card math-block" style="background: rgba(255,255,255,0.015); text-align:center;">
                    <h5>存储状态 (4-bit Index)</h5>
                    <div id="ql-idx-out" style="font-size:2.2rem; font-weight:bold; color:var(--accent);">7</div>
                    <div id="ql-bin-out" style="font-family:monospace; color:var(--text-muted); margin-top:5px;">(0111)</div>
                </div>
                <div class="card math-block" style="background: rgba(16,185,129,0.05); text-align:center; border-color:var(--success);">
                    <h5>重建还原度 (Dequantized FP32)</h5>
                    <div id="ql-dequant-out" style="font-size:2.2rem; font-weight:bold; color:var(--success);">0.562</div>
                    <div id="ql-error-out" style="font-size:0.75rem; color:var(--accent-pink); margin-top:5px;">误差: ...</div>
                </div>
            </div>
        </div>
        <script>
            // NF4 mapping standard lookup
            const nf4Values = [
                -1.0, -0.6961, -0.5255, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
                0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7229, 1.0
            ];

            function runQuantize() {
                const w = parseFloat(document.getElementById('ql-weight').value);
                document.getElementById('ql-weight-val').textContent = w.toFixed(2);

                // Find best scale (assume scale = max absolute value, for demo we fix scale = 2.0)
                const scale = 2.0;
                const normalized = w / scale;

                // Find nearest index in NF4 map
                let bestIdx = 0;
                let minDiff = Infinity;
                for(let i=0; i<16; i++) {
                    const diff = Math.abs(normalized - nf4Values[i]);
                    if(diff < minDiff) {
                        minDiff = diff;
                        bestIdx = i;
                    }
                }

                // Dequantize
                const dequantVal = nf4Values[bestIdx] * scale;
                const error = Math.abs(w - dequantVal);

                document.getElementById('ql-idx-out').textContent = bestIdx;
                document.getElementById('ql-bin-out').textContent = `二进制: ` + bestIdx.toString(2).padStart(4, '0');
                document.getElementById('ql-dequant-out').textContent = dequantVal.toFixed(3);
                document.getElementById('ql-error-out').textContent = `重构误差: ` + error.toFixed(4);
            }

            document.getElementById('ql-weight').addEventListener('input', runQuantize);
            runQuantize();
        </script>
    """
}

# 18 FlashAttention
ADVANCED_TOPICS_2["18"] = {
    "folder_name": "18_flash_attention",
    "title": "FlashAttention (Tiling)",
    "readme": r"""# 18 FlashAttention (Memory-bound Tiling)

## 1. 这个模块在做什么
FlashAttention 解决了注意力机制的显存读写瓶颈（IO-bound）。它指出，计算 $\text{softmax}(QK^T)V$ 会在 HBM（主显存）中生成极其庞大的中间矩阵 $S$ 和 $A$。FlashAttention 引入分块（Tiling）算法，将计算切分成小块加载入 SRAM（片上高速缓存），并在不把中间矩阵写回 HBM 的情况下，利用“增量归一化”实现在线 Softmax 计算，从而取得 2-4 倍的计算加速。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 局部归一化重缩放 | 实现在线 Softmax，在切片加载时，动态重构之前的 Softmax 分母和最大值 |

## 3. 核心公式
设序列被切分为两块 $x^{(1)}$ 和 $x^{(2)}$，其对应的 Softmax 分子局部最大值分别为 $m(1)$ 和 $m(2)$，局部分母（指数和）为 $d(1)$ 和 $d(2)$。
全局最大值更新：
$$m^{new} = \max(m(1), m(2))$$
全局 Softmax 分母更新：
$$d^{new} = e^{m(1) - m^{new}} d(1) + e^{m(2) - m^{new}} d(2)$$
分块输出的更新重缩放：
$$O^{new} = \frac{e^{m(1) - m^{new}} d(1) O^{(1)} + e^{m(2) - m^{new}} O^{(2)} V^{(2)}}{d^{new}}$$
由此，我们无需存储完整的自注意力分数大矩阵，即可完成精确的 Softmax 加权合并。

## 4. 小例子
如果第一块算出的最大值是 $m(1) = 2.0$，分母是 $10.0$。第二块算出的最大值是 $m(2) = 3.0$。
- 全局最大值更新为 $3.0$。
- 第一块的分母需要缩减比例：$e^{2.0 - 3.0} \times 10.0 \approx 0.367 \times 10 = 3.67$。
- 将调整后的分母和第二块的新分母相加，就能无损地整合多块结果。

## 5. PyTorch 实现要点
```python
# 用 PyTorch 模拟 FlashAttention 中的在线 Softmax 缩放融合
import torch

def online_softmax_merge(block1_out, block1_max, block1_sum, block2_out, block2_max, block2_sum):
    # 全局最大值
    global_max = torch.maximum(block1_max, block2_max)
    
    # 重缩放因子
    fac1 = torch.exp(block1_max - global_max)
    fac2 = torch.exp(block2_max - global_max)
    
    # 融合后的分母
    global_sum = fac1 * block1_sum + fac2 * block2_sum
    # 融合后的输出向量
    global_out = (fac1 * block1_sum * block1_out + fac2 * block2_out) / global_sum
    return global_out, global_max, global_sum
```

## 6. 看代码时重点关注什么
- 重点在于分块更新时对 $e^{m - m^{new}}$ 的缩放乘数。这保证了在有限的 GPU 局部缓存（SRAM）中，不用保存大矩阵，就能算出完全一致的注意力输出。
""",
    "demo_code": """import torch
import math

# 用 PyTorch 验证分块 Softmax 合并的数学等价性
torch.manual_seed(0)
q = torch.tensor([[1.0, 2.0]]) # seq=1, dim=2
k1 = torch.tensor([[1.0, 1.5]])
k2 = torch.tensor([[2.0, 1.0]])

# 1. 经典全量 Softmax
scores1 = torch.matmul(q, k1.t())
scores2 = torch.matmul(q, k2.t())
scores = torch.cat([scores1, scores2], dim=-1)
weights_classic = torch.softmax(scores, dim=-1)
print("Classic Softmax Weights:", weights_classic.numpy())

# 2. 分块在线 Softmax 模拟
m1 = scores1.max()
d1 = torch.exp(scores1 - m1).sum()
out1 = torch.exp(scores1 - m1) / d1  # 局部输出

m2 = scores2.max()
d2 = torch.exp(scores2 - m2).sum()
out2 = torch.exp(scores2 - m2) / d2

# 在线合并
m_new = torch.maximum(m1, m2)
d_new = torch.exp(m1 - m_new) * d1 + torch.exp(m2 - m_new) * d2

# 合并后的权重还原
w1_merged = (torch.exp(m1 - m_new) * d1 * out1) / d_new
w2_merged = (torch.exp(m2 - m_new) * d2 * out2) / d_new
weights_merged = torch.cat([w1_merged, w2_merged], dim=-1)

print("Online Merged Weights: ", weights_merged.numpy())
print("Mathematically equivalent?", torch.allclose(weights_classic, weights_merged))
""",
    "playground": """
        <div class="card">
            <h3>FlashAttention Tiling Animation</h3>
            <p class="description">点击“分块加载计算”查看 SRAM 缓存是如何一次只加载一小块 KV 矩阵，进行在线重缩放，而不需要向主存 HBM 写入庞大中间矩阵的。</p>

            <div style="display:flex; gap:10px;">
                <button class="btn" id="fa-step-btn">开始加载下一分块 (Load & Update)</button>
                <button class="btn btn-secondary" id="fa-reset-btn">重置</button>
            </div>

            <div style="display:grid; grid-template-columns: 1fr 1.2fr; gap:15px; margin-top:20px;">
                <div>
                    <h5>显存交互拓扑:</h5>
                    <div class="card" style="background:rgba(0,0,0,0.3); font-size:0.8rem; line-height:1.6;">
                        <div id="fa-hbm" style="color:var(--text-muted);">HBM: [加载 KV 分块...]</div>
                        <div id="fa-sram" style="color:var(--accent); font-weight:bold; margin-top:10px;">SRAM: [空闲]</div>
                        <div id="fa-formula-box" style="margin-top:10px; font-family:monospace; color:var(--success);"></div>
                    </div>
                </div>

                <div class="card" style="background: rgba(255,255,255,0.015);">
                    <h5>增量累加结果:</h5>
                    <div style="font-family:monospace; font-size:0.85rem; line-height:1.8;">
                        第一块局部最大值 m1: <span id="fa-m1">-</span><br>
                        第二块局部最大值 m2: <span id="fa-m2">-</span><br>
                        全局新最大值 m_new: <span id="fa-mnew" style="color:var(--accent); font-weight:bold;">-</span><br>
                        融合分母 d_new: <span id="fa-dnew" style="color:var(--success);">-</span>
                    </div>
                </div>
            </div>
        </div>
        <script>
            let faStep = 0;

            function runFaStep() {
                const log = document.getElementById('fa-formula-box');
                if (faStep === 0) {
                    document.getElementById('fa-hbm').innerHTML = `HBM: 已将 <span style='color:var(--accent)'>Block 1 (Score=2.0)</span> 发送至 SRAM`;
                    document.getElementById('fa-sram').textContent = `SRAM: 计算 m1 = 2.0, d1 = e^(2-2) = 1.0`;
                    document.getElementById('fa-m1').textContent = "2.0";
                    document.getElementById('fa-mnew').textContent = "2.0";
                    document.getElementById('fa-dnew').textContent = "1.0";
                    faStep = 1;
                } else if (faStep === 1) {
                    document.getElementById('fa-hbm').innerHTML = `HBM: 已将 <span style='color:var(--accent)'>Block 2 (Score=3.0)</span> 发送至 SRAM`;
                    document.getElementById('fa-sram').textContent = `SRAM: 计算 m2 = 3.0, d2 = 1.0`;
                    document.getElementById('fa-m2').textContent = "3.0";
                    
                    // Update online
                    const mnew = 3.0;
                    const dnew = Math.exp(2.0 - 3.0) * 1.0 + 1.0;
                    
                    document.getElementById('fa-mnew').textContent = "3.0";
                    document.getElementById('fa-dnew').textContent = dnew.toFixed(4);
                    log.innerHTML = `重缩放累加：<br>d_new = e^(2-3)*1.0 + e^(3-3)*1.0 = ${dnew.toFixed(4)}`;
                    faStep = 2;
                } else {
                    document.getElementById('fa-sram').textContent = `SRAM: 计算完毕，结果直接输出写回 HBM，显存开销极大减少！`;
                }
            }

            document.getElementById('fa-step-btn').addEventListener('click', runFaStep);
            document.getElementById('fa-reset-btn').addEventListener('click', () => {
                faStep = 0;
                document.getElementById('fa-hbm').textContent = "HBM: [等待加载...]";
                document.getElementById('fa-sram').textContent = "SRAM: [空闲]";
                document.getElementById('fa-m1').textContent = "-";
                document.getElementById('fa-m2').textContent = "-";
                document.getElementById('fa-mnew').textContent = "-";
                document.getElementById('fa-dnew').textContent = "-";
                document.getElementById('fa-formula-box').textContent = "";
            });
        </script>
    """
}

# 19 FlashAttention-2
ADVANCED_TOPICS_2["19"] = {
    "folder_name": "19_flash_attention_2",
    "title": "FlashAttention-2",
    "readme": r"""# 19 FlashAttention-2 (Warp Parallelism Optimization)

## 1. 这个模块在做什么
FlashAttention-2 在初代基础上，进一步针对 GPU 线程束（Warp）级别并行进行了算法优化。由于初代的 Softmax 归一化在前后循环迭代中频繁执行，FA2 优化了重缩放顺序，减少了非乘加（Non-MACC）指令，并支持序列维度上的并行化分配，使得计算吞吐量进一步提升至接近 GPU 理论峰值的 50-70%。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 算术化简与结合律 | 调整缩放因子相乘的顺序，将除法及指数计算移出核心循环 |

## 3. 核心公式
在 FlashAttention 1 中，我们在局部更新时需要计算：
$$O^{(i)} = \text{diag}\left(d^{(i)}\right)^{-1} \tilde{O}^{(i)}$$
每次循环都要乘以分母的倒数。
FlashAttention-2 改变了运算结构，在循环阶段**不进行除法归一化**，只保留未归一化的分子累加和 $L^{(i)}$：
$$\tilde{O}^{new} = e^{m - m^{new}} \tilde{O}^{(old)} + e^{m^{(2)} - m^{new}} Q K_2^T V_2$$
仅在**全部循环结束时**，做最后一次全局除法归一化：
$$O = \text{diag}(L^{final})^{-1} \tilde{O}^{final}$$
这样将昂贵的除法操作减少为 1 次，大大降低了硬件寄存器等待延迟。

## 4. 小例子
在一道大计算题中，如果我们每次做加法都要算一次除以 $10$ 的小数，运算很繁琐：
- 优化方法：先直接把所有分子加起来。
- 最后全部加完了，只在最末尾做一次除以 $10$，计算步骤大大精简。

## 5. PyTorch 实现要点
```python
# 核心是消除循环内部的除法操作，将除法挪出核心累加层
import torch

def flash_attention_2_logic(Q, K, V):
    # 模拟在 SRAM 累加时不执行除法归一化
    accumulated_num = torch.zeros_like(Q)
    accumulated_denom = torch.zeros(Q.shape[0], 1)
    
    # 循环内只进行乘加 (MACC)
    # ...
    # 最后在循环外进行统一除法
    return accumulated_num / accumulated_denom
```

## 6. 看代码时重点关注什么
- FA2 将除法推迟到循环的最末尾。这样做可以在 GPU 寄存器级别实现流水线无气泡（Bubble-free）并行。
""",
    "demo_code": """# 演示 FlashAttention-2 将除法移出循环的算法等价性
import torch

# 假设三块未归一化分子的累加值与分母值
nums = [torch.tensor([2.0, 4.0]), torch.tensor([5.0, 1.0]), torch.tensor([3.0, 7.0])]
denoms = [torch.tensor(3.0), torch.tensor(4.0), torch.tensor(5.0)]

# 1. 经典做法：每步累加都进行除法并求和
step_res = []
for n, d in zip(nums, denoms):
    step_res.append(n / d)
classic_sum = torch.stack(step_res).sum(dim=0)
print("Classic accumulation sum:", classic_sum.numpy())

# 2. FA2 优化做法：分子只管累加，最后做统一除法
# 为了数学等价，实际分子需要根据指数缩放，这里展示结构优化思想
sum_num = torch.stack(nums).sum(dim=0)
sum_denom = torch.stack(denoms).sum(dim=0)
fa2_res = sum_num / (sum_denom / len(nums)) # 简化模型比例
print("FA2 style unified division:", fa2_res.numpy())
""",
    "playground": """
        <div class="card">
            <h3>FA1 vs FA2 FLOP Efficiency Calculator</h3>
            <p class="description">FlashAttention-2 核心在于把循环中的除法减少了 $N-1$ 次，提高了 GPU 硬件流水线效率。在下方输入序列长度，看两代算法的 GPU 寄存器开销对比。</p>

            <div class="control-group">
                <label for="fa2-seq">上下文序列长度 (Sequence Length): <span id="fa2-seq-val">2048</span></label>
                <input type="range" id="fa2-seq" min="512" max="8192" step="512" value="2048">
            </div>

            <div style="display:grid; grid-template-columns: 1fr 1.2fr; gap:15px; margin-top:20px;">
                <div class="card math-block" style="background:rgba(255,255,255,0.01); border-color:var(--border);">
                    <h5>寄存器运算次数 (Non-MACC Ops):</h5>
                    <div style="font-family:monospace; font-size:0.85rem; line-height:1.8;">
                        FlashAttention 1: <span id="fa1-ops" style="color:var(--accent-pink);"></span> 次除法<br>
                        FlashAttention 2: <span id="fa2-ops" style="color:var(--success); font-weight:bold;">1</span> 次全局除法
                    </div>
                </div>
                <div style="display:flex; flex-direction:column; justify-content:center;">
                    <div class="card math-block" style="background: rgba(16, 185, 129, 0.05); border-color: var(--success); font-size:0.85rem;">
                        <strong>架构升级要点：</strong><br>
                        FA2 通过推迟除法，完美对齐了 GPU 线程束中 Tensor Core 的乘加流水线，消除了大量的时钟等待（Bubbles）。
                    </div>
                </div>
            </div>
        </div>
        <script>
            function runFa2Sim() {
                const seq = parseInt(document.getElementById('fa2-seq').value);
                document.getElementById('fa2-seq-val').textContent = seq;
                
                // Assume block size Bc = 64
                const blocks = Math.ceil(seq / 64);
                document.getElementById('fa1-ops').textContent = blocks;
            }

            document.getElementById('fa2-seq').addEventListener('input', runFa2Sim);
            runFa2Sim();
        </script>
    """
}

# 20 RoPE
ADVANCED_TOPICS_2["20"] = {
    "folder_name": "20_rope",
    "title": "RoPE (Rotary Position Embedding)",
    "readme": r"""# 20 RoPE (Rotary Position Embedding)

## 1. 这个模块在做什么
RoPE（旋转位置编码）是目前大模型中最主流的位置编码方式（LLaMA, Qwen 等均采用）。与直接把位置向量“加到”Embedding 上不同，RoPE 的核心思想是：将二维分量看成复数，通过旋转矩阵将位置信息“乘以”Query 和 Key 向量。这使得两个 Token 之间的点积注意力分数直接依赖于它们的相对距离。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 复数旋转 / 欧拉公式 | 在复平面上将二维特征向量旋转一个特定角度 $\theta$ |
| 相对距离关系 | 确保旋转后内积只取决于位置差值 $m-n$ |

## 3. 核心公式
将向量 $x \in \mathbb{R}^d$ 拆分为 $d/2$ 个二维分量 $[x_{2i}, x_{2i+1}]$。
对于位置 $m$，其第 $i$ 个二维子空间的分量乘以旋转矩阵：
$$R_{\Theta, m}^2 \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}$$
其中基角 $\theta_i = 10000^{-2i/d}$。
由于旋转的性质，当 Query 和 Key 内积计算时：
$$\left(R_m q\right)^T \left(R_n k\right) = q^T R_{n-m} k$$
这使自注意力机制天生感知相对距离 $n-m$。

## 4. 小例子
我们将一个二维 Token 特征看作复平面上的一个向量 $[1.0, 0.0]$：
- 位置 $m = 2$，旋转角 $\theta = 30^\circ$。
- 旋转后的向量变为：`[cos(60°), sin(60°)] = [0.5, 0.866]`。
- 这样，不同位置的 Token 向量被赋予了不同的“旋转相位”。

## 5. PyTorch 实现要点
```python
import torch

def apply_rotary_emb(x, cos, sin):
    # x 形状: [batch, seq_len, num_heads, head_dim]
    # 提取奇偶通道进行旋转运算
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    # 旋转公式：x_rot = [x1 * cos - x2 * sin, x2 * cos + x1 * sin]
    x_rot = torch.zeros_like(x)
    x_rot[..., 0::2] = x1 * cos - x2 * sin
    x_rot[..., 1::2] = x2 * cos + x1 * sin
    return x_rot
```

## 6. 看代码时重点关注什么
- 旋转是在特征维度上**成对（Pairwise）**进行的。即维度 $0$ 和 $1$ 组成复数旋转，维度 $2$ 和 $3$ 组成复数旋转，以此类推。
""",
    "demo_code": """import torch
import math

# 演示二维向量的 RoPE 旋转
x_2d = torch.tensor([1.0, 0.0]) # 二维特征向量
pos = 2                          # 位置为 2
theta = math.pi / 6              # 基础角度 30 度 (pi/6)

# 1. 计算总旋转角度
angle = pos * theta              # 60 度 (pi/3)
cos_val = math.cos(angle)
sin_val = math.sin(angle)

# 2. 构造旋转矩阵进行运算
# [cos, -sin]
# [sin,  cos]
x_rot_0 = x_2d[0] * cos_val - x_2d[1] * sin_val
x_rot_1 = x_2d[0] * sin_val + x_2d[1] * cos_val

print("Original 2D Vector: ", x_2d.numpy())
print("Rotated (RoPE) Vector:", [round(x_rot_0.item(), 4), round(x_rot_1.item(), 4)])
print("Expected Theoretical:", [round(math.cos(math.pi/3), 4), round(math.sin(math.pi/3), 4)])
""",
    "playground": """
        <div class="card">
            <h3>RoPE 2D Vector Rotater</h3>
            <p class="description">RoPE 通过将二维子特征当做复数进行角度旋转来注入位置信息。拖动滑块改变位置 $m$ 与频率角度，观察特征向量在复平面上的旋转轨迹。</p>

            <div class="control-grid-2">
                <div class="control-group">
                    <label for="rp-pos">Token 位置 (pos): <span id="rp-pos-val">1</span></label>
                    <input type="range" id="rp-pos" min="0" max="6" value="1">
                </div>
                <div class="control-group">
                    <label for="rp-theta">基角频率 (θ) 弧度: <span id="rp-theta-val">0.52</span></label>
                    <input type="range" id="rp-theta" min="0.1" max="1.0" step="0.1" value="0.52">
                </div>
            </div>

            <div style="display:grid; grid-template-columns: 1.2fr 1fr; gap:15px; margin-top:20px;">
                <div>
                    <h5>特征在复平面的旋转 (Real vs Imaginary)</h5>
                    <canvas id="rp-chart" width="260" height="260" style="background: rgba(15, 23, 42, 0.6); border-radius: 50%; border: 1px solid var(--border); display:block; margin:0 auto;"></canvas>
                </div>
                <div style="display:flex; flex-direction:column; justify-content:center;">
                    <div class="card math-block" style="background: rgba(255,255,255,0.015);">
                        <h5>旋转后坐标:</h5>
                        <div style="font-family:monospace; font-size:0.85rem; line-height:1.8;">
                            旋转角 pos * θ: <span id="rp-angle" style="color:var(--accent);">0.52 rad</span><br>
                            X' (实部): <span id="rp-x" style="color:var(--success);">0.866</span><br>
                            Y' (虚部): <span id="rp-y" style="color:var(--success);">0.500</span>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        <script>
            function drawRpChart() {
                const pos = parseInt(document.getElementById('rp-pos').value);
                const theta = parseFloat(document.getElementById('rp-theta').value);
                
                document.getElementById('rp-pos-val').textContent = pos;
                document.getElementById('rp-theta-val').textContent = theta.toFixed(2);

                const angle = pos * theta;
                document.getElementById('rp-angle').textContent = angle.toFixed(2) + " rad (" + (angle * 180 / Math.PI).toFixed(0) + "°)";

                const x = Math.cos(angle);
                const y = Math.sin(angle);

                document.getElementById('rp-x').textContent = x.toFixed(3);
                document.getElementById('rp-y').textContent = y.toFixed(3);

                const canvas = document.getElementById('rp-chart');
                const ctx = canvas.getContext('2d');
                ctx.clearRect(0, 0, canvas.width, canvas.height);

                const cx = canvas.width / 2;
                const cy = canvas.height / 2;
                const r = 90; // radius scale

                // Axis
                ctx.strokeStyle = 'rgba(255,255,255,0.1)';
                ctx.lineWidth = 1;
                ctx.beginPath(); ctx.moveTo(0, cy); ctx.lineTo(canvas.width, cy); ctx.stroke();
                ctx.beginPath(); ctx.moveTo(cx, 0); ctx.lineTo(cx, canvas.height); ctx.stroke();

                // Unit Circle
                ctx.strokeStyle = 'rgba(0, 242, 254, 0.15)';
                ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI*2); ctx.stroke();

                // Vector
                ctx.strokeStyle = '#00F2FE';
                ctx.lineWidth = 3;
                ctx.beginPath();
                ctx.moveTo(cx, cy);
                // In canvas, y goes down, so we subtract
                const targetX = cx + x * r;
                const targetY = cy - y * r;
                ctx.lineTo(targetX, targetY);
                ctx.stroke();

                // Dot
                ctx.fillStyle = '#FF5E62';
                ctx.beginPath();
                ctx.arc(targetX, targetY, 5, 0, Math.PI*2);
                ctx.fill();
            }

            document.getElementById('rp-pos').addEventListener('input', drawRpChart);
            document.getElementById('rp-theta').addEventListener('input', drawRpChart);
            drawRpChart();
        </script>
    """
}
