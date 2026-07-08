# -*- coding: utf-8 -*-
# Advanced Chapters data for topics 21 to 30

ADVANCED_TOPICS_3 = {}

# 21 ALiBi
ADVANCED_TOPICS_3["21"] = {
    "folder_name": "21_alibi",
    "title": "ALiBi Positional Encoding",
    "readme": r"""# 21 ALiBi (Attention with Linear Biases)

## 1. 这个模块在做什么
ALiBi 是一种不使用位置 Embedding 的相对位置编码方法。它直接在自注意力得分矩阵中引入一个随距离递增而呈线性增加的惩罚因子。这为模型提供了非常强大的“上下文长度外推”能力，即模型可以在短上下文上训练，并在长数倍的上下文中直接运行。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 矩阵指数衰减 | 衰减斜率 $m$ 通常采用等比级数进行分配，使每个头有不同的相对敏感度 |

## 3. 核心公式
注意力得分计算公式：
$$\text{Score}_{i, j} = \frac{q_i k_j^T}{\sqrt{d_k}} - m \cdot (i - j)$$
其中相对位置差为 $i - j$（针对因果遮码，这里 $i \geq j$）。
对于有 $H$ 个注意力头的模型，第 $h$ 个头的衰减斜率 $m_h$ 分配如下：
如果 $H$ 是 2 的幂：
$$m_h = 2^{-\frac{8h}{H}}$$
如果不是 2 的幂，则取两组等比级数合并，控制斜率的范围在 $[2^{-8}, 2^{-1}]$ 之间。

## 4. 小例子
设某个头的斜率 $m = 0.5$：
- 计算第三个字 ($i=2$) 对第一个字 ($j=0$) 的关联得分时，由于距离 $i-j=2$，原始点积得分被强行减去 $0.5 \times 2 = 1.0$。
- 这项固定惩罚不受特征向量大小影响，使得即使输入文本变得非常长，较远位置的噪点也不会破坏模型的注意力基础分布。

## 5. PyTorch 实现要点
```python
import torch

def get_alibi_slope_matrix(seq_len, num_heads):
    # 计算斜率
    slopes = torch.tensor([2**(-8.0 * h / num_heads) for h in range(1, num_heads + 1)])
    # 构造相对距离下三角矩阵
    pos_i = torch.arange(seq_len).unsqueeze(1)
    pos_j = torch.arange(seq_len).unsqueeze(0)
    relative_dist = pos_i - pos_j
    # 仅保留下三角
    relative_dist = torch.tril(relative_dist)
    # [num_heads, seq_len, seq_len]
    return -slopes.unsqueeze(1).unsqueeze(2) * relative_dist.unsqueeze(0)
```

## 6. 看代码时重点关注什么
- ALiBi 不需要生成和维护位置 embedding 向量，它没有参数，直接通过数学公式确定，推理速度非常快。
""",
    "demo_code": """import torch
import torch.nn.functional as F

seq_len = 4
num_heads = 4
d_k = 2

# 1. 模拟 Q 和 K 点积结果
scores = torch.randn(num_heads, seq_len, seq_len)

# 2. 计算 4 个头的斜率
slopes = torch.tensor([2**(-8.0 * h / num_heads) for h in range(1, num_heads + 1)])
print("Head slopes m:", slopes.numpy())

# 3. 构造相对位置差矩阵 (Causal)
pos_i = torch.arange(seq_len).unsqueeze(1)
pos_j = torch.arange(seq_len).unsqueeze(0)
rel_dist = torch.clamp(pos_i - pos_j, min=0) # 模拟下三角距离

# 4. 生成 ALiBi 线性惩罚
alibi_penalty = -slopes.unsqueeze(1).unsqueeze(2) * rel_dist.unsqueeze(0)

# 5. 加到 Scores 矩阵上
final_scores = scores + alibi_penalty
weights = F.softmax(final_scores, dim=-1)

print("\\nALiBi Penalty for Head 0 (slope = 0.25):\\n", alibi_penalty[0].numpy())
print("\\nFinal weights for Head 0:\\n", weights[0].detach().numpy())
""",
    "playground": """
        <div class="card">
            <h3>ALiBi Head Attenuation Matrix</h3>
            <p class="description">ALiBi 对不同注意力头应用不同的衰减斜率。在下方选择不同的注意力头索引，查看不同的距离惩罚偏置效果。</p>
            
            <div class="control-group">
                <label for="alibi-head-select">选择注意力头 (Head Index):</label>
                <select id="alibi-head-select">
                    <option value="0.25">Head 1 (m = 0.250)</option>
                    <option value="0.0625">Head 2 (m = 0.063)</option>
                    <option value="0.0156">Head 3 (m = 0.016)</option>
                    <option value="0.0039">Head 4 (m = 0.004)</option>
                </select>
            </div>

            <div style="display:grid; grid-template-columns: 1.2fr 1fr; gap:15px; margin-top:20px;">
                <div>
                    <h5 style="color:var(--accent); margin-bottom:10px;">ALiBi 偏置权重矩阵 (4 x 4)</h5>
                    <div id="alibi-grid-detail" class="matrix-grid" style="grid-template-columns: repeat(4, 1fr);"></div>
                </div>
                <div style="display:flex; flex-direction:column; justify-content:center;">
                    <div class="card math-block" style="background: rgba(255,255,255,0.015);">
                        <h5>斜率分析:</h5>
                        <p id="alibi-head-log" style="font-size:0.85rem; line-height:1.5; color:var(--text-secondary);"></p>
                    </div>
                </div>
            </div>
        </div>
        <script>
            function renderAlibiHead() {
                const m = parseFloat(document.getElementById('alibi-head-select').value);
                const grid = document.getElementById('alibi-grid-detail');
                grid.innerHTML = '';

                for(let r=0; r<4; r++) {
                    for(let c=0; c<4; c++) {
                        const dist = r >= c ? (r - c) : 0;
                        const penalty = -m * dist;
                        const cell = document.createElement('div');
                        cell.className = 'matrix-cell';
                        cell.innerHTML = `<strong>${penalty.toFixed(3)}</strong><br><span style="font-size:0.65rem; color:var(--text-muted);">d=${dist}</span>`;
                        
                        const intensity = Math.min(1.0, dist * m);
                        cell.style.backgroundColor = `rgba(239, 68, 68, ${intensity * 0.35})`;
                        grid.appendChild(cell);
                    }
                }

                document.getElementById('alibi-head-log').innerHTML = `
                    当前注意力头斜率为：<code>${m.toFixed(4)}</code>。<br><br>
                    当相对距离 $d=3$ 时，最大惩罚量为：<code>-${(m*3).toFixed(3)}</code>。<br><br>
                    <strong>注意：</strong>斜率越大的头对距离敏感度越高，会快速切断长距离依赖；斜率极小的头惩罚微弱，适合处理超长上下文连接。
                `;
            }

            document.getElementById('alibi-head-select').addEventListener('change', renderAlibiHead);
            renderAlibiHead();
        </script>
    """
}

# 22 MQA
ADVANCED_TOPICS_3["22"] = {
    "folder_name": "22_mqa",
    "title": "MQA (Multi-Query Attention)",
    "readme": r"""# 22 MQA (Multi-Query Attention)

## 1. 这个模块在做什么
MQA 是多查询注意力机制。在传统的 MHA 中，每一个 Head 都有各自独立的 Query, Key, Value 权重矩阵。为了缩减自回归解码（Autoregressive decoding）过程中的 KV Cache 显存占用并提升生成速度，MQA 提出：**所有的 Query Head 共享同一个 Key 和 Value Head**，使 KV Cache 的显存开销暴降为原来的 $1/H$。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 张量广播 (Broadcasting) | 将单一通道的 Key/Value 矩阵广播复制，与多通道的 Query 矩阵完成批内积计算 |

## 3. 核心公式
在 MHA 中，Query, Key, Value 张量的形状分别为：
$$Q \in \mathbb{R}^{B \times H \times L \times d_k}, \quad K, V \in \mathbb{R}^{B \times H \times L \times d_k}$$
在 MQA 中，Key 和 Value 被压缩为单一 Head：
$$K, V \in \mathbb{R}^{B \times 1 \times L \times d_k}$$
自注意力计算时，Key 和 Value 沿 Head 轴被隐式复制（广播）为跟 Query 一致的 $H$：
$$\text{Attention}_h = \text{softmax}\left(\frac{Q_h K^T}{\sqrt{d_k}}\right) V$$

## 4. 小例子
假设模型有 8 个 Attention Head：
- 传统 MHA：每一层都需要将 8 个 Key 矩阵和 8 个 Value 矩阵存入 KV Cache。
- MQA：只需要将 1 个 Key 矩阵和 1 个 Value 矩阵存入 KV Cache。
- 显存读写压力（Memory Bandwidth）大幅缩减，极大加快了文本生成效率。

## 5. PyTorch 实现要点
```python
import torch
import torch.nn as nn

class MultiQueryAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        # Query 依旧保持多头投影
        self.q_proj = nn.Linear(d_model, d_model)
        # Key 和 Value 只投影到 1 个头维度
        self.k_proj = nn.Linear(d_model, self.head_dim)
        self.v_proj = nn.Linear(d_model, self.head_dim)
        
    def forward(self, x):
        # 提取 Query, Key, Value
        # ...
        # 计算时对 Key, Value 进行广播 (Broadcasting) 到 num_heads 维度
        pass
```

## 6. 看代码时重点关注什么
- 投影输出中，Key 和 Value 投影输出的通道数是 `head_dim`，而不是 `d_model`。
""",
    "demo_code": """import torch
import torch.nn as nn

batch_size = 1
seq_len = 3
d_model = 8
num_heads = 4
head_dim = d_model // num_heads

# 模拟输入
x = torch.randn(batch_size, seq_len, d_model)

# 1. 投影层
q_proj = nn.Linear(d_model, d_model)
k_proj = nn.Linear(d_model, head_dim) # 输出只有 1 个头特征
v_proj = nn.Linear(d_model, head_dim)

Q = q_proj(x).view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
K = k_proj(x).view(batch_size, seq_len, 1, head_dim).transpose(1, 2) # [B, 1, L, d_k]
V = v_proj(x).view(batch_size, seq_len, 1, head_dim).transpose(1, 2)

print("Q shape (Multi-Head):   ", Q.shape)
print("K shape (Single-Head):  ", K.shape)

# 2. 计算时进行广播矩阵乘法
# K.transpose(-2, -1) 形状是 [B, 1, d_k, L]
# Q [B, H, L, d_k] @ K [B, 1, d_k, L] -> 广播 Head 轴得到 [B, H, L, L]
scores = torch.matmul(Q, K.transpose(-2, -1)) / (head_dim ** 0.5)
print("Scores shape (Broadcasted):", scores.shape)
""",
    "playground": """
        <div class="card">
            <h3>MQA Head Sharing Layout</h3>
            <p class="description">多查询注意力（MQA）通过让所有 Query 头共享一个 Key/Value 头来缩减 KV Cache。点击头部连线，直观感受多对一的映射拓扑。</p>

            <div style="display:flex; justify-content:center; gap:50px; margin-top:20px;">
                <!-- Query heads -->
                <div style="display:flex; flex-direction:column; gap:10px;">
                    <h5 style="color:var(--accent); text-align:center;">Query Heads</h5>
                    <div class="vocab-tag" style="border-color:var(--accent);" id="q-h1">Q Head 1</div>
                    <div class="vocab-tag" style="border-color:var(--accent);" id="q-h2">Q Head 2</div>
                    <div class="vocab-tag" style="border-color:var(--accent);" id="q-h3">Q Head 3</div>
                    <div class="vocab-tag" style="border-color:var(--accent);" id="q-h4">Q Head 4</div>
                </div>

                <!-- Sharing lines -->
                <div style="display:flex; flex-direction:column; justify-content:center; align-items:center;">
                    <div style="font-size:1.5rem; color:var(--text-muted);">⚡ 共享 ──▶</div>
                </div>

                <!-- Key Value heads -->
                <div style="display:flex; flex-direction:column; justify-content:center; gap:20px;">
                    <h5 style="color:var(--success); text-align:center;">KV Head</h5>
                    <div class="vocab-tag" style="border-color:var(--success); font-weight:bold; background:rgba(16,185,129,0.1); padding:20px 10px;">Shared Key & Value</div>
                </div>
            </div>
            
            <div class="card math-block" style="margin-top:20px; background:rgba(255,255,255,0.015); font-size:0.85rem;">
                <strong>显存节省计算：</strong><br>
                相比标准的 Multi-Head Attention (MHA)，KV Cache 在生成时的读写显存占用直接降低为 <strong>1 / 4</strong>。对于上下文极其庞大的推理而言，MQA 极大地克服了内存带宽瓶颈（Memory Bandwidth Bound）。
            </div>
        </div>
    """
}

# 23 GQA
ADVANCED_TOPICS_3["23"] = {
    "folder_name": "23_gqa",
    "title": "GQA (Grouped-Query Attention)",
    "readme": r"""# 23 GQA (Grouped-Query Attention)

## 1. 这个模块在做什么
GQA 是分组查询注意力机制。GQA 是一种折中方案，介于传统的 MHA（高精度、低速度）和 MQA（低精度、极速）之间。GQA 将 Query 头分成若干组，**每一组 Query 头共享组内唯一的一个 Key 和 Value 头**。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 均匀分组映射 | 将 Query 的 Head 数量整除为分组，并映射至对应的 Key-Value 头上 |

## 3. 核心公式
设模型有 $H$ 个 Query 头，被分为 $G$ 个组。对应的 Key 和 Value 头数量就是 $G$。
每组内包含的 Query 头数量为 $H/G$。
对于第 $h$ 个 Query 头，其映射对应的 Key-Value 索引为：
$$\text{group\_idx} = \lfloor h / (H/G) \rfloor$$
$$\text{Attention}_h = \text{softmax}\left(\frac{Q_h K_{\text{group\_idx}}^T}{\sqrt{d_k}}\right) V_{\text{group\_idx}}$$

## 4. 小例子
假设模型有 8 个 Attention Head：
- MHA：8 个 KV Head。
- MQA：1 个 KV Head。
- GQA（设置 $G=2$）：划分为 2 个组，每 4 个 Query 共享 1 个 KV Head。
- 既保留了接近 MHA 的表征建模能力，又大幅节省了 KV Cache 显存读写。目前 LLaMA 3 等前沿大模型均采用 GQA (通常 $G=8$)。

## 5. PyTorch 实现要点
```python
import torch
import torch.nn as nn

class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model, num_heads, num_kv_groups):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_groups = num_kv_groups
        self.head_dim = d_model // num_heads
        
        self.q_proj = nn.Linear(d_model, d_model)
        # KV 投射到分组大小的维度
        self.k_proj = nn.Linear(d_model, num_kv_groups * self.head_dim)
        self.v_proj = nn.Linear(d_model, num_kv_groups * self.head_dim)
```

## 6. 看代码时重点关注什么
- GQA 通过 `repeat_interleave` 将 Key 和 Value 重复复制 $H/G$ 倍，使得张量尺寸在乘法阶段与 Query 完成自动对齐。
""",
    "demo_code": """import torch

batch_size = 1
seq_len = 2
head_dim = 4
num_q_heads = 8
num_kv_groups = 2
queries_per_group = num_q_heads // num_kv_groups # 4

# 1. 模拟生成投影张量
Q = torch.randn(batch_size, num_q_heads, seq_len, head_dim)
K = torch.randn(batch_size, num_kv_groups, seq_len, head_dim)
V = torch.randn(batch_size, num_kv_groups, seq_len, head_dim)

print("Original K shape (Grouped):", K.shape)

# 2. 将 Key 和 Value 在组内复制重构以和 Q 对齐
# repeat_interleave 沿第 1 维 (Head 维) 复制 queries_per_group 次
K_expanded = K.repeat_interleave(queries_per_group, dim=1)
V_expanded = V.repeat_interleave(queries_per_group, dim=1)

print("Expanded K shape (to match Q):", K_expanded.shape)
scores = torch.matmul(Q, K_expanded.transpose(-2, -1)) / (head_dim ** 0.5)
print("Scores shape:", scores.shape)
""",
    "playground": """
        <div class="card">
            <h3>GQA Group Allocation Builder</h3>
            <p class="description">分组查询注意力（GQA）把 Query 头分组映射到 KV 头。调节滑块，观察分组拓扑结构的变化。</p>

            <div class="control-grid-2">
                <div class="control-group">
                    <label for="gqa-q">Query 头数量 (Q Heads): <span id="gqa-q-val">8</span></label>
                    <input type="range" id="gqa-q" min="4" max="12" step="4" value="8">
                </div>
                <div class="control-group">
                    <label for="gqa-kv">KV 分组数 (KV Groups): <span id="gqa-kv-val">2</span></label>
                    <input type="range" id="gqa-kv" min="1" max="4" step="1" value="2">
                </div>
            </div>

            <div id="gqa-topology-container" style="display:flex; justify-content:center; align-items:center; gap:40px; margin-top:20px; min-height:180px;">
                <!-- Rendered graph links -->
            </div>
        </div>
        <script>
            function renderGqa() {
                const qNum = parseInt(document.getElementById('gqa-q').value);
                let kvNum = parseInt(document.getElementById('gqa-kv').value);
                
                // Keep division clean
                if (qNum % kvNum !== 0) {
                    kvNum = 2; // fallback
                    document.getElementById('gqa-kv').value = 2;
                }

                document.getElementById('gqa-q-val').textContent = qNum;
                document.getElementById('gqa-kv-val').textContent = kvNum;

                const qPerGroup = qNum / kvNum;
                const container = document.getElementById('gqa-topology-container');
                container.innerHTML = '';

                // Left panel Q heads
                const qPanel = document.createElement('div');
                qPanel.style.display = 'flex';
                qPanel.style.flexDirection = 'column';
                qPanel.style.gap = '4px';
                for(let i=0; i<qNum; i++) {
                    const cell = document.createElement('div');
                    cell.className = 'vocab-tag';
                    cell.style.fontSize = '0.75rem';
                    cell.style.padding = '3px 8px';
                    const groupIdx = Math.floor(i / qPerGroup);
                    // Color code groups
                    const hue = (groupIdx * (360 / kvNum)) % 360;
                    cell.style.borderColor = `hsla(${hue}, 80%, 50%, 0.7)`;
                    cell.textContent = `Q Head ${i+1}`;
                    qPanel.appendChild(cell);
                }
                container.appendChild(qPanel);

                // Group routing line log
                const midPanel = document.createElement('div');
                midPanel.style.fontSize = '1.2rem';
                midPanel.style.color = 'var(--text-muted)';
                midPanel.innerHTML = `◀ ${qPerGroup}对1 分组 ──`;
                container.appendChild(midPanel);

                // Right panel KV groups
                const kvPanel = document.createElement('div');
                kvPanel.style.display = 'flex';
                kvPanel.style.flexDirection = 'column';
                kvPanel.style.gap = '15px';
                for(let i=0; i<kvNum; i++) {
                    const cell = document.createElement('div');
                    cell.className = 'vocab-tag';
                    cell.style.padding = '8px 12px';
                    cell.style.fontWeight = 'bold';
                    const hue = (i * (360 / kvNum)) % 360;
                    cell.style.borderColor = `hsla(${hue}, 80%, 50%, 1.0)`;
                    cell.style.backgroundColor = `hsla(${hue}, 80%, 50%, 0.08)`;
                    cell.textContent = `KV Group ${i+1}`;
                    kvPanel.appendChild(cell);
                }
                container.appendChild(kvPanel);
            }

            document.getElementById('gqa-q').addEventListener('input', renderGqa);
            document.getElementById('gqa-kv').addEventListener('input', renderGqa);
            renderGqa();
        </script>
    """
}

# 24 Speculative Decoding
ADVANCED_TOPICS_3["24"] = {
    "folder_name": "24_speculative_decoding",
    "title": "Speculative Decoding",
    "readme": r"""# 24 Speculative Decoding (投机解码)

## 1. 这个模块在做什么
自回归大语言模型的推理受限于内存带宽（Memory-bound）。`投机解码`（Speculative Decoding）提出：使用一个小模型（Draft Model，草稿模型）快速串行生成 $K$ 个候选词，然后再把这 $K$ 个候选词一次性并行送入大模型（Target Model，目标模型）中进行验证。由于大模型可以一次性并行评估所有词，这能够在保证输出概率完全一致的前提下，取得 1.5-2.5 倍的解码提速。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 拒绝采样 (Rejection Sampling) | 用来判断大模型是否接受小模型生成的候选 Token 的概率判定准则 |

## 3. 核心公式
设小模型生成的某个候选词为 $x$，小模型输出的概率为 $p(x) = P_{draft}(x)$，大模型的预测概率为 $q(x) = P_{target}(x)$。
接受判定准则：
- 采样一个均匀分布随机数 $r \sim U(0, 1)$。
- 如果：
  $$r \leq \min\left(1, \frac{q(x)}{p(x)}\right)$$
  则接受（Accept）该词，继续验证下一个词。
- 如果不接受，则拒绝该词及其后续所有候选，并在大模型调整后的分布下重新采样输出一个词：
  $$p'(x) = \max\left(0, q(x) - p(x)\right)$$
  $$x \sim \frac{p'(x)}{\sum_z p'(z)}$$

## 4. 小例子
小模型生成候选词 `学习`，小模型概率 $p(x) = 0.6$，大模型在该处的概率 $q(x) = 0.8$。
- $\min(1, 0.8/0.6) = 1.0$。
- 此时模型绝对接受该词。大模型发现小模型猜得很好，直接秒批，进入下一个词的并行检验。

## 5. PyTorch 实现要点
```python
import torch

def speculative_accept_step(draft_prob, target_prob):
    # 模拟接受条件
    ratio = target_prob / (draft_prob + 1e-8)
    r = torch.rand(1).item()
    if r <= min(1.0, ratio.item()):
        return True # 接受
    return False # 拒绝并退避重采样
```

## 6. 看代码时重点关注什么
- 只有在验证失败（被拒绝）时，大模型才会启动重新采样，截断并丢弃小模型后面生成的所有 Token。
""",
    "demo_code": """import torch

# 模拟投机解码接受校验步骤
torch.manual_seed(10)

# 小模型概率
p_x = torch.tensor([0.7])
# 大模型概率
q_x = torch.tensor([0.5])

def check_acceptance(p, q):
    ratio = q / p
    r = torch.rand(1)
    accept = r.item() <= min(1.0, ratio.item())
    return accept, r.item()

accepted, r_val = check_acceptance(p_x, q_x)
print(f"Draft Prob p(x) = {p_x.item():.2f}")
print(f"Target Prob q(x) = {q_x.item():.2f}")
print(f"Uniform Random r = {r_val:.4f}")
print(f"Ratio q(x)/p(x)  = {q_x.item()/p_x.item():.4f}")
print(f"Result -> Accepted? {accepted}")
""",
    "playground": """
        <div class="card">
            <h3>Draft-Acceptance Flow Simulator</h3>
            <p class="description">投机解码使用小模型生成候选词，大模型做并行验证。点击按钮模拟生成流程，查看大模型拒绝或接受词元的过程。</p>

            <div style="display:flex; gap:10px;">
                <button class="btn" id="spec-run-btn">开始投机校对 (Verify Candidate)</button>
            </div>

            <div style="display:flex; flex-direction:column; gap:12px; margin-top:20px;">
                <div class="card step-card" style="border-color:var(--accent);">
                    <h5 style="color:var(--accent);">小模型生成的草稿词元 (Draft Candidates)</h5>
                    <div id="spec-draft" style="font-family:monospace; font-size:1.1rem; margin-top:8px;">
                        I -> [love] -> [AI] -> [technology]
                    </div>
                </div>
                <div class="card step-card" id="spec-result-box" style="display:none; border-color:var(--success);">
                    <h5 style="color:var(--success);">大模型校验报告</h5>
                    <div id="spec-log" style="font-size:0.85rem; line-height:1.6; margin-top:8px;"></div>
                </div>
            </div>
        </div>
        <script>
            let specStep = 0;
            const specChain = [
                { token: "love", p: 0.8, q: 0.95, accepted: true, reason: "大模型判定高度认可此词，概率高 (q > p)，直接通过！" },
                { token: "AI", p: 0.9, q: 0.85, accepted: true, reason: "大模型稍有分歧，但根据随机数对比依然落在接受域内，通过！" },
                { token: "technology", p: 0.7, q: 0.1, accepted: false, reason: "大模型判定此词偏差过大 (q=0.10, p=0.70)，触发拒绝！ technology 被丢弃，退避重新采样新 Token: <strong>'algorithms'</strong>。" }
            ];

            function runSpecSim() {
                if(specStep >= specChain.length) {
                    specStep = 0;
                    document.getElementById('spec-result-box').style.display = 'none';
                    document.getElementById('spec-draft').innerHTML = "I -> [love] -> [AI] -> [technology]";
                    return;
                }

                const node = specChain[specStep];
                document.getElementById('spec-result-box').style.display = 'block';
                
                const log = document.getElementById('spec-log');
                if (node.accepted) {
                    log.innerHTML = `
                        验证 Token <strong>'${node.token}'</strong>:<br>
                        小模型概率 p(x) = ${node.p.toFixed(2)}, 大模型概率 q(x) = ${node.q.toFixed(2)}<br>
                        <span style="color:var(--success)">✔ 接受：${node.reason}</span>
                    `;
                    // Highlight on chain
                    let chainStr = "I";
                    for(let i=0; i<=specStep; i++) {
                        chainStr += ` -> <span style="color:var(--success); font-weight:bold;">${specChain[i].token}</span>`;
                    }
                    for(let i=specStep+1; i<3; i++) {
                        chainStr += ` -> [${specChain[i].token}]`;
                    }
                    document.getElementById('spec-draft').innerHTML = chainStr;
                    specStep++;
                } else {
                    log.innerHTML = `
                        验证 Token <strong>'${node.token}'</strong>:<br>
                        小模型概率 p(x) = ${node.p.toFixed(2)}, 大模型概率 q(x) = ${node.q.toFixed(2)}<br>
                        <span style="color:var(--accent-pink)">❌ 拒绝：${node.reason}</span>
                    `;
                    let chainStr = "I";
                    for(let i=0; i<specStep; i++) {
                        chainStr += ` -> <span style="color:var(--success); font-weight:bold;">${specChain[i].token}</span>`;
                    }
                    chainStr += ` -> <span style="color:var(--accent-pink); text-decoration:line-through;">${node.token}</span> -> <span style="color:var(--success); font-weight:bold;">'algorithms' (纠正)</span>`;
                    document.getElementById('spec-draft').innerHTML = chainStr;
                    specStep = 3; // end
                }
            }

            document.getElementById('spec-run-btn').addEventListener('click', runSpecSim);
        </script>
    """
}

# 25 PagedAttention
ADVANCED_TOPICS_3["25"] = {
    "folder_name": "25_paged_attention",
    "title": "PagedAttention",
    "readme": r"""# 25 PagedAttention (vLLM virtual paging memory)

## 1. 这个模块在做什么
PagedAttention 是 vLLM 推理框架的核心创新。由于自回归生成中，每个 Token 的 KV 缓存随生成逐步增加，且长度不可预测，传统显存分配会发生严重的外部碎片（超过 60% 显存空闲却无法利用）。PagedAttention 借鉴操作系统的**虚拟内存分词分块分页**思想，将 KV Cache 划分为固定大小的“物理块”（Physical Blocks），通过 Block Table（块表）非连续存储块，实现显存零碎片利用，将并发推理吞吐提升数倍。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 虚拟物理地址映射 | 在虚拟 Token 序列索引与不连续物理显存块之间建立映射查找表 |

## 3. 核心公式
在自注意力计算时，第 $i$ 个 Token 的 Key 物理显存地址不需要连续，而是通过块表查找：
$$\text{block\_number} = \text{BlockTable}(i \parallel \text{block\_size})$$
$$\text{block\_offset} = i \pmod{\text{block\_size}}$$
$$\mathbf{K}_{addr}(i) = \text{Addr}(\text{block\_number}) + \text{block\_offset} \cdot \text{head\_dim}$$

## 4. 小例子
设大模型每次生成的物理显存块大小为 `block_size = 4`（每次分配 4 个 Token 的 KV 空间）：
- 当生成第 5 个 Token 时，块表中新增一条物理页号映射（如指向非连续的物理块 12）。
- 算注意力时，根据 `5 / 4 = 1` 查到第 1 页物理号为 `12`，偏置为 `5 % 4 = 1`，从而精确取出 Key 向量。

## 5. PyTorch 实现要点
```python
# 核心是编写非连续地址读取的 Triton/CUDA Kernel
# 在 Python 中模拟逻辑：
class BlockTableManager:
    def __init__(self, block_size=4):
        self.block_size = block_size
        self.table = {} # logical_block -> physical_block_number
        
    def get_physical_address(self, token_idx):
        logical_block = token_idx // self.block_size
        offset = token_idx % self.block_size
        phys_block = self.table[logical_block]
        return phys_block, offset
```

## 6. 看代码时重点关注什么
- 共享物理块：在并行生成多路分支（如 Beam Search）时，前面的公共 Token 物理块可以直接被多个生成通道的块表同时指向，实现显存物理级共享。
""",
    "demo_code": """# 模拟 PagedAttention 虚拟地址块映射查找逻辑
import numpy as np

block_size = 4  # 每个 Block 存储 4 个 Token 的 KV Cache
# 模拟物理显存库 (2D Matrix: block_num x block_size x dim)
physical_memory_K = np.random.randn(8, block_size, 2) 

# 块表配置：逻辑块 -> 物理块号
block_table = {
    0: 5,  # 逻辑第 0 个块存在物理第 5 号块中
    1: 2   # 逻辑第 1 个块存在物理第 2 号块中
}

def retrieve_paged_key(token_idx):
    # 1. 换算逻辑块及偏移
    logical_block = token_idx // block_size
    offset = token_idx % block_size
    
    # 2. 查表物理块号
    physical_block_num = block_table[logical_block]
    
    # 3. 提取特征
    key_vector = physical_memory_K[physical_block_num, offset]
    return physical_block_num, offset, key_vector

# 读取序列中第 6 个 Token 的 Key 向量 (逻辑块 1, 偏移 2)
p_num, offset, val = retrieve_paged_key(5)
print(f"Token 5 -> mapped to Physical Block {p_num}, Offset {offset}")
print("Extracted Key vector:", val)
""",
    "playground": """
        <div class="card">
            <h3>Virtual Page Block Table Allocator</h3>
            <p class="description">模拟 vLLM 分页存储 KV 缓存。点击“生成下一个字”分配 Token，观察物理显存块的动态非连续映射与分配过程。</p>

            <div style="display:flex; gap:10px; margin-bottom:20px;">
                <button class="btn" id="pa-alloc-btn">生成下一个字 (Allocate Token)</button>
                <button class="btn btn-secondary" id="pa-reset-btn">清空释放</button>
            </div>

            <div style="display:grid; grid-template-columns: 1fr 1fr; gap:15px;">
                <div class="card" style="background:rgba(255,255,255,0.015);">
                    <h5>块表映射关系 (Block Table):</h5>
                    <div id="pa-table-list" style="font-family:monospace; font-size:0.85rem; line-height:1.8;"></div>
                </div>
                <div class="card" style="background:rgba(255,255,255,0.015);">
                    <h5>物理内存页面状态:</h5>
                    <div id="pa-mem-grid" style="display:grid; grid-template-columns: repeat(4, 1fr); gap:6px;"></div>
                </div>
            </div>
        </div>
        <script>
            let tokensGenerated = 0;
            const blockSize = 4;
            const totalPhysBlocks = 8;
            
            // Randomly pre-assigned physical blocks array
            const assignedPhys = [5, 2, 7, 1, 6, 0, 4, 3];

            function renderPa() {
                // Table render
                const tableList = document.getElementById('pa-table-list');
                tableList.innerHTML = '';
                const numLogicalBlocks = Math.ceil(tokensGenerated / blockSize);
                
                for(let i=0; i<numLogicalBlocks; i++) {
                    const phys = assignedPhys[i];
                    tableList.innerHTML += `逻辑块 ${i} ──▶ 物理页面号 <strong>${phys}</strong><br>`;
                }
                tableList.innerHTML += `<br>生成 Token 数量: <strong>${tokensGenerated}</strong>`;

                // Mem render
                const grid = document.getElementById('pa-mem-grid');
                grid.innerHTML = '';
                for(let i=0; i<totalPhysBlocks; i++) {
                    const cell = document.createElement('div');
                    cell.className = 'matrix-cell';
                    
                    const isAllocated = assignedPhys.slice(0, numLogicalBlocks).includes(i);
                    if(isAllocated) {
                        cell.style.borderColor = 'var(--success)';
                        cell.style.backgroundColor = 'rgba(16, 185, 129, 0.15)';
                        
                        // calc offset count in this block
                        const activeBlockIdx = assignedPhys.indexOf(i);
                        let count = blockSize;
                        if (activeBlockIdx === numLogicalBlocks - 1) {
                            count = tokensGenerated % blockSize;
                            if (count === 0) count = blockSize;
                        }
                        
                        cell.innerHTML = `<strong>Page ${i}</strong><br><span style="font-size:0.65rem; color:var(--success)">已用: ${count}/4</span>`;
                    } else {
                        cell.innerHTML = `<span>Page ${i}</span><br><span style="font-size:0.65rem; color:var(--text-muted)">空闲</span>`;
                    }
                    grid.appendChild(cell);
                }
            }

            document.getElementById('pa-alloc-btn').addEventListener('click', () => {
                if (tokensGenerated >= blockSize * totalPhysBlocks) {
                    alert("物理内存页面已满！");
                    return;
                }
                tokensGenerated++;
                renderPa();
            });

            document.getElementById('pa-reset-btn').addEventListener('click', () => {
                tokensGenerated = 0;
                renderPa();
            });

            renderPa();
        </script>
    """
}

# 26 RAG
ADVANCED_TOPICS_3["26"] = {
    "folder_name": "26_rag",
    "title": "Retrieval-Augmented Generation (RAG)",
    "readme": r"""# 26 RAG (Retrieval-Augmented Generation)

## 1. 这个模块在做什么
RAG 是检索增强生成。由于 LLM 存在知识幻觉且无法获取私有实时数据，RAG 在推理时首先把用户的问题转化为向量，在外部向量数据库（Vector DB）中检索匹配的知识文档段落，并将这些段落作为参考背景直接拼接输入 Prompt 中送给大模型，实现精确且可追溯的生成。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 余弦相似度 (Cosine Similarity) | 计算查询向量与文档块向量之间的空间相似夹角得分 |

## 3. 核心公式
设用户问题经过向量模型（Embedding Model）得到的向量为 $\mathbf{q} \in \mathbb{R}^d$，数据库中第 $i$ 个文档块的向量为 $\mathbf{d}_i \in \mathbb{R}^d$。
余弦相似度计算公式：
$$\text{Similarity}(\mathbf{q}, \mathbf{d}_i) = \cos(\theta) = \frac{\mathbf{q} \cdot \mathbf{d}_i}{\|\mathbf{q}\| \|\mathbf{d}_i\|}$$
通过检索相似度得分最高的前 $K$ 个文档块：
$$\mathbf{D}^* = \text{TopK}_{i} \left( \text{Similarity}(\mathbf{q}, \mathbf{d}_i) \right)$$
构造最终的大模型输入提示词：
$$\text{Prompt} = \text{Concat}(\text{Context}(\mathbf{D}^*), \, \mathbf{q})$$

## 4. 小例子
用户提问：`我的手机昨晚充不上电`
- 检索器从你的私有售后文档里检索到最匹配的第 2 条：`如果是昨晚刚升级了版本，请长按电源键重置充电IC...` (相似度 0.89)。
- 拼接提示词：`参考背景：[第 2 条文档]。请结合背景回答用户提问。`
- 大模型给出专业且符合事实的安全答复。

## 5. PyTorch 实现要点
```python
import torch

def cosine_similarity_search(query_vec, doc_matrix):
    # query_vec: [1, d], doc_matrix: [N, d]
    query_norm = query_vec / query_vec.norm(dim=-1, keepdim=True)
    doc_norm = doc_matrix / doc_matrix.norm(dim=-1, keepdim=True)
    # 计算点积余弦相似度
    scores = torch.mm(query_norm, doc_norm.t()) # [1, N]
    return torch.argmax(scores)
```

## 6. 看代码时重点关注什么
- 检索的核心在于**向量化检索**，需要借助高效的最近邻搜索（ANN）算法（如 HNSW、FAISS）来在超大规模知识库中以毫秒级返回数据。
""",
    "demo_code": """import torch

# 模拟向量相似度匹配
# 两个维度为 4 的文档向量
doc_W = torch.tensor([
    [0.1, 0.9, 0.2, 0.0],  # 文档 0: 关于音乐
    [0.8, 0.1, 0.1, 0.5]   # 文档 1: 关于人工智能
])

# 用户的查询: "AI 的发展"
query = torch.tensor([[0.7, 0.2, 0.0, 0.6]])

# 归一化以计算余弦相似度
doc_norm = doc_W / doc_W.norm(dim=-1, keepdim=True)
query_norm = query / query.norm(dim=-1, keepdim=True)

# 矩阵相乘
scores = torch.mm(query_norm, doc_norm.t())
best_match = torch.argmax(scores).item()

print("Similarity Scores for each doc:", scores[0].tolist())
print(f"Nearest Document index: {best_match} (Score: {scores[0, best_match]:.4f})")
""",
    "playground": """
        <div class="card">
            <h3>RAG Similarity Retriever</h3>
            <p class="description">输入查询语句，点击检索，计算其余弦相似度并自动组装上下文 Prompt 发送给 LLM。</p>
            
            <div class="control-group">
                <label for="rag-query-input">输入提问 (Query):</label>
                <input type="text" id="rag-query-input" value="机器学习的核心算法有哪些">
            </div>

            <div style="display:flex; gap:10px;">
                <button class="btn" id="rag-run-btn">检索文档并组装</button>
            </div>

            <div style="display:grid; grid-template-columns: 1.1fr 1fr; gap:15px; margin-top:20px;">
                <div class="card" style="background:rgba(255,255,255,0.015);">
                    <h5>向量数据库检索匹配结果 (Vector DB):</h5>
                    <div id="rag-match-list" style="font-size:0.85rem; line-height:1.6;">
                        <!-- matches -->
                    </div>
                </div>
                <div class="card" style="background:rgba(255,255,255,0.015);">
                    <h5>组装后的最终 Prompt:</h5>
                    <pre id="rag-prompt-out" style="white-space:pre-wrap; font-size:0.75rem; color:var(--success); background:rgba(0,0,0,0.3) !important; padding:10px; border-radius:6px; height:180px; overflow-y:auto;"></pre>
                </div>
            </div>
        </div>
        <script>
            // Mock docs embeddings
            const ragDocs = [
                { text: "神经网络包括多层感知机、卷积神经网络及Transformer等。", sim: 0.15 },
                { text: "机器学习包括监督学习、无监督学习等，核心算法有支持向量机、决策树和逻辑回归。", sim: 0.88 },
                { text: "制作意大利面需要备齐意大利面条、番茄沙司与牛肉馅等调料。", sim: 0.05 }
            ];

            function runRag() {
                const query = document.getElementById('rag-query-input').value;
                const matchBox = document.getElementById('rag-match-list');
                matchBox.innerHTML = '';

                // Render match results sorted by score
                // In demo we assume query matches Doc 1 best
                let context = "";
                ragDocs.forEach((doc, idx) => {
                    const row = document.createElement('div');
                    row.style.marginBottom = '10px';
                    const score = doc.sim.toFixed(2);
                    row.innerHTML = `
                        <div style="display:flex; justify-content:space-between; font-size:0.8rem;">
                            <span>Doc ${idx+1}: "${doc.text}"</span>
                            <strong style="color:${doc.sim > 0.5 ? 'var(--success)' : 'var(--text-muted)'}">相似度: ${score}</strong>
                        </div>
                    `;
                    matchBox.appendChild(row);
                    if(doc.sim > 0.5) {
                        context += doc.text + " ";
                    }
                });

                // Final Prompt
                const finalPrompt = `[背景参考资料]:\\n${context}\\n\\n[用户问题]:\\n${query}\\n\\n请基于背景参考资料，准确简明地回答用户问题。`;
                document.getElementById('rag-prompt-out').textContent = finalPrompt;
            }

            document.getElementById('rag-run-btn').addEventListener('click', runRag);
        </script>
    """
}

# 27 Chain of Thought
ADVANCED_TOPICS_3["27"] = {
    "folder_name": "27_chain_of_thought",
    "title": "Chain of Thought",
    "readme": r"""# 27 思维链 (Chain of Thought, CoT)

## 1. 这个模块在做什么
`思维链`（Chain of Thought）是一项涌现的提示词技术。通过引导大语言模型将复杂的推理过程拆解为一步步的中间计算步骤（Rationale），能够显著提升模型在数学推理、逻辑解答等复杂任务上的输出准确率。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 条件概率分解 | 将最终答案的直接求解转化为逐步推导状态的乘积概率链条 |

## 3. 核心公式
在直接回答模式下，模型生成答案 $Y$ 的概率为：
$$P(Y \mid X)$$
在思维链推理模式下，模型首先生成推理步骤中间 Token 序列 $R = [r_1, r_2, \dots, r_n]$，最后生成答案 $Y$。
其条件概率展开为乘积链：
$$P(Y, R \mid X) = P(R \mid X) P(Y \mid X, R) = \prod_{i=1}^n P(r_i \mid X, r_{<i}) \cdot P(Y \mid X, R)$$
由于 $R$ 给最终预测提供了高密度的条件关联表征支持，极大提升了对正确答案 $Y$ 的条件概率质量。

## 4. 小例子
问题：`小明有 5 个苹果，吃了 2 个，又买了 3 个，现在有几个？`
- 经典输出：`直接输出: 5个`（因为概率分布匹配错误，错猜为 5）。
- 思维链模式：
  `第一步：原有 5 个，吃了 2 个，剩下 5 - 2 = 3 个。`
  `第二步：又买了 3 个，所以现在有 3 + 3 = 6 个。`
  `答案是: 6个`（推导出的正确答案概率最大）。

## 5. PyTorch 实现要点
```python
# 思维链是高阶 Prompt 及推理策略，不需要修改底层 PyTorch 算子
# 以下演示模型在生成逐步 Token 链条时如何通过 Attention 关联历史状态
def generate_step_with_past(model, input_ids):
    # 依靠自回归解码输出下一个步骤的 Token
    # 中间生成的 step_ids 将被追加并送入后续 Attention 循环计算
    pass
```

## 6. 看代码时重点关注什么
- 思维链能成功的核心在于大模型参数量过关，能在长上下文中维持合理的概率分布一致性。
""",
    "demo_code": """# 模拟思维链条件概率偏移增益
import torch
import torch.nn.functional as F

# 假设直接输出 "答案: 6" 和 错猜值 "答案: 5" 的先验 Logits
logits_direct = torch.tensor([1.5, 1.8]) # [答案 6, 答案 5]
probs_direct = F.softmax(logits_direct, dim=-1)

# 模拟输入 "5-2=3, 3+3=6" 这一步步中间思维逻辑后的条件偏移量
cot_attention_shift = torch.tensor([2.5, -1.0])
logits_cot = logits_direct + cot_attention_shift
probs_cot = F.softmax(logits_cot, dim=-1)

print("Prior Prob (Direct Answer):")
print(f"  Correct (6): {probs_direct[0].item():.4f}, Wrong (5): {probs_direct[1].item():.4f}")
print("\\nPosterior Prob (With Chain of Thought):")
print(f"  Correct (6): {probs_cot[0].item():.4f}, Wrong (5): {probs_cot[1].item():.4f}")
""",
    "playground": """
        <div class="card">
            <h3>Chain of Thought Reasoning Tracker</h3>
            <p class="description">对比直接回答与思维链的生成机制。点击按钮，看大模型如何通过每一步中间状态逼近正确计算结果。</p>

            <div class="control-group">
                <label>数学题: 妈妈有10元钱，买苹果花去3元，买香蕉花去4元，现在剩下多少钱？</label>
            </div>

            <div style="display:flex; gap:10px; margin-bottom: 20px;">
                <button class="btn btn-secondary" onclick="runCot(false)">运行直接生成</button>
                <button class="btn" onclick="runCot(true)">运行思维链推理 (CoT)</button>
            </div>

            <div class="card step-card" id="cot-result-box" style="display:none; border-color:var(--accent);">
                <h5 style="color:var(--accent);" id="cot-mode-title">生成结果:</h5>
                <pre id="cot-text-out" style="white-space:pre-wrap; font-family:monospace; font-size:0.9rem; margin-top:8px; line-height:1.5; color:#fff;"></pre>
            </div>
        </div>
        <script>
            function runCot(useCot) {
                const box = document.getElementById('cot-result-box');
                box.style.display = 'block';

                const title = document.getElementById('cot-mode-title');
                const text = document.getElementById('cot-text-out');

                if (useCot) {
                    title.textContent = "思维链逐步推演:";
                    title.style.color = "var(--success)";
                    box.style.borderColor = "var(--success)";
                    
                    text.innerHTML = `
                        1. 初始资金: <code>10 元</code><br>
                        2. 第一步：买苹果花去 3 元 -> 剩下 <code>10 - 3 = 7 元</code><br>
                        3. 第二步：买香蕉花去 4 元 -> 剩下 <code>7 - 4 = 3 元</code><br>
                        <strong>最终正确答案: 3 元</strong>
                    `;
                } else {
                    title.textContent = "直接快速猜答:";
                    title.style.color = "var(--accent-pink)";
                    box.style.borderColor = "var(--accent-pink)";
                    text.innerHTML = `
                        大模型未经过中间步骤直接生成下一词：<br>
                        <strong>错误答案预测: 5 元</strong> (由于缺乏推算概率加权，大模型在一步解码中极易产生计算幻觉)
                    `;
                }
            }
        </script>
    """
}

# 28 Tree of Thoughts
ADVANCED_TOPICS_3["28"] = {
    "folder_name": "28_tree_of_thoughts",
    "title": "Tree of Thoughts (ToT)",
    "readme": r"""# 28 思维树 (Tree of Thoughts, ToT)

## 1. 这个模块在做什么
`思维树`（Tree of Thoughts）拓展了思维链（CoT）。它将模型推理过程抽象为搜索树：每个节点是一个“中间思维块”（Thought），每一层代表一步推导。ToT 允许模型生成多条不同的候选推导路径，利用模型自身作为评价器打分，并使用经典算法（如 DFS、BFS）进行搜索和回溯，极大地增强了复杂逻辑求解（如 24 点游戏）的上限。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 树搜索算法 (DFS/BFS) | 在中间状态节点的生成树上遍历搜索最佳推导链路 |
| 状态评估评分 | 对当前路径的可行性进行评分作为搜索启发式信息 |

## 3. 核心公式
在 ToT 的每一步，模型生成 $K$ 个候选中间思维节点 $z^{(t)}$。
中间状态评估：
对当前中间路径 $[z^{(1)}, \dots, z^{(t)}]$，模型输入特定的评价 Prompt，预测其可行性得分：
$$v_t = P(\text{Value} \mid z^{(1)}, \dots, z^{(t)})$$
其中输出等级分为 `[Sure / Maybe / Impossible]`，并映射为具体的权值分数（如 $[2.0, 0.5, 0.0]$）。
如果检测到得分归为 `Impossible`，搜索算法直接执行截断回溯（Backtrack），节省计算量。

## 4. 小例子
在玩 24 点游戏（给出数字 4, 9, 10, 13）：
- 思维树分出第一条树枝：`13 - 9 = 4`（评分：Maybe）。
- 另一条树枝：`13 * 9 = 117`（评分：Impossible，大模型判定超出 24 的运算边界，直接剪枝丢弃该路径，回溯到上一层重新生成）。

## 5. PyTorch 实现要点
```python
# 思维树是运行在推理引擎之上的控制逻辑
class TreeOfThoughtsSearch:
    def __init__(self, model):
        self.model = model
        
    def evaluate_thought_state(self, path):
        # 组装状态评估 prompt 询问模型该状态的分数
        # 返回评估得分 [Sure, Maybe, Impossible]
        pass
        
    def dfs_search(self, start_state):
        # 使用递归深度优先搜索及回溯
        pass
```

## 6. 看代码时重点关注什么
- 回溯控制：ToT 引入了程序化树检索算法来控制 LLM 的多次采样调用。
""",
    "demo_code": """# 模拟思维树搜索中的 DFS 剪枝回溯过程
class ThoughtNode:
    def __init__(self, thought, score_level):
        self.thought = thought
        self.score_level = score_level  # "Sure", "Maybe", "Impossible"
        self.children = []

def search_thought_tree(node, path=[]):
    current_path = path + [node.thought]
    print(f"Checking Path: {' -> '.join(current_path)} (Score: {node.score_level})")
    
    if node.score_level == "Impossible":
        print("  [X] Impossible! Pruning this branch and backtracking.")
        return None
        
    if node.score_level == "Sure":
        print("  [*] Sure! Solution Found!")
        return current_path
        
    # Maybe 状态，继续搜索子节点
    for child in node.children:
        res = search_thought_tree(child, current_path)
        if res: return res
    return None

# 构建一棵 24 点游戏的推演树 (数字 4, 9, 10, 13)
root = ThoughtNode("Start", "Maybe")
b1 = ThoughtNode("13 * 9 = 117", "Impossible") # 分支 1
b2 = ThoughtNode("13 - 9 = 4", "Maybe")      # 分支 2
b2_1 = ThoughtNode("4 + 10 = 14", "Maybe")
b2_1_1 = ThoughtNode("14 + 10 = 24", "Sure")   # 找到答案

root.children = [b1, b2]
b2.children = [b2_1]
b2_1.children = [b2_1_1]

# 执行深度优先搜索
solution = search_thought_tree(root)
print("\\nFinal Solution:", solution)
""",
    "playground": """
        <div class="card">
            <h3>Tree of Thoughts Explorer</h3>
            <p class="description">观察思维树是如何生成多个候选推导路径并执行剪枝回溯的。点击“执行下一步搜索”，查看树节点状态的变迁。</p>

            <div style="display:flex; gap:10px;">
                <button class="btn" id="tot-next-btn">执行下一步搜索 (Search step)</button>
                <button class="btn btn-secondary" id="tot-reset-btn">重置</button>
            </div>

            <div style="display:grid; grid-template-columns: 1.1fr 1fr; gap:15px; margin-top:20px;">
                <div class="card" style="background:rgba(255,255,255,0.015); min-height:180px;">
                    <h5>思维树搜索拓扑:</h5>
                    <div id="tot-tree-render" style="font-family:monospace; font-size:0.85rem; line-height:1.8;"></div>
                </div>
                <div class="card" style="background:rgba(255,255,255,0.015);">
                    <h5>决策日志 (DFS Logger):</h5>
                    <div id="tot-log" style="font-family:monospace; font-size:0.8rem; line-height:1.5; color:var(--text-muted); height:140px; overflow-y:auto;"></div>
                </div>
            </div>
        </div>
        <script>
            let totStep = 0;
            const totLog = document.getElementById('tot-log');
            const totRender = document.getElementById('tot-tree-render');

            const totSteps = [
                {
                    tree: "Start (Maybe)",
                    log: "▶ 评估根状态。子分支探索中。<br>"
                },
                {
                    tree: "Start (Maybe)<br>└── 13 * 9 = 117 (<span style='color:var(--accent-pink)'>Impossible</span>)",
                    log: "探索分支 '13*9=117'。模型评估：Impossible。触发剪枝，不继续探索该分支底部的所有可能。<br>"
                },
                {
                    tree: "Start (Maybe)<br>├── 13 * 9 = 117 (<span style='color:var(--accent-pink)'>Impossible</span>) [已剪枝]<br>└── 13 - 9 = 4 (Maybe)",
                    log: "回溯，进入分支 '13-9=4'。模型评估：Maybe。允许继续探索。<br>"
                },
                {
                    tree: "Start (Maybe)<br>├── 13 * 9 = 117 (<span style='color:var(--accent-pink)'>Impossible</span>) [已剪枝]<br>└── 13 - 9 = 4 (Maybe)<br>&nbsp;&nbsp;&nbsp;&nbsp;└── 4 + 10 = 14 (Maybe)",
                    log: "探索下级分支 '4+10=14'。模型评估：Maybe。<br>"
                },
                {
                    tree: "Start (Maybe)<br>├── 13 * 9 = 117 (<span style='color:var(--accent-pink)'>Impossible</span>) [已剪枝]<br>└── 13 - 9 = 4 (Maybe)<br>&nbsp;&nbsp;&nbsp;&nbsp;└── 4 + 10 = 14 (Maybe)<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;└── 14 + 10 = 24 (<span style='color:var(--success)'>Sure</span>)",
                    log: "探索最终节点 '14+10=24'。模型评估：Sure！找到可行性推导链条，搜索停止。<br>"
                }
            ];

            function searchTot() {
                if (totStep >= totSteps.length) return;
                const node = totSteps[totStep];
                totRender.innerHTML = node.tree;
                totLog.innerHTML += node.log;
                totStep++;
            }

            document.getElementById('tot-next-btn').addEventListener('click', searchTot);
            document.getElementById('tot-reset-btn').addEventListener('click', () => {
                totStep = 0;
                totRender.textContent = "";
                totLog.textContent = "";
            });
        </script>
    """
}

# 29 ReAct
ADVANCED_TOPICS_3["29"] = {
    "folder_name": "29_react",
    "title": "ReAct (Reasoning & Acting)",
    "readme": r"""# 29 ReAct (Reasoning and Acting Loops)

## 1. 这个模块在做什么
ReAct 框架将大语言模型的推理（Reasoning）与执行动作（Acting）融为一体。它促使模型生成“思考 - 动作 - 观察”（Thought-Action-Observation）的交互链条。模型首先写下思考，决定调用特定的外部 API 动作，外部环境返回观察，模型再次思考如何生成回答，从而打通了模型与现实世界的闭环。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 外部离散状态转移 | 模型决策动作转移由环境反馈的状态输入重新定义概率分布 |

## 3. 核心公式
在经典自回归生成中，输出完全依赖内部参数。
在 ReAct 中，生成受历史动作和观察特征的共同约束：
$$a_t, \text{thought}_t \sim P\left(\cdot \mid x, a_{<t}, o_{<t}\right)$$
每次产生 Action $a_t$ 之后，系统调用环境 API 返回 Observation：
$$o_t = \text{Environment}(a_t)$$
下一次生成输入追加外部环境反馈数据，作为上下文条件进行后续推导：
$$\text{Input}_{t+1} = \text{Input}_t \parallel a_t \parallel o_t$$

## 4. 小例子
提问：`中国现在的天气温度怎么样？`
- `Thought 1`: 我不知道现在是几号，需要使用搜索工具。
- `Action 1`: `Search[中国现在天气]`
- `Observation 1`: [搜索接口返回：北京现在晴转多云，26度]
- `Thought 2`: 已获得北京天气为 26 度。
- `Answer`: 中国北京现在的天气温度是 26 度。

## 5. PyTorch 实现要点
```python
# ReAct 是推理工作流逻辑
class ReActAgent:
    def __init__(self, model, environment_tools):
        self.model = model
        self.tools = environment_tools
        
    def run_step(self, user_query):
        # 1. 产生 Thought 并且获取 Action 提示
        # 2. 如果包含 Action, 则截断生成, 执行外部工具
        # 3. 追加 Observation 回原序列, 重新生成
        pass
```

## 6. 看代码时重点关注什么
- 动作拦截：当大模型输出 `Action:` 关键字时，推理引擎必须立即挂起生成，启动对应的 Python 接口抓取数据。
""",
    "demo_code": """# 模拟 ReAct 循环流执行
class MockWeatherEnv:
    def execute(self, action_query):
        if "北京" in action_query:
            return "北京今日气温 26摄氏度，多云。"
        return "未找到相关城市气温。"

def run_agent_step(query, step=1):
    env = MockWeatherEnv()
    
    if step == 1:
        print(f"Query: {query}")
        # 模拟模型输出 Thought & Action
        thought = "我不知道今天的天气，我需要查询北京的气温。"
        action = "Search[北京天气]"
        print(f"Model Thought: {thought}")
        print(f"Model Action:  {action}")
        return action
        
    if step == 2:
        observation = env.execute("北京天气")
        print(f"Environment Observation: {observation}")
        # 模型继续生成最终答案
        thought_2 = "已拿到实时温度为26度。"
        final_answer = f"北京现在的天气温度是 26度。"
        print(f"Model Final Answer: {final_answer}")

# 运行两步 ReAct
action = run_agent_step("北京现在的气温多少度？", step=1)
print("-" * 40)
run_agent_step("北京现在的气温多少度？", step=2)
""",
    "playground": """
        <div class="card">
            <h3>Thought-Action-Observation Loop Simulator</h3>
            <p class="description">点击“执行 Agent 循环”，查看 ReAct 智能体是如何思考、调用搜索 API 动作、获取环境反馈并输出最终答案的。</p>

            <div style="display:flex; gap:10px; margin-bottom: 20px;">
                <button class="btn" id="react-btn">执行 Agent 循环步 (Step)</button>
                <button class="btn btn-secondary" id="react-reset-btn">重置</button>
            </div>

            <div style="display:flex; flex-direction:column; gap:12px;">
                <div class="card step-card" id="react-t1" style="display:none; border-color:var(--accent);">
                    <h5 style="color:var(--accent);">Thought:</h5>
                    <div class="content" style="font-size:0.85rem; margin-top:5px;"></div>
                </div>
                <div class="card step-card" id="react-a1" style="display:none; border-color:var(--accent-pink);">
                    <h5 style="color:var(--accent-pink);">Action (调用工具):</h5>
                    <div class="content" style="font-family:monospace; font-size:0.85rem; margin-top:5px;"></div>
                </div>
                <div class="card step-card" id="react-o1" style="display:none; border-color:var(--success);">
                    <h5 style="color:var(--success);">Observation (环境返回):</h5>
                    <div class="content" style="font-size:0.85rem; margin-top:5px;"></div>
                </div>
                <div class="card step-card" id="react-t2" style="display:none; border-color:#FFD700;">
                    <h5 style="color:#FFD700;">Final Answer:</h5>
                    <div class="content" style="font-size:0.9rem; margin-top:5px; font-weight:bold;"></div>
                </div>
            </div>
        </div>
        <script>
            let reactStep = 0;
            
            function runReactAgent() {
                if (reactStep === 0) {
                    const block = document.getElementById('react-t1');
                    block.style.display = 'block';
                    block.querySelector('.content').textContent = "需要知道上海的天气，但我无法直接联网，应调用天气检索 API 工具。";
                    
                    const actBlock = document.getElementById('react-a1');
                    actBlock.style.display = 'block';
                    actBlock.querySelector('.content').textContent = "WeatherTool['Shanghai']";
                    reactStep = 1;
                } else if (reactStep === 1) {
                    const block = document.getElementById('react-o1');
                    block.style.display = 'block';
                    block.querySelector('.content').innerHTML = `<code>[天气 API 服务响应：上海，晴，气温 28℃]</code>`;
                    reactStep = 2;
                } else if (reactStep === 2) {
                    const block = document.getElementById('react-t2');
                    block.style.display = 'block';
                    block.querySelector('.content').textContent = "参考背景资料可知，上海现在的温度是 28℃，晴朗。";
                    reactStep = 3;
                }
            }

            document.getElementById('react-btn').addEventListener('click', runReactAgent);
            document.getElementById('react-reset-btn').addEventListener('click', () => {
                reactStep = 0;
                document.getElementById('react-t1').style.display = 'none';
                document.getElementById('react-a1').style.display = 'none';
                document.getElementById('react-o1').style.display = 'none';
                document.getElementById('react-t2').style.display = 'none';
            });
        </script>
    """
}

# 30 DPO
ADVANCED_TOPICS_3["30"] = {
    "folder_name": "30_dpo",
    "title": "DPO (Direct Preference Optimization)",
    "readme": r"""# 30 DPO (Direct Preference Optimization)

## 1. 这个模块在做什么
DPO（直接偏好优化）颠覆了传统的 RLHF 流程。传统 RLHF 需要训练奖励模型并使用复杂的 PPO 强化学习进行微调。DPO 证明了：通过数学变换，可以直接利用人类偏好对数据进行最大似然训练，直接调整策略模型。这完全省去了训练独立 Reward 模型和运行 PPO 训练的步骤，极大地简化了对齐过程。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 隐式奖励重构 | 将偏好损失函数中的奖励概率项转化为策略模型与参考模型 Logits 比值的对数 |

## 3. 核心公式
DPO 核心损失函数：
$$\mathcal{L}_{DPO}(\theta; \pi_{ref}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{ref}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{ref}(y_l \mid x)} \right) \right]$$
其中：
- $y_w$ 是被喜爱（Chosen）的答案，$y_l$ 是被拒绝（Rejected）的答案。
- $\pi_{ref}$ 是冻结不训练的参考基模型，用来约束新策略模型 $\pi_\theta$ 不发生过度变异。
- $\sigma$ 是 Sigmoid 激活函数。
- $\beta$ 是控制约束程度的超参数。

## 4. 小例子
如果一个问题，新策略模型输出 Chosen 答案的相对概率越来越大，而输出 Rejected 答案的概率在变小：
- 对数概率差比值 $\log \frac{\pi_\theta(y_w)}{\pi_{ref}(y_w)} - \log \frac{\pi_\theta(y_l)}{\pi_{ref}(y_l)}$ 变大。
- 经过 Sigmoid 之后，Loss 值向 0 收敛。
- 这能在没有任何 Reward 模型参与的情况下，直接惩罚错误回答、鼓励正确回答。

## 5. PyTorch 实现要点
```python
import torch
import torch.nn.functional as F

def dpo_loss(policy_chosen_logps, policy_rejected_logps, ref_chosen_logps, ref_rejected_logps, beta=0.1):
    # 计算比值
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    
    # 核心 DPO 公式项
    logits = pi_logratios - ref_logratios
    loss = -F.logsigmoid(beta * logits).mean()
    return loss
```

## 6. 看代码时重点关注什么
- DPO 损失不仅需要策略模型的前向推理（计算选定和拒绝答案的概率），也需要把相同的输入喂给已冻结的参考模型 $\pi_{ref}$ 计算 log 概率。
""",
    "demo_code": """import torch
import torch.nn.functional as F

beta = 0.5

# 模拟策略模型对 chosen/rejected 回答算出的 log 概率
policy_chosen_logps = torch.tensor([-1.2])   # 相当于概率约 30%
policy_rejected_logps = torch.tensor([-2.5]) # 相当于概率约 8%

# 模拟参考模型原先对应的 log 概率
ref_chosen_logps = torch.tensor([-1.5])
ref_rejected_logps = torch.tensor([-1.8])

# 计算公式内部各项
pi_ratios = policy_chosen_logps - policy_rejected_logps # -1.2 - (-2.5) = 1.3
ref_ratios = ref_chosen_logps - ref_rejected_logps      # -1.5 - (-1.8) = 0.3

# 策略相比参考模型的提升量
diff = pi_ratios - ref_ratios # 1.3 - 0.3 = 1.0
loss = -F.logsigmoid(beta * diff).mean()

print("DPO loss calculation steps:")
print("  Policy Log Ratios: ", pi_ratios.item())
print("  Ref Log Ratios:    ", ref_ratios.item())
print("  Delta Ratio difference: ", diff.item())
print("  Final DPO Loss:    ", loss.item())
""",
    "playground": """
        <div class="card">
            <h3>DPO Loss Preference Optimizer</h3>
            <p class="description">DPO 直接优化策略模型对喜爱和拒绝回答的概率。调节新策略模型输出概率比，观察 DPO Loss 的变化。</p>

            <div class="control-grid-2">
                <div class="control-group">
                    <label for="dpo-policy-w">策略对 Chosen 预测 log 概率: <span id="dpo-policy-w-val">-1.0</span></label>
                    <input type="range" id="dpo-policy-w" min="-3.0" max="-0.2" step="0.1" value="-1.0">
                </div>
                <div class="control-group">
                    <label for="dpo-policy-l">策略对 Rejected 预测 log 概率: <span id="dpo-policy-l-val">-2.0</span></label>
                    <input type="range" id="dpo-policy-l" min="-3.0" max="-0.2" step="0.1" value="-2.0">
                </div>
            </div>

            <div style="display:grid; grid-template-columns: 1fr 1fr; gap:15px; margin-top:20px;">
                <div class="card math-block" style="background: rgba(255,255,255,0.01); text-align:center;">
                    <h5>策略提升对比差 (Delta)</h5>
                    <div id="dpo-delta-out" style="font-size:2rem; font-weight:bold; color:var(--accent);">0.0</div>
                </div>
                <div class="card math-block" style="background: rgba(255,94,98,0.08); text-align:center; border-color:var(--accent-pink);">
                    <h5 style="color:#FF5E62;">DPO Loss 值</h5>
                    <div id="dpo-loss-out" style="font-size:2rem; font-weight:bold; color:#FF5E62;">0.00</div>
                </div>
            </div>
        </div>
        <script>
            function runDpoSim() {
                const w = parseFloat(document.getElementById('dpo-policy-w').value);
                const l = parseFloat(document.getElementById('dpo-policy-l').value);
                
                document.getElementById('dpo-policy-w-val').textContent = w.toFixed(1);
                document.getElementById('dpo-policy-l-val').textContent = l.toFixed(1);

                // Fix reference model probabilities for visualization
                const ref_w = -1.5;
                const ref_l = -1.5;

                const pi_ratio = w - l;
                const ref_ratio = ref_w - ref_l; // = 0

                const delta = pi_ratio - ref_ratio;
                const beta = 0.5;

                // Log sigmoid implementation
                const logsig = -Math.log(1 / (1 + Math.exp(-beta * delta)));

                document.getElementById('dpo-delta-out').textContent = delta.toFixed(2);
                document.getElementById('dpo-loss-out').textContent = logsig.toFixed(4);
            }

            document.getElementById('dpo-policy-w').addEventListener('input', runDpoSim);
            document.getElementById('dpo-policy-l').addEventListener('input', runDpoSim);
            runDpoSim();
        </script>
    """
}
