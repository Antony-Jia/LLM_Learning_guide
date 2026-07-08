# -*- coding: utf-8 -*-
# Advanced Chapters data containing README markdown text, PyTorch demo codes, and interactive HTML visualizers

ADVANCED_TOPICS = {}

# 02 BERT
ADVANCED_TOPICS["02"] = {
    "folder_name": "02_bert",
    "title": "BERT",
    "readme": r"""# 02 BERT (Masked Language Model)

## 1. 这个模块在做什么
BERT 是双向 Transformer 编码器。与传统 GPT 从左到右单向预测不同，BERT 通过掩码语言模型（Masked Language Model, MLM）在训练时遮盖部分 token（如 `[MASK]`），并让模型结合左右上下文来预测被遮盖的词。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 交叉熵损失 | 计算 MASK 处的词表分类概率损失 |
| 双向注意力 | 移除 Causal Mask，允许 Token 关注前后所有上下文 |

## 3. 核心公式
在被 MASK 的位置 $i$ 处，模型输出经过线性层映射到词表大小 $V$，得到 Logits $z_i \in \mathbb{R}^V$。
使用 Softmax 计算预测概率：
$$p_i = \text{softmax}(z_i)$$
MLM 预测损失（交叉熵）：
$$\mathcal{L}_{MLM} = -\log p_{i}(target)$$

## 4. 小例子
输入句子：`我 [MASK] 学习 深度学习`
如果模型在 `[MASK]` 处的词表输出分数（Logits）为：
- `喜欢`: 4.2
- `讨厌`: 0.8
- `手机`: -1.5
经过 Softmax 之后，“喜欢”概率最大，模型成功结合左右上下文预测出该词。

## 5. PyTorch 实现要点
```python
import torch
import torch.nn as nn

class MiniBERTMLM(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        # 简化双向 Transformer Encoder 加上一个 MLM Head
        self.encoder = nn.TransformerEncoderLayer(d_model=d_model, nhead=2, batch_first=True)
        self.mlm_head = nn.Linear(d_model, vocab_size)
        
    def forward(self, x):
        # 无 Causal Mask，双向可见
        h = self.encoder(x)
        logits = self.mlm_head(h)
        return logits
```

## 6. 看代码时重点关注什么
- 输入中被遮盖的部分被特殊 Token ID（如 `[MASK]`）代替。
- 注意力计算中没有下三角 Mask 限制，即 `attn_mask = None`，保证了“双向”特征提取。
""",
    "demo_code": """import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# 词表：[PAD, MASK, 我, 喜欢, 学习, 音乐, 编程]
vocab = ["PAD", "MASK", "我", "喜欢", "学习", "音乐", "编程"]
vocab_size = len(vocab)
d_model = 8

# 输入句子: "我 [MASK] 学习 编程" -> ID: [2, 1, 4, 6]
x_ids = torch.tensor([[2, 1, 4, 6]])
# 真实被 Mask 的词是 "喜欢" (ID: 3)
target = torch.tensor([3])

# 简单 Embedding 层
embed = nn.Embedding(vocab_size, d_model)
# 模拟单层双向 Transformer Encoder Layer
encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=2, dim_feedforward=16, batch_first=True)
mlm_head = nn.Linear(d_model, vocab_size)

# Forward pass
x_embed = embed(x_ids)
# 没有任何 mask，双向注意力
h = encoder_layer(x_embed)

# 提取被 MASK 位置（索引 1）的表征计算 Logits
mask_logits = mlm_head(h[0, 1]) 
probs = F.softmax(mask_logits, dim=-1)

print("Mask logits:", mask_logits.detach().numpy())
print("Predict Probabilities:")
for word, prob in zip(vocab, probs.detach().numpy()):
    print(f"  {word}: {prob:.4f}")
""",
    "playground": """
        <div class="card">
            <h3>Masked LM (MLM) Sandbox</h3>
            <p class="description">输入包含 `[MASK]` 的句子，点击预测，查看 BERT 是如何利用左右双向上下文预测被遮盖词的。</p>
            
            <div class="control-group">
                <label>选择输入句子 (用 [MASK] 遮盖一个词):</label>
                <select id="bert-sentence-select">
                    <option value="我 [MASK] 学习 编程">我 [MASK] 学习 编程</option>
                    <option value="人工智能 [MASK] 改变 世界">人工智能 [MASK] 改变 世界</option>
                    <option value="今天 天气 [MASK] 适合 运动">今天 天气 [MASK] 适合 运动</option>
                </select>
            </div>
            
            <div style="display: flex; gap: 10px; margin-bottom: 20px;">
                <button id="bert-predict-btn" class="btn">运行双向预测</button>
            </div>

            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px;">
                <div class="card" style="background: rgba(255, 255, 255, 0.015);">
                    <h5 style="color: var(--accent);">双向注意力流 (Bidirectional Attention)</h5>
                    <div style="display: flex; justify-content: space-between; margin-top: 15px; text-align: center;" id="bert-flow-container">
                        <!-- Tokens flow -->
                    </div>
                    <div style="margin-top: 20px; font-size: 0.8rem; color: var(--text-muted); text-align: center;">
                        [双向注意：每个 Token 可以同时看左边和右边的词]
                    </div>
                </div>

                <div class="card" style="background: rgba(255, 255, 255, 0.015);">
                    <h5 style="color: var(--success); margin-bottom: 10px;">[MASK] 处的预测词表概率</h5>
                    <div id="bert-output-probs" style="display: flex; flex-direction: column; gap: 10px;">
                        <!-- Predictions -->
                    </div>
                </div>
            </div>
        </div>
        <script>
            const bertVocabs = {
                "我 [MASK] 学习 编程": [
                    {word: "喜欢", prob: 0.72},
                    {word: "正在", prob: 0.15},
                    {word: "开始", prob: 0.08},
                    {word: "拒绝", prob: 0.05}
                ],
                "人工智能 [MASK] 改变 世界": [
                    {word: "正在", prob: 0.65},
                    {word: "已经", prob: 0.22},
                    {word: "试图", prob: 0.10},
                    {word: "不能", prob: 0.03}
                ],
                "今天 天气 [MASK] 适合 运动": [
                    {word: "很好", prob: 0.58},
                    {word: "晴朗", prob: 0.32},
                    {word: "糟糕", prob: 0.08},
                    {word: "下雨", prob: 0.02}
                ]
            };

            function runBertPredict() {
                const sentence = document.getElementById('bert-sentence-select').value;
                const tokens = sentence.split(' ');
                
                // Render flow
                const flowContainer = document.getElementById('bert-flow-container');
                flowContainer.innerHTML = '';
                tokens.forEach((t, idx) => {
                    const block = document.createElement('div');
                    block.className = 'flow-block';
                    block.style.borderColor = t === '[MASK]' ? 'var(--accent-pink)' : 'var(--accent)';
                    block.innerHTML = `<strong>${t}</strong><br><span style="font-size:0.7rem; color:var(--text-muted);">h<sub>${idx}</sub></span>`;
                    flowContainer.appendChild(block);
                });

                // Render outputs
                const predictions = bertVocabs[sentence];
                const outContainer = document.getElementById('bert-output-probs');
                outContainer.innerHTML = '';
                
                predictions.forEach((pred, idx) => {
                    const pct = (pred.prob * 100).toFixed(0);
                    const row = document.createElement('div');
                    row.innerHTML = `
                        <div style="display:flex; justify-content:space-between; font-size:0.85rem; margin-bottom:4px;">
                            <span>${pred.word}</span>
                            <span>${pct}%</span>
                        </div>
                        <div style="background: rgba(255,255,255,0.05); height:8px; border-radius:4px; overflow:hidden;">
                            <div style="background: var(--success); height:100%; width:${pct}%; transition: width 0.3s;"></div>
                        </div>
                    `;
                    outContainer.appendChild(row);
                });
            }

            document.getElementById('bert-predict-btn').addEventListener('click', runBertPredict);
            document.getElementById('bert-sentence-select').addEventListener('change', runBertPredict);

            runBertPredict();
        </script>
    """
}

# 03 GPT
ADVANCED_TOPICS["03"] = {
    "folder_name": "03_gpt",
    "title": "GPT (Causal Mask)",
    "readme": r"""# 03 GPT (Causal Autoregressive Masking)

## 1. 这个模块在做什么
GPT 是单向自回归 Transformer 解码器。与 BERT 双向模式不同，为了实现文本生成，GPT 在计算自注意力时必须使用下三角掩码（Causal Mask），确保当前 Token 只能关注自身和历史 Token，而不能“提前偷看”未来的词。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 矩阵下三角化 | 过滤自注意力权重矩阵的右上角 |
| 极值逼近 | 将不可见位置注意力分数设为负无穷 $-\infty$ 使得 Softmax 之后为 0 |

## 3. 核心公式
在自注意力计算中，原始点积注意力分数为：
$$\text{Score} = \frac{Q K^T}{\sqrt{d_k}}$$
引入 Causal Mask 矩阵 $M$：
$$M_{i, j} = \begin{cases} 0 & \text{if } i \geq j \\ -\infty & \text{if } i < j \end{cases}$$
掩码点积注意力为：
$$A = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M\right)$$

## 4. 小例子
在计算第三个词 `学习` 的注意力时：
- $i=2$ (代表 `学习`)
- $M_{2, j} = [0, 0, 0, -\infty, -\infty, \dots]$
- 经过 Softmax，第四个词及后面的权重变成 $0$。因此，`学习` 只和前文的 `我`、`喜欢` 以及自身产生关联。

## 5. PyTorch 实现要点
```python
import torch

seq_len = 4
# 创建下三角掩码矩阵
mask = torch.triu(torch.full((seq_len, seq_len), float('-inf')), diagonal=1)
# mask 形状:
# [[  0, -inf, -inf, -inf],
#  [  0,   0, -inf, -inf],
#  [  0,   0,   0, -inf],
#  [  0,   0,   0,   0]]
```

## 6. 看代码时重点关注什么
- `torch.triu(..., diagonal=1)` 或 `torch.tril` 用于生成下三角掩码。
- 加法运算 `scores + mask` 在 Softmax 之前执行，这是自回归生成的关键。
""",
    "demo_code": """import torch
import torch.nn.functional as F

seq_len = 4
d_k = 2

# 随机 Query 和 Key
Q = torch.randn(1, seq_len, d_k)
K = torch.randn(1, seq_len, d_k)

# 1. 计算原始点积分数
scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)
print("Raw Scores (before mask):")
print(scores[0].detach().numpy())

# 2. 生成 Causal Mask (上三角为 -inf, 对角线 diagonal=1 开始)
mask = torch.triu(torch.full((seq_len, seq_len), float('-inf')), diagonal=1)
print("\\nCausal Mask M:")
print(mask.numpy())

# 3. 加上 Mask 并做 Softmax
masked_scores = scores + mask
weights = F.softmax(masked_scores, dim=-1)

print("\\nAttention Weights A (Softmax output):")
print(weights[0].detach().numpy())
# 右上角（未来位置）的权重应全部为 0.00
""",
    "playground": """
        <div class="card">
            <h3>Causal Mask Matrix Visualizer</h3>
            <p class="description">自回归语言模型（如 GPT）为了防止偷看未来 Token，会在 Attention 矩阵右上角加上 $-\\infty$。滑动步骤，观察遮盖的变化过程。</p>
            
            <div class="control-group">
                <label for="gpt-step-range">当前生成到第几个词 (Step): <span id="gpt-step-val">1</span></label>
                <input type="range" id="gpt-step-range" min="1" max="4" value="1">
            </div>

            <div style="display: grid; grid-template-columns: 1.2fr 1fr; gap: 20px; margin-top: 20px;">
                <div>
                    <h5 style="color: var(--accent); margin-bottom: 10px;">Attention 掩码矩阵 (4 x 4)</h5>
                    <div id="gpt-mask-grid" class="matrix-grid" style="grid-template-columns: repeat(4, 1fr);"></div>
                </div>
                <div style="display:flex; flex-direction:column; justify-content:center;">
                    <div class="card" style="background: rgba(255,255,255,0.015); border-color: var(--border);">
                        <h5>运行解释:</h5>
                        <p id="gpt-explanation-text" style="font-size: 0.85rem; line-height: 1.5; color: var(--text-secondary);"></p>
                    </div>
                </div>
            </div>
        </div>
        <script>
            const gptWords = ["我", "喜欢", "学习", "AI"];
            
            function renderGptMask() {
                const step = parseInt(document.getElementById('gpt-step-range').value);
                document.getElementById('gpt-step-val').textContent = step;

                const grid = document.getElementById('gpt-mask-grid');
                grid.innerHTML = '';

                for(let r=0; r<4; r++) {
                    for(let c=0; c<4; c++) {
                        const cell = document.createElement('div');
                        cell.className = 'matrix-cell';
                        
                        if (c > r) {
                            // Masked position
                            cell.innerHTML = '<span style="color:var(--accent-pink)">-∞</span><br><span style="font-size:0.65rem; color:var(--text-muted)">遮蔽</span>';
                            cell.style.backgroundColor = 'rgba(239, 68, 68, 0.15)';
                        } else {
                            // Allowed position
                            cell.innerHTML = `<span>0.0</span><br><span style="font-size:0.65rem; color:var(--success)">可见</span>`;
                            cell.style.backgroundColor = 'rgba(16, 185, 129, 0.1)';
                        }
                        
                        // Highlight current row query
                        if (r === step - 1) {
                            cell.style.border = '1.5px solid #fff';
                            if (c <= r) {
                                cell.style.backgroundColor = 'rgba(0, 242, 254, 0.2)';
                            }
                        }
                        grid.appendChild(cell);
                    }
                }

                // Explanations
                const activeQuery = gptWords[step-1];
                const visibleKeys = gptWords.slice(0, step).join(', ');
                document.getElementById('gpt-explanation-text').innerHTML = `
                    当前 Query Token 是 <strong>"${activeQuery}"</strong>。<br><br>
                    它<strong>只能</strong>和历史的 [${visibleKeys}] 计算关注权重。<br><br>
                    未来的 Token 被掩码为 <code>-inf</code>，在 Softmax 后权重绝对为 0，防止了信息泄露。
                `;
            }

            document.getElementById('gpt-step-range').addEventListener('input', renderGptMask);
            renderGptMask();
        </script>
    """
}

# 04 GPT-2
ADVANCED_TOPICS["04"] = {
    "folder_name": "04_gpt_2",
    "title": "GPT-2",
    "readme": r"""# 04 GPT-2 (Zero-shot & Scaling)

## 1. 这个模块在做什么
GPT-2 证明了在海量无监督数据上训练的自回归语言模型，不需要微调就能在多种任务上展现出极佳的“零样本”（Zero-shot）泛化能力。为了稳定更深的网络结构，GPT-2 对 LayerNorm 位置进行了调整（Pre-LN），并对残差投影层的初始化权重进行了按层数缩放。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 初始化权重衰减 | 防止深层网络前向和反向传播中方差爆炸 |
| 概率最大化预测 | 零样本模式下通过自回归生成特定任务文本 |

## 3. 核心公式
对于第 $N$ 层残差连接，GPT-2 在初始化参数时，将残差层投影权重除以 $\sqrt{2N}$（$N$ 是残差层数）：
$$W \sim \mathcal{N}\left(0, \frac{\sigma^2}{2N}\right)$$
这样可以控制残差积累的方差，让深层网络的输出方差保持在合理区间。

## 4. 小例子
如果有 24 层的 GPT-2 Medium 结构：
- 在第 24 层上，其残差投影矩阵的初始化权重乘上系数 $1/\sqrt{2 \times 24} \approx 0.144$。
- 这能够大大缩小深层对主干通道输入带来的剧烈抖动。

## 5. PyTorch 实现要点
```python
import torch
import torch.nn as nn

class GPT2BlockInit(nn.Module):
    def __init__(self, d_model, n_layers):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)
        # 针对残差输出映射层进行特殊初始化缩放
        with torch.no_grad():
            self.proj.weight.normal_(mean=0.0, std=0.02 / (2 * n_layers) ** 0.5)
```

## 6. 看代码时重点关注什么
- 关注初始化部分对残差层权重的处理。
- GPT-2 默认采用 Pre-LN 结构，即 `x + LayerNorm(Sublayer(x))`。
""",
    "demo_code": """import torch
import torch.nn as nn

n_layers = 12
d_model = 16

class MiniGPT2Block(nn.Module):
    def __init__(self, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.linear1 = nn.Linear(d_model, d_model)
        self.linear2 = nn.Linear(d_model, d_model)
        
        # 初始化权重
        with torch.no_grad():
            # 标准初始化
            self.linear1.weight.normal_(mean=0.0, std=0.02)
            # 针对残差输出的特殊初始化缩放 1 / sqrt(2 * n_layers)
            self.linear2.weight.normal_(mean=0.0, std=0.02 / ((2 * n_layers) ** 0.5))

block = MiniGPT2Block(layer_idx=11)
print("Standard linear weight std deviation:", block.linear1.weight.std().item())
print("Scaled residual linear weight std deviation:")
print(block.linear2.weight.std().item())
print("Theoretical target std:", 0.02 / (24 ** 0.5))
""",
    "playground": """
        <div class="card">
            <h3>Zero-shot Task Prompt Formatter</h3>
            <p class="description">GPT-2 不需要微调，而是通过修改 Prompt 模板把所有任务转为自回归预测。点击任务查看 Prompt 的结构如何引导零样本输出。</p>
            
            <div style="display:flex; gap:10px; margin-bottom: 20px;">
                <button class="btn ce-target-btn active" onclick="selectGpt2Task('translate')">机器翻译</button>
                <button class="btn ce-target-btn" onclick="selectGpt2Task('summarize')">文本摘要</button>
                <button class="btn ce-target-btn" onclick="selectGpt2Task('qa')">问答系统</button>
            </div>

            <div class="card math-block" style="background: rgba(255,255,255,0.015);">
                <h5>格式化 Prompt 输入 (送入 GPT-2 模型):</h5>
                <pre id="gpt2-prompt-preview" style="background: rgba(0,0,0,0.3) !important; color:#00FF87; padding: 10px; border-radius: 6px;"></pre>
            </div>

            <div class="card math-block" style="background: rgba(16,185,129,0.05); border-color:var(--success);">
                <h5>模型继续预测 (Next Token Prediction):</h5>
                <div id="gpt2-prediction-output" style="font-family: monospace; font-size: 1rem; color:#fff;"></div>
            </div>
        </div>
        <script>
            const gpt2Tasks = {
                translate: {
                    prompt: "Translate English to French:\\nEnglish: The weather is beautiful today.\\nFrench:",
                    predict: " Le temps est magnifique aujourd'hui."
                },
                summarize: {
                    prompt: "Deep learning is a subset of machine learning, which is a subset of artificial intelligence. It mimics the human brain structure.\\nTL;DR:",
                    predict: " Deep learning is an AI subset mimicking brain structure."
                },
                qa: {
                    prompt: "Q: What is the capital of China?\\nA:",
                    predict: " Beijing."
                }
            };

            function selectGpt2Task(taskKey) {
                document.querySelectorAll('.ce-target-btn').forEach(btn => btn.classList.remove('active'));
                event.target.classList.add('active');

                const data = gpt2Tasks[taskKey];
                document.getElementById('gpt2-prompt-preview').textContent = data.prompt;
                document.getElementById('gpt2-prediction-output').textContent = data.predict;
            }

            selectGpt2Task('translate');
        </script>
    """
}

# 05 Scaling Laws
ADVANCED_TOPICS["05"] = {
    "folder_name": "05_scaling_laws",
    "title": "Scaling Laws",
    "readme": r"""# 05 Scaling Laws (模型扩展定律)

## 1. 这个模块在做什么
OpenAI 的 Kaplan 等人指出，自回归神经语言模型的性能（交叉熵 Loss）与模型参数量 $N$、数据集大小 $D$ 以及总计算量 $C$ 呈幂律关系（Power-law Scaling Laws），而与网络宽度或深度等超参数关系不大。这使我们能用小模型预测超大模型的最终收敛损失。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 幂律函数 (Power law) | 描述 Loss 随参数/计算量增加的负指数幂衰减 |
| 多变量边界约束 | 在有限计算资源下分配 $N$ 和 $D$ |

## 3. 核心公式
当模型不受数据限制（Data-unconstrained）或不受模型大小限制时，经验交叉熵损失 $L$ 满足：
$$L(N) \approx \left(\frac{N_c}{N}\right)^{\alpha_N}$$
$$L(D) \approx \left(\frac{D_c}{D}\right)^{\alpha_D}$$
其中 $N_c \approx 8.8 \times 10^{13}$, $\alpha_N \approx 0.076$。
对于给定计算量 $C \approx 6ND$：
$$L(C) \approx \left(\frac{C_c}{C}\right)^{\alpha_C}, \quad \alpha_C \approx 0.054$$

## 4. 小例子
如果我们将模型大小 $N$ 扩大 10 倍：
- 预测 Loss 大约会缩小到原本的 $10^{-0.076} \approx 0.84$ 倍。
- 只要有足够的训练数据 $D$，性能提升是非常确定的。

## 5. PyTorch 实现要点
```python
# 扩展定律是宏观分析工具，没有直接对应的神经网络层
# 下面展示如何利用 Kaplan 定律公式预测所需 Loss
def predict_kaplan_loss(n_params):
    n_c = 8.8e13
    alpha_n = 0.076
    return (n_c / n_params) ** alpha_n
```

## 6. 看代码时重点关注什么
- $\alpha_N$ 和 $\alpha_D$ 是负指数。意味着曲线下降速度会随着规模扩大越来越慢（收益递减），但不会停止。
""",
    "demo_code": """import numpy as np

# 预设 Kaplan 公式常数
N_c = 8.8e13
alpha_N = 0.076

def compute_kaplan_loss(N):
    \"\"\"
    N: 模型非嵌入参数量 (number of non-embedding parameters)
    \"\"\"
    return (N_c / N) ** alpha_N

# 测试不同参数量下的预测 Loss
sizes = [1e6, 1e7, 1e8, 1e9, 1e10] # 1M 到 10B
print("Kaplan et al. Scaling Law Predictions:")
for s in sizes:
    loss = compute_kaplan_loss(s)
    print(f"  Model Size: {s/1e6:7.1f}M params -> Predicted Test Loss: {loss:.4f}")
""",
    "playground": """
        <div class="card">
            <h3>Kaplan Power-law Scaling Simulator</h3>
            <p class="description">拖动滑块调节参数量 $N$ 与计算量 $C$，查看幂律曲线预测的交叉熵损失变化。</p>
            
            <div class="control-grid-2">
                <div class="control-group">
                    <label for="sl-params">参数量 N (10M - 100B): <span id="sl-params-val">100M</span></label>
                    <input type="range" id="sl-params" min="7" max="11" step="0.5" value="8">
                </div>
                <div class="control-group">
                    <label>对应计算量 C (~6ND):</label>
                    <div id="sl-compute-val" style="font-family:monospace; color:var(--accent); margin-top:8px;"></div>
                </div>
            </div>

            <div style="margin-top:20px;">
                <h5 style="margin-bottom:10px;">模型参数 vs 预测损失 L(N)</h5>
                <canvas id="sl-chart" width="450" height="220" style="background: rgba(15, 23, 42, 0.6); border-radius: 8px; border: 1px solid var(--border);"></canvas>
            </div>
        </div>
        <script>
            function getKaplanLoss(N) {
                return Math.pow(8.8e13 / N, 0.076);
            }

            function drawSlChart() {
                const sliderVal = parseFloat(document.getElementById('sl-params').value);
                const N = Math.pow(10, sliderVal);
                
                // Display formatting
                let displayStr = "";
                if(N >= 1e9) displayStr = (N/1e9).toFixed(1) + "B";
                else displayStr = (N/1e6).toFixed(0) + "M";
                document.getElementById('sl-params-val').textContent = displayStr;

                // 6ND compute approximation (assume D = 20 * N as Chinchilla)
                const D = 20 * N;
                const C = 6 * N * D;
                document.getElementById('sl-compute-val').textContent = C.toExponential(2) + " FLOPs";

                // Draw curve
                const canvas = document.getElementById('sl-chart');
                const ctx = canvas.getContext('2d');
                ctx.clearRect(0, 0, canvas.width, canvas.height);

                // Grid
                ctx.strokeStyle = 'rgba(255,255,255,0.03)';
                ctx.lineWidth = 1;
                for(let x=0; x<canvas.width; x+=40) {
                    ctx.beginPath(); ctx.moveTo(x,0); ctx.lineTo(x,canvas.height); ctx.stroke();
                }
                for(let y=0; y<canvas.height; y+=35) {
                    ctx.beginPath(); ctx.moveTo(0,y); ctx.lineTo(canvas.width,y); ctx.stroke();
                }

                // Axis
                ctx.strokeStyle = 'rgba(255,255,255,0.15)';
                ctx.beginPath(); ctx.moveTo(30, 20); ctx.lineTo(30, canvas.height-20); ctx.lineTo(canvas.width-20, canvas.height-20); ctx.stroke();

                // Plot line
                ctx.strokeStyle = '#00F2FE';
                ctx.lineWidth = 2.5;
                ctx.beginPath();
                
                const minLog = 7;
                const maxLog = 11;
                const spanLog = maxLog - minLog;
                const plotWidth = canvas.width - 60;
                const plotHeight = canvas.height - 60;

                for(let px=0; px<=plotWidth; px++) {
                    const pct = px / plotWidth;
                    const logN = minLog + pct * spanLog;
                    const valN = Math.pow(10, logN);
                    const l = getKaplanLoss(valN);
                    
                    // map l [1.5, 3.5] to y
                    const yPct = (l - 1.5) / 2.0;
                    const py = canvas.height - 30 - (1 - yPct) * plotHeight;
                    const px_coord = 30 + px;

                    if(px === 0) ctx.moveTo(px_coord, py);
                    else ctx.lineTo(px_coord, py);
                }
                ctx.stroke();

                // Plot current node
                const currentLoss = getKaplanLoss(N);
                const nodeX = 30 + ((sliderVal - minLog) / spanLog) * plotWidth;
                const nodeY = canvas.height - 30 - (1 - (currentLoss - 1.5)/2.0) * plotHeight;

                ctx.fillStyle = '#FF5E62';
                ctx.beginPath();
                ctx.arc(nodeX, nodeY, 6, 0, Math.PI*2);
                ctx.fill();

                ctx.fillStyle = '#fff';
                ctx.font = '10px sans-serif';
                ctx.fillText(`L = ${currentLoss.toFixed(3)}`, nodeX + 10, nodeY - 6);
            }

            document.getElementById('sl-params').addEventListener('input', drawSlChart);
            drawSlChart();
        </script>
    """
}

# 06 GPT-3
ADVANCED_TOPICS["06"] = {
    "folder_name": "06_gpt_3",
    "title": "GPT-3",
    "readme": r"""# 06 GPT-3 (In-Context Learning)

## 1. 这个模块在做什么
GPT-3 将自回归语言模型扩大到 1750 亿参数。GPT-3 发现，当模型足够大时，它可以通过上下文学习（In-Context Learning / Few-shot Prompting）完成任务。你只需在 Prompt 中提供几个例子（Exemplars），模型就能学到任务规律并直接生成正确答案，完全不需要更新梯度或微调参数。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 联想记忆 / 条件概率 | 在上下文激活注意力，根据输入样例预测下文分布 |

## 3. 核心公式
在少量样本推理中，模型的输出 $y^*$ 是基于前文的提示词样例 $C = \{(x_1, y_1), \dots, (x_k, y_k)\}$ 和当前查询 $x^*$ 的条件概率最大化结果：
$$y^* = \arg\max_{y} \prod_{t=1}^{T} P\left(w_t \mid C, x^*, w_{<t}\right)$$

## 4. 小例子
输入提示词：
```text
苹果 -> 红色
香蕉 -> 黄色
草莓 -> 红色
西瓜 -> [等待模型输出]
```
大模型读取该序列后，注意力头将 `西瓜` 与历史中的 `草莓`、`苹果` 等分类关联起来，从而极大提升了预测输出 `绿色` 的条件概率。

## 5. PyTorch 实现要点
```python
# 上下文学习不需要在 PyTorch 中改变模型结构
# 关键在于准备 Prompt 的格式并限制 Autoregressive Decoding
def get_few_shot_prompt(exemplars, query):
    prompt = ""
    for ex in exemplars:
        prompt += f"Input: {ex['input']}\\nOutput: {ex['output']}\\n"
    prompt += f"Input: {query}\\nOutput:"
    return prompt
```

## 6. 看代码时重点关注什么
- 模型的参数是完全冻结的（`requires_grad = False`）。
- 涌现（Emergent）能力：只有当模型参数超过一定门槛，few-shot 推理的能力才会显著增强。
""",
    "demo_code": """# 模拟 In-Context Learning (上下文学习) 时的条件概率偏移
import torch
import torch.nn.functional as F

# 假设模型对 "绿色" 和 "红色" 在没有 context 时的先验分数
# 我们模拟 Query 是 "西瓜"
raw_logits = torch.tensor([1.2, 1.1]) # [红色, 绿色]

# 假设加上 3 个样例后的注意力加权投影偏移 (增加对绿色的相似度得分)
context_attention_bias = torch.tensor([-0.2, 1.8])

# 计算加权后的最终得分
final_logits = raw_logits + context_attention_bias
probs_before = F.softmax(raw_logits, dim=-1)
probs_after = F.softmax(final_logits, dim=-1)

print("Prior Probabilities (without In-Context Examples):")
print(f"  红色: {probs_before[0]:.4f}, 绿色: {probs_before[1]:.4f}")
print("\\nPosterior Probabilities (with In-Context Examples):")
print(f"  红色: {probs_after[0]:.4f}, 绿色: {probs_after[1]:.4f}")
""",
    "playground": """
        <div class="card">
            <h3>Few-shot Prompt Constructor</h3>
            <p class="description">向上下文添加不同数量的示例，看看它是如何帮助 GPT-3 在不修改权重的情况下理解任务的。</p>
            
            <div class="control-group">
                <label>添加示例数量 (Shot Number):</label>
                <div style="display:flex; gap:10px;">
                    <button class="btn btn-secondary shot-btn active" onclick="setShot(0)">0-Shot</button>
                    <button class="btn btn-secondary shot-btn" onclick="setShot(1)">1-Shot</button>
                    <button class="btn btn-secondary shot-btn" onclick="setShot(3)">3-Shot</button>
                </div>
            </div>

            <div class="card math-block" style="background: rgba(255,255,255,0.015);">
                <h5>送入模型的 Prompt 文本:</h5>
                <pre id="prompt-preview" style="background: rgba(0,0,0,0.3) !important; color:#00F2FE; white-space:pre-wrap; font-size:0.85rem; padding: 10px; border-radius:6px;"></pre>
            </div>
            
            <div id="shot-status-box" class="card math-block" style="background: rgba(0, 255, 135, 0.05); border-color: var(--success); font-size: 0.9rem;">
                <!-- Status explanation -->
            </div>
        </div>
        <script>
            const shotExemplars = [
                {q: "1 + 1", a: "2"},
                {q: "5 + 3", a: "8"},
                {q: "12 - 4", a: "8"}
            ];
            const testQuery = "7 + 6";

            function setShot(num) {
                document.querySelectorAll('.shot-btn').forEach((btn, i) => {
                    if ((i === 0 && num === 0) || (i === 1 && num === 1) || (i === 2 && num === 3)) {
                        btn.classList.add('active');
                    } else {
                        btn.classList.remove('active');
                    }
                });

                let prompt = "";
                for(let i=0; i<num; i++) {
                    prompt += `输入: ${shotExemplars[i].q}\\n输出: ${shotExemplars[i].a}\\n---\\n`;
                }
                prompt += `输入: ${testQuery}\\n输出:`;
                
                document.getElementById('prompt-preview').textContent = prompt;

                // Set status text
                const statusBox = document.getElementById('shot-status-box');
                if (num === 0) {
                    statusBox.innerHTML = `<strong>0-Shot 预测难度高:</strong><br>模型只看到了 "输入: 7 + 6 输出:"，需要依赖强大的常识直接猜出这是加法运算并给出数字。对于复杂问题极易出错。`;
                } else if (num === 1) {
                    statusBox.innerHTML = `<strong>1-Shot 给出格式指引:</strong><br>提供了一个示例，模型看到输入输出的分隔格式，能够激活部分注意力，准确输出结果的可能性大大增加。`;
                } else {
                    statusBox.innerHTML = `<strong>3-Shot 上下文泛化:</strong><br>多个示例强化了模型内部的数学加减法则表征，注意力分数高度聚焦在正确运算结果上，能够最稳定地生成 <code>13</code>。`;
                }
            }

            setShot(0);
        </script>
    """
}

# 07 The Pile
ADVANCED_TOPICS["07"] = {
    "folder_name": "07_the_pile",
    "title": "The Pile",
    "readme": r"""# 07 The Pile (Large Scale Pretraining Dataset)

## 1. 这个模块在做什么
The Pile 是一个 825GB 的高质量多源英文文本数据集。它证明了预训练数据集的质量和多样性对于提高大语言模型的跨域泛化能力至关重要。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 信息熵 (Entropy) | 衡量不同子数据集（如 Wikipedia 与 Github）的数据丰富度与不确定性 |
| 加权组合采样 | 根据交叉熵变化趋势计算各子数据集的采样权重 |

## 3. 核心公式
对于来自 $K$ 个子数据集的数据源，其总概率分布表示为加权组合：
$$P_{Pile}(x) = \sum_{k=1}^{K} w_k P_k(x)$$
为了让模型在各领域表现均衡，我们可以通过衡量模型在各个验证集上的交叉熵损失（BPC, Bits Per Character）来调整权重 $w_k$。

## 4. 小例子
如果模型在 `GitHub` 代码集上的 Loss 居高不下，而 `Wikipedia` 的 Loss 已经收敛：
- 我们可以适当提高 $w_{GitHub}$ 权重。
- 让模型在训练时看到更多代码，从而优化其在代码生成上的表现。

## 5. PyTorch 实现要点
```python
# 在 PyTorch 数据加载层模拟加权数据采样
import torch
from torch.utils.data import WeightedRandomSampler, DataLoader

# 假设 3 个子数据集，设置其采样权重
dataset_weights = [0.5, 0.3, 0.2] # Wiki, GitHub, Books
# 通过 WeightedRandomSampler 实现概率读取
```

## 6. 看代码时重点关注什么
- 大模型训练并不是盲目混合数据，而是通过精心调配权重 $w_k$ 来避免模型偏科。
""",
    "demo_code": """# 模拟 Pile 里的加权随机数据流采样
import torch
from torch.utils.data import Sampler

class WeightedDatasetSampler(Sampler):
    def __init__(self, data_sources, weights, num_samples):
        self.data_sources = data_sources
        self.weights = torch.DoubleTensor(weights)
        self.num_samples = num_samples
        
    def __iter__(self):
        # 按照权重概率生成采样数据源索引
        sampled_indices = torch.multinomial(self.weights, self.num_samples, replacement=True)
        return iter(sampled_indices.tolist())

# 三个数据源：0: Wikipedia, 1: GitHub, 2: Academic Papers
sources = ["Wikipedia", "GitHub", "Academic Papers"]
weights = [0.2, 0.6, 0.2] # 提高 GitHub 的采样概率

sampler = WeightedDatasetSampler(sources, weights, num_samples=10)
print("Sampled Stream of Data Sources:")
for idx, source_idx in enumerate(sampler):
    print(f"  Step {idx+1}: Loading batch from -> {sources[source_idx]}")
""",
    "playground": """
        <div class="card">
            <h3>Byte Pair Encoding (BPE) Merger</h3>
            <p class="description">The Pile 等海量文本数据需要通过 BPE 算法压缩为 Token ID。在下方查看最频繁相邻字符是如何被一步步合并为新词元 (Token) 的。</p>

            <div class="control-group">
                <label for="bpe-input">输入待合并文本 (包含高频重复字):</label>
                <input type="text" id="bpe-input" value="abacaba_abacaba" style="font-family:monospace;">
            </div>

            <div style="display:flex; gap:10px;">
                <button class="btn" id="bpe-step-btn">合并下一个高频对 (BPE Merge)</button>
                <button class="btn btn-secondary" id="bpe-reset-btn">重置</button>
            </div>

            <div style="display:grid; grid-template-columns: 1fr 1fr; gap:15px; margin-top:20px;">
                <div class="card" style="background: rgba(255,255,255,0.015);">
                    <h5>当前分词状态 (Tokens List):</h5>
                    <div id="bpe-tokens-container" class="vocab-tags"></div>
                </div>
                <div class="card" style="background: rgba(255,255,255,0.015);">
                    <h5>合并日志:</h5>
                    <div id="bpe-merge-log" style="font-family:monospace; font-size:0.8rem; height:120px; overflow-y:auto; line-height:1.5;"></div>
                </div>
            </div>
        </div>
        <script>
            let bpeTokens = [];
            let mergeHistory = [];

            function initBpe() {
                const text = document.getElementById('bpe-input').value;
                bpeTokens = text.split('');
                mergeHistory = [];
                document.getElementById('bpe-merge-log').innerHTML = '';
                renderBpe();
            }

            function findMostFrequentPair() {
                const counts = {};
                for(let i=0; i<bpeTokens.length - 1; i++) {
                    const pair = bpeTokens[i] + ',' + bpeTokens[i+1];
                    counts[pair] = (counts[pair] || 0) + 1;
                }
                
                let maxCount = 0;
                let bestPair = null;
                for(const pair in counts) {
                    if(counts[pair] > maxCount && counts[pair] > 1) {
                        maxCount = counts[pair];
                        bestPair = pair;
                    }
                }
                return { bestPair, count: maxCount };
            }

            function mergeBpe() {
                const { bestPair, count } = findMostFrequentPair();
                const log = document.getElementById('bpe-merge-log');
                if(!bestPair) {
                    log.innerHTML += "<span style='color:var(--text-muted)'>已无可合并的高频字符对。</span><br>";
                    return;
                }

                const [p1, p2] = bestPair.split(',');
                const merged = p1 + p2;
                
                const newTokens = [];
                let i = 0;
                while (i < bpeTokens.length) {
                    if (i < bpeTokens.length - 1 && bpeTokens[i] === p1 && bpeTokens[i+1] === p2) {
                        newTokens.push(merged);
                        i += 2;
                    } else {
                        newTokens.push(bpeTokens[i]);
                        i += 1;
                    }
                }
                
                bpeTokens = newTokens;
                log.innerHTML += `合并对 <strong>'${p1}' + '${p2}'</strong> -> <strong>'${merged}'</strong> (共出现 ${count} 次)<br>`;
                renderBpe();
            }

            function renderBpe() {
                const container = document.getElementById('bpe-tokens-container');
                container.innerHTML = '';
                bpeTokens.forEach((tok, idx) => {
                    const span = document.createElement('span');
                    span.className = 'vocab-tag';
                    span.style.borderColor = 'var(--accent)';
                    span.textContent = tok;
                    container.appendChild(span);
                });
            }

            document.getElementById('bpe-step-btn').addEventListener('click', mergeBpe);
            document.getElementById('bpe-reset-btn').addEventListener('click', initBpe);
            document.getElementById('bpe-input').addEventListener('input', initBpe);

            initBpe();
        </script>
    """
}

# 08 Chinchilla
ADVANCED_TOPICS["08"] = {
    "folder_name": "08_chinchilla",
    "title": "Chinchilla Scaling Laws",
    "readme": r"""# 08 Chinchilla (Compute-optimal Scaling Laws)

## 1. 这个模块在做什么
DeepMind 的 Hoffmann 等人重新评估了扩展定律。他们指出，在给定的计算预算 $C$ 下，参数量 $N$ 与训练 Token 数 $D$ 应该等比例扩展（而不是像 GPT-3 那样只增大参数却不增加训练数据）。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 拉格朗日乘子法 | 在计算量约束 $C = 6ND$ 下求解 Loss 的极小值点 |
| 指数求解 | 通过拟合实验数据求得 $N$ 与 $D$ 的最优缩放系数 |

## 3. 核心公式
Loss 表达式拟合为：
$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}$$
在 $C = 6ND$ 的约束下，计算最优分配（Compute-optimal）解为：
$$N_{opt} = \left(\frac{\beta A}{\alpha B}\right)^{\frac{1}{\alpha + \beta}} \left(\frac{C}{6}\right)^{a}$$
$$D_{opt} = \left(\frac{\alpha B}{\beta A}\right)^{\frac{1}{\alpha + \beta}} \left(\frac{C}{6}\right)^{b}$$
其中 $a = \frac{\beta}{\alpha+\beta}$, $b = \frac{\alpha}{\alpha+\beta}$。实验得出 $\alpha \approx 0.34$, $\beta \approx 0.37$。
因为 $a \approx b \approx 0.5$，所以**参数量和数据量应以近似 1:1 的速度同步增加**。当计算预算 $C$ 增加时，参数量和数据量都应扩大到原来的 $\sqrt{\text{倍数}}$。

## 4. 小例子
如果计算量 $C$ 增加了 100 倍：
- 参数量 $N$ 应增加大约 $\sqrt{100} = 10$ 倍。
- 训练数据量 $D$ 也应增加大约 $10$ 倍。

## 5. PyTorch 实现要点
```python
# 扩展定律属于宏观指导定律，非具体神经网络层
# 用 Python 根据计算预算求解最优 N 和 D
def solve_chinchilla(C_flops):
    # a ~ 0.5, b ~ 0.5
    # 最优分配近似公式：
    N_opt = 0.096 * (C_flops ** 0.5)
    D_opt = 1.73 * (C_flops ** 0.5)
    return N_opt, D_opt
```

## 6. 看代码时重点关注什么
- 按照 Chinchilla 规律，对于大多数 7B 的模型，最优的训练 Token 数量在 140B 左右（1:20 关系）。
""",
    "demo_code": """# 根据 Chinchilla 扩展定律求解最优分配
# 核心常数来源于 Hoffmann 等人的论文

A = 406.4
B = 410.7
alpha = 0.34
beta = 0.37

def get_optimal_N_D(C):
    \"\"\"
    给定计算量 C (FLOPs)
    返回最优参数量 N (单位: 1) 和最优 Token 数 D (单位: 1)
    \"\"\"
    # 计算指数
    a = beta / (alpha + beta)
    b = alpha / (alpha + beta)
    
    # 比例系数求解
    coeff_N = ((beta * A) / (alpha * B)) ** (1 / (alpha + beta))
    
    N_opt = coeff_N * ((C / 6) ** a)
    D_opt = (1 / coeff_N) * ((C / 6) ** b)
    
    return N_opt, D_opt

# 测试 GPT-3 模型计算预算下，Chinchilla 指导的最佳配置
# GPT-3 175B 计算量约 3.14e23 FLOPs
C_gpt3 = 3.14e23
N_opt, D_opt = get_optimal_N_D(C_gpt3)

print(f"For Compute Budget C = {C_gpt3:.2e} FLOPs:")
print(f"  GPT-3 Actual config:  N = 175.0B,  D = 300B Tokens")
print(f"  Chinchilla Optimal:  N = {N_opt/1e9:5.1f}B,  D = {D_opt/1e9:5.1f}B Tokens")
# 可以看出 GPT-3 显著低估了所需训练的数据量，属于 "Under-trained" 模型
""",
    "playground": """
        <div class="card">
            <h3>Compute-optimal Allocator</h3>
            <p class="description">输入计算预算 FLOPs（例如 $10^{23}$），求解 Chinchilla 最优参数量 $N$ 与训练数据集大小 $D$。</p>
            
            <div class="control-group">
                <label for="cc-compute-slider">计算量预算指数 log10(FLOPs): <span id="cc-compute-val">23</span></label>
                <input type="range" id="cc-compute-slider" min="20" max="25" step="0.5" value="23">
            </div>

            <div style="display:grid; grid-template-columns: 1fr 1fr; gap:15px; margin-top:20px;">
                <div class="card math-block" style="background: rgba(0, 242, 254, 0.02); text-align:center;">
                    <h4 style="color:var(--accent);">最优参数量 N (Params)</h4>
                    <div id="cc-n-output" style="font-size:2rem; font-weight:bold; margin-top:10px;">...</div>
                </div>
                <div class="card math-block" style="background: rgba(16, 185, 129, 0.02); text-align:center;">
                    <h4 style="color:var(--success);">最优数据量 D (Tokens)</h4>
                    <div id="cc-d-output" style="font-size:2rem; font-weight:bold; margin-top:10px;">...</div>
                </div>
            </div>

            <div class="card math-block" style="background: rgba(255, 255, 255, 0.015); font-size: 0.85rem;">
                <h5>Chinchilla 定律的核心启示:</h5>
                <p>以往我们过度倾向于增大模型大小（增加 $N$），而没有喂给模型足够比例的数据（增加 $D$）。在总预算有限的情况下，增大训练 Token 数比盲目增大参数量更能提高模型性价比（Inference Efficiency）。例如，现在的 LLaMA 常常在超量的数据上训练，使得推理成本极低。</p>
            </div>
        </div>
        <script>
            function runChinchilla() {
                const logC = parseFloat(document.getElementById('cc-compute-slider').value);
                document.getElementById('cc-compute-val').textContent = logC.toFixed(1) + " (10^" + logC + " FLOPs)";
                
                const C = Math.pow(10, logC);
                
                // Formulas derived from paper constants
                const A = 406.4;
                const B = 410.7;
                const alpha = 0.34;
                const beta = 0.37;
                
                const a = beta / (alpha + beta);
                const b = alpha / (alpha + beta);
                
                const coeff_N = Math.pow((beta * A) / (alpha * B), 1 / (alpha + beta));
                
                const N = coeff_N * Math.pow(C / 6, a);
                const D = (1 / coeff_N) * Math.pow(C / 6, b);

                document.getElementById('cc-n-output').textContent = (N / 1e9).toFixed(2) + " B";
                document.getElementById('cc-d-output').textContent = (D / 1e9).toFixed(2) + " B";
            }

            document.getElementById('cc-compute-slider').addEventListener('input', runChinchilla);
            runChinchilla();
        </script>
    """
}

# 09 PaLM
ADVANCED_TOPICS["09"] = {
    "folder_name": "09_palm",
    "title": "PaLM (SwiGLU & Parallel Block)",
    "readme": r"""# 09 PaLM (SwiGLU & Parallel Transformers)

## 1. 这个模块在做什么
PaLM 是谷歌发布的 540B 大语言模型。它在 Transformer 架构上进行了两项核心改动：一是引入了 `SwiGLU` 激活函数替代了传统的 GELU；二是将 Self-Attention 层与 Feed-Forward (FFN) 层由串行改为并行化计算，以便在多 TPU 芯片之间进行分布式加速。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 门控线性单元 (GLU) | 使用一层门控向量乘积进行表征调节 |
| 矩阵并行加法 | 使得 Attention 和 FFN 的乘法可同时进行并直接相加 |

## 3. 核心公式
SwiGLU 是将 Swish 激活应用于门控线性单元（Gated Linear Unit）：
$$\text{Swish}_\beta(x) = x \cdot \sigma(\beta x)$$
$$\text{SwiGLU}(x) = \left(\text{Swish}_1(x W) \otimes x V\right) W_2$$
其中 $W, V$ 是两个独立的第一层映射矩阵。
并行 Transformer Block（Parallel Block）公式：
$$y = x + \text{Attention}(\text{LN}(x)) + \text{FFN}(\text{LN}(x))$$
与传统串行计算相比，这避免了等待 Attention 计算完再计算 FFN，从而提升了并行流水线效率。

## 4. 小例子
传统 FFN 输入通过单层变换再求激活。而 SwiGLU 中输入 $x$ 分别被投射到两个平行子空间得到 $xW$ 和 $xV$，其中一个经过激活函数形成“开关门锁”，乘回另一个向量，增强了信息的选择性通过。

## 5. PyTorch 实现要点
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w = nn.Linear(d_model, d_ff)
        self.v = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        
    def forward(self, x):
        # Swish(xW) * xV 乘积再映射
        return self.w2(F.silu(self.w(x)) * self.v(x))
```

## 6. 看代码时重点关注什么
- SwiGLU 第一层有两个投影层（$W$ 和 $V$），相比经典 FFN 增加了参数量，因此中间的维度 `d_ff` 通常会缩小为原来的 2/3。
""",
    "demo_code": """import torch
import torch.nn as nn
import torch.nn.functional as F

# SiLU 在 PyTorch 中就是 Swish (beta=1)
# SwiGLU(x) = (SiLU(xW) * xV) * W2

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        # 门控分支 W 和 投影分支 V
        self.W = nn.Linear(d_model, d_ff)
        self.V = nn.Linear(d_model, d_ff)
        self.W2 = nn.Linear(d_ff, d_model)
        
    def forward(self, x):
        gate = F.silu(self.W(x)) # Swish(xW)
        proj = self.V(x)          # xV
        return self.W2(gate * proj)

x = torch.randn(2, 3, 8) # batch=2, seq=3, d_model=8
swiglu = SwiGLU(d_model=8, d_ff=16)
out = swiglu(x)
print("Input shape:", x.shape)
print("Output shape:", out.shape)
""",
    "playground": """
        <div class="card">
            <h3>SwiGLU vs GELU Curve Plotter</h3>
            <p class="description">SwiGLU（SiLU/Swish）拥有非单调、负值处平滑溢出的数学特性。在下方移动滑块测试输入，对比它们在不同区间的激活表现。</p>

            <div class="control-group">
                <label for="sw-input">输入值 x: <span id="sw-input-val">1.0</span></label>
                <input type="range" id="sw-input" min="-3" max="3" step="0.1" value="1">
            </div>

            <div style="display:grid; grid-template-columns: 1.2fr 1fr; gap:15px; margin-top:20px;">
                <div>
                    <h5>激活函数输出曲线</h5>
                    <canvas id="sw-chart" width="400" height="220" style="background: rgba(15, 23, 42, 0.6); border-radius: 8px; border: 1px solid var(--border);"></canvas>
                </div>
                <div style="display:flex; flex-direction:column; justify-content:center;">
                    <div class="card math-block" style="background: rgba(255,255,255,0.015);">
                        <h5>当前输入下的结果:</h5>
                        <div style="font-family:monospace; font-size:0.85rem; line-height:1.8;">
                            SiLU(x): <span id="sw-val-silu" style="color:var(--accent);">0.0</span><br>
                            GELU(x): <span id="sw-val-gelu" style="color:var(--success);">0.0</span>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        <script>
            function silu(x) {
                return x / (1 + Math.exp(-x));
            }
            function gelu(x) {
                return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * Math.pow(x, 3))));
            }

            function drawSwiChart() {
                const xVal = parseFloat(document.getElementById('sw-input').value);
                document.getElementById('sw-input-val').textContent = xVal.toFixed(1);

                document.getElementById('sw-val-silu').textContent = silu(xVal).toFixed(4);
                document.getElementById('sw-val-gelu').textContent = gelu(xVal).toFixed(4);

                const canvas = document.getElementById('sw-chart');
                const ctx = canvas.getContext('2d');
                ctx.clearRect(0, 0, canvas.width, canvas.height);

                const zeroX = canvas.width / 2;
                const zeroY = canvas.height - 80;
                const scale = 40;

                // Grid
                ctx.strokeStyle = 'rgba(255,255,255,0.03)';
                for(let x=0; x<canvas.width; x+=30) {
                    ctx.beginPath(); ctx.moveTo(x,0); ctx.lineTo(x,canvas.height); ctx.stroke();
                }
                for(let y=0; y<canvas.height; y+=30) {
                    ctx.beginPath(); ctx.moveTo(0,y); ctx.lineTo(canvas.width,y); ctx.stroke();
                }

                // Axis
                ctx.strokeStyle = 'rgba(255,255,255,0.2)';
                ctx.beginPath(); ctx.moveTo(0, zeroY); ctx.lineTo(canvas.width, zeroY); ctx.stroke();
                ctx.beginPath(); ctx.moveTo(zeroX, 0); ctx.lineTo(zeroX, canvas.height); ctx.stroke();

                // SiLU (SiLU is the base activation of SwiGLU)
                ctx.strokeStyle = '#00F2FE';
                ctx.lineWidth = 2.5;
                ctx.beginPath();
                for(let px=0; px<canvas.width; px++) {
                    const x = (px - zeroX) / scale;
                    const y = silu(x);
                    const py = zeroY - y * scale;
                    if(px === 0) ctx.moveTo(px, py);
                    else ctx.lineTo(px, py);
                }
                ctx.stroke();

                // GELU
                ctx.strokeStyle = '#00FF87';
                ctx.beginPath();
                for(let px=0; px<canvas.width; px++) {
                    const x = (px - zeroX) / scale;
                    const y = gelu(x);
                    const py = zeroY - y * scale;
                    if(px === 0) ctx.moveTo(px, py);
                    else ctx.lineTo(px, py);
                }
                ctx.stroke();

                // Marker
                const mx = zeroX + xVal * scale;
                const my = zeroY - silu(xVal) * scale;
                ctx.fillStyle = '#FF5E62';
                ctx.beginPath(); ctx.arc(mx, my, 5, 0, Math.PI*2); ctx.fill();
            }

            document.getElementById('sw-input').addEventListener('input', drawSwiChart);
            drawSwiChart();
        </script>
    """
}

# 10 OPT
ADVANCED_TOPICS["10"] = {
    "folder_name": "10_opt",
    "title": "OPT (Pre-LN Training Stability)",
    "readme": r"""# 10 OPT (Training Instability at Scale)

## 1. 这个模块在做什么
OPT 是 Meta 发布的开源大型语言模型。OPT 复现了 GPT-3 级别的架构，但深入记录并克服了超大规模模型预训练过程中最棘手的“训练不稳定性”问题（Loss Spikes / 损失突变），并指出这与 Pre-LN 架构下的梯度缩放以及特定的优化器状态有关。

## 2. 所需数学知识
| 数学知识 | 用途 |
| --- | --- |
| 梯度裁剪 (Gradient Clipping) | 对范数超过阈值的梯度向量进行比例缩减，防止更新步幅过大 |
| Adam 状态跟踪 | 实时监控二阶动量以防极小分母导致更新除以零突变 |

## 3. 核心公式
梯度裁剪（Gradient Clipping by Norm）：
设 $\mathbf{g}$ 为模型所有参数的总梯度向量，阈值为 $\tau$：
$$\mathbf{g} \leftarrow \begin{cases} \mathbf{g} & \text{if } \|\mathbf{g}\| \leq \tau \\ \tau \frac{\mathbf{g}}{\|\mathbf{g}\|} & \text{if } \|\mathbf{g}\| > \tau \end{cases}$$
为了在数千亿参数规模下防范突变，OPT 在遇到 Loss 突变后通常需要重置 Adam 优化器的二阶动量状态：
$$v_t \leftarrow \text{max}(v_t, v_{t-1})$$
或者使用更低的初始学习率并调整 Warmup 步数。

## 4. 小例子
如果模型更新时的二阶动量积累很小，突然遇到一个异常数据：
- 梯度 $\|\mathbf{g}\|$ 剧烈变大。
- Adam 中除以这个极小的二阶动量分母，导致步长爆炸。
- Loss 发生刺穿性突变（Loss Spike），参数被破坏，引发崩盘。

## 5. PyTorch 实现要点
```python
import torch
import torch.nn as nn

model = nn.Linear(4, 2)
loss_fn = nn.MSELoss()
# 模拟梯度裁剪过程
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
# backward
# loss.backward()
# 执行裁剪防止崩溃：
# nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

## 6. 看代码时重点关注什么
- 大模型训练的控制核心是在 PyTorch 训练循环中注入的 `clip_grad_norm_`。
""",
    "demo_code": """import torch
import torch.nn as nn

# 创建一个简单的权重参数
w = torch.tensor([10.0], requires_grad=True)

# 模拟大 Loss 突然带来的极端梯度
grad_extreme = torch.tensor([25.0])
w.grad = grad_extreme

print("Gradient before clipping:", w.grad.item())

# 执行梯度裁剪，设定阈值 max_norm = 2.0
# 计算范数并裁剪
grad_norm = torch.norm(w.grad)
max_norm = 2.0

if grad_norm > max_norm:
    # w.grad = w.grad * (max_norm / grad_norm)
    # 这里我们直接调用 PyTorch 内部计算方式
    clip_coef = max_norm / (grad_norm + 1e-6)
    w.grad.detach().mul_(clip_coef)

print("Gradient after clipping: ", w.grad.item())
""",
    "playground": """
        <div class="card">
            <h3>Loss Spike & Gradient Clip Simulator</h3>
            <p class="description">在数百亿参数大模型训练中，常因数据异常导致梯度突变导致 Loss Spike。拖动滑块增加梯度值，测试梯度裁剪是如何保护模型参数不崩溃的。</p>

            <div class="control-grid-2">
                <div class="control-group">
                    <label for="opt-grad">产生突变梯度 (Grad Norm): <span id="opt-grad-val">3.0</span></label>
                    <input type="range" id="opt-grad" min="0.5" max="8.0" step="0.5" value="3">
                </div>
                <div class="control-group">
                    <label for="opt-clip">梯度裁剪阈值 (Max Norm): <span id="opt-clip-val">2.0</span></label>
                    <input type="range" id="opt-clip" min="0.5" max="4.0" step="0.5" value="2">
                </div>
            </div>

            <div style="display:grid; grid-template-columns: 1fr 1fr; gap:15px; margin-top:20px;">
                <div class="card math-block" style="background: rgba(255,94,98,0.02); text-align:center;">
                    <h4 style="color:var(--accent-pink);">无裁剪时的参数更新步长</h4>
                    <div id="opt-out-raw" style="font-size:2rem; font-weight:bold; margin-top:10px; color:var(--accent-pink);">...</div>
                </div>
                <div class="card math-block" style="background: rgba(16, 185, 129, 0.02); text-align:center;">
                    <h4 style="color:var(--success);">裁剪后的安全参数更新步长</h4>
                    <div id="opt-out-clipped" style="font-size:2rem; font-weight:bold; margin-top:10px; color:var(--success);">...</div>
                </div>
            </div>
        </div>
        <script>
            function runOptSim() {
                const grad = parseFloat(document.getElementById('opt-grad').value);
                const clip = parseFloat(document.getElementById('opt-clip').value);
                
                document.getElementById('opt-grad-val').textContent = grad.toFixed(1);
                document.getElementById('opt-clip-val').textContent = clip.toFixed(1);

                // Safe step comparison (assume learning rate = 0.5)
                const lr = 0.5;
                const rawStep = grad * lr;
                
                let clippedGrad = grad;
                if (grad > clip) {
                    clippedGrad = clip;
                }
                const clippedStep = clippedGrad * lr;

                document.getElementById('opt-out-raw').textContent = rawStep.toFixed(2);
                document.getElementById('opt-out-clipped').textContent = clippedStep.toFixed(2);
            }

            document.getElementById('opt-grad').addEventListener('input', runOptSim);
            document.getElementById('opt-clip').addEventListener('input', runOptSim);
            runOptSim();
        </script>
    """
}
