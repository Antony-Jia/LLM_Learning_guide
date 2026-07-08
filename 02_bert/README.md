# 02 BERT (Masked Language Model)

## 1. 这个模块在做什么

BERT（Bidirectional Encoder Representations from Transformers）是 Google 在 2018 年提出的**双向 Transformer 编码器**预训练语言模型。它的出现标志着 NLP 从"特征工程"时代彻底跨入"预训练 + 微调"范式时代，是 Transformer 发展史上一座里程碑。

### 1.1 要解决的核心问题

在 BERT 之前，语言模型主要分两派：

- **单向自回归模型**（如 GPT、ELMo 的 LSTM 版本）：只能从左到右（或从右到左）建模语言，无法同时利用左右两侧上下文。对于"我 ___ 学习深度学习"这样的填空，人类会自然地同时看左边"我"和右边"学习深度学习"来推断空格，但单向模型做不到。
- **传统词向量**（如 Word2Vec、GloVe）：每个词只有一个静态向量，无法根据上下文动态变化。"苹果"在"吃苹果"和"苹果公司"里向量完全相同。

BERT 的核心目标就是：**让模型在表示每个词时，能够同时融合左右两侧的上下文信息**，从而得到真正"上下文相关"的词向量。

### 1.2 核心思想：掩码语言模型（MLM）

BERT 借鉴了完形填空（Cloze task）的思想：随机遮盖输入中约 15% 的 token，让模型根据**未被遮盖的上下文**预测被遮盖的词。因为预测时左右上下文都可见，所以模型天然是双向的。

这与 GPT 的"从左到右预测下一个词"形成鲜明对比：

| 特性 | GPT（自回归） | BERT（掩码） |
| --- | --- | --- |
| 预测方向 | 单向（左→右） | 双向（左+右） |
| 训练目标 | 预测下一个 token | 预测被遮盖的 token |
| 注意力掩码 | 下三角因果掩码 | 无掩码（全可见） |
| 擅长任务 | 生成类任务 | 理解类任务（分类、QA） |

### 1.3 在 Transformer 发展史中的位置

- **2017**：Transformer（Vaswani et al.）提出，原始论文同时包含 Encoder 和 Decoder。
- **2018 上半年**：GPT-1 出现，只用 Decoder 做单向语言模型。
- **2018 下半年**：BERT 出现，只用 Encoder 做双向 MLM + NSP 预训练，在 11 项 NLP 基准上刷新 SOTA，引发"预训练模型"浪潮。
- **2019 之后**：RoBERTa、ALBERT、DeBERTa 等一系列改进工作出现，BERT 系列成为 NLP 理解任务的基石。

### 1.4 两个预训练任务

BERT 实际上用了**两个**预训练任务：

1. **MLM（Masked Language Model）**：随机遮盖 15% token 并预测它们，这是 BERT 的核心。
2. **NSP（Next Sentence Prediction）**：给模型两句话，判断第二句是否是第一句的下一句。这个任务用于学习句间关系，但后来的研究（RoBERTa）发现 NSP 作用有限，甚至可能有害。

## 2. 所需数学知识

| 数学知识 | 在本文中的作用 |
| --- | --- |
| 交叉熵损失（Cross-Entropy） | 衡量模型在 MASK 位置预测的概率分布与真实标签之间的差距，是 MLM 训练的优化目标 |
| Softmax 函数 | 将模型输出的 Logits 转换为合法概率分布（非负且和为 1），是交叉熵的前置步骤 |
| 双向自注意力（Bidirectional Self-Attention） | 移除因果掩码后，每个 token 可以关注序列中所有 token 的表示，是 BERT "双向"的数学本质 |
| 概率链式法则 vs 联合概率 | 理解为什么 BERT 不能用于生成：它优化的是被遮盖位置的边缘概率，而非整句的联合自回归概率 |
| 信息论：熵与困惑度 | 用于评估语言模型质量，困惑度 $PP = \exp(L)$ 直观反映模型对语言的"困惑程度" |
| 随机遮盖策略（80/10/10 规则） | BERT 的遮盖不是简单替换为 [MASK]，而是 80% [MASK]、10% 随机词、10% 不变，涉及概率分布采样 |

### 2.1 交叉熵损失的直觉

假设真实标签是"喜欢"，模型给出概率分布 $p$。交叉熵衡量 $p$ 与"真实分布"（在标签处为 1，其余为 0）的差异：

$$H(p^*, p) = -\sum_{v} p^*(v) \log p(v) = -\log p(\text{喜欢})$$

当模型给"喜欢"的概率越接近 1，损失越接近 0；概率越低，损失越大（且以对数速度增长，对错误自信的预测惩罚极重）。

### 2.2 为什么双向注意力可行

在 GPT 中，因果掩码 $M_{ij} = -\infty (i < j)$ 强制每个位置只看历史。BERT 移除这个掩码，即注意力矩阵是**全连通**的：

$$\text{Attn}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

没有 $+M$ 项。这意味着位置 $i$ 的输出表示 $h_i$ 融合了**所有**位置的信息，真正实现了"上下文相关"的词向量。

## 3. 核心公式

### 3.1 输入表示

BERT 的输入是 token embedding、position embedding 和 segment embedding 三者之和：

$$x_i = E_{\text{tok}}(w_i) + E_{\text{pos}}(i) + E_{\text{seg}}(s_i)$$

其中 $w_i$ 是第 $i$ 个 token，$s_i$ 是句子编号（0 或 1）。注意 BERT 用的是**可学习的绝对位置编码**，而非 Transformer 原论文的正弦编码。

### 3.2 双向自注意力

对于第 $l$ 层，输入 $H^{(l-1)} \in \mathbb{R}^{L \times d}$，计算多头注意力：

$$Q = H W_Q, \quad K = H W_K, \quad V = H W_V$$

$$\text{head}_j = \text{softmax}\left(\frac{Q_j K_j^T}{\sqrt{d_k}}\right) V_j$$

$$\text{MHA}(H) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W_O$$

关键区别：**没有因果掩码**。每个位置都能看到所有位置。

### 3.3 MLM 预测

在被 MASK 的位置 $i$ 处，取最后一层输出 $h_i^{(L)} \in \mathbb{R}^d$，经过一个线性层映射到词表大小 $V$：

$$z_i = h_i^{(L)} W_{\text{mlm}} + b_{\text{mlm}}, \quad z_i \in \mathbb{R}^V$$

用 Softmax 得到预测概率：

$$p_i(v) = \frac{\exp(z_{i,v})}{\sum_{v'=1}^{V} \exp(z_{i,v'})}$$

### 3.4 MLM 损失

只对被 MASK 的位置计算损失（其他位置不参与）：

$$\mathcal{L}_{\text{MLM}} = -\frac{1}{|\mathcal{M}|} \sum_{i \in \mathcal{M}} \log p_i(w_i^*)$$

其中 $\mathcal{M}$ 是被遮盖位置的集合，$w_i^*$ 是位置 $i$ 的真实 token。

**推导要点**：这是标准交叉熵在多分类上的形式。设真实分布 $p^*$ 在 $w_i^*$ 处为 1，其余为 0，则：

$$H(p^*, p_i) = -\sum_v p^*(v) \log p_i(v) = -\log p_i(w_i^*)$$

对 $|\mathcal{M}|$ 个遮盖位置取平均，即得上式。

### 3.5 NSP 损失（可选）

取 [CLS] 位置的输出 $h_{\text{CLS}}^{(L)}$，经过二分类线性层：

$$p_{\text{NSP}} = \text{sigmoid}(h_{\text{CLS}}^{(L)} W_{\text{nsp}} + b_{\text{nsp}})$$

$$\mathcal{L}_{\text{NSP}} = -[y \log p_{\text{NSP}} + (1-y) \log(1 - p_{\text{NSP}})]$$

总损失为 $\mathcal{L} = \mathcal{L}_{\text{MLM}} + \mathcal{L}_{\text{NSP}}$。

### 3.6 80/10/10 遮盖策略的数学含义

对选中的 15% token，并非全部替换为 [MASK]：

- 80% 概率替换为 [MASK]
- 10% 概率替换为词表中的随机 token
- 10% 概率保持原词不变

为什么？因为微调和推理时不会出现 [MASK] 这个特殊符号。如果训练时 100% 用 [MASK]，模型会学到"[MASK] 这个符号才需要预测"的偏置，导致预训练与下游任务分布不一致。10% 随机词迫使模型不能只依赖 [MASK] 标记，必须用上下文判断；10% 保持原词则让模型学会对"看起来正常但实际需要验证"的位置也做表示学习。

## 4. 小例子

### 4.1 手算 Softmax

输入句子：`我 [MASK] 学习 深度学习`，假设词表只有 5 个词，模型在 [MASK] 处的 Logits 为：

| 词 | Logit $z$ | $\exp(z)$ | 概率 |
| --- | --- | --- | --- |
| 喜欢 | 4.2 | 66.69 | 0.945 |
| 讨厌 | 0.8 | 2.23 | 0.032 |
| 手机 | -1.5 | 0.223 | 0.003 |
| 在 | 1.0 | 2.718 | 0.039 |
| 的 | -0.5 | 0.607 | 0.009 |

计算过程：

$$\text{分母} = 66.69 + 2.23 + 0.223 + 2.718 + 0.607 \approx 72.47$$

$$p(\text{喜欢}) = \frac{66.69}{72.47} \approx 0.920$$

（注：精确值因 $\exp$ 精度略有差异，这里展示手算思路。）

### 4.2 手算交叉熵损失

假设真实词是"喜欢"，则：

$$\mathcal{L} = -\log(0.920) \approx 0.0834$$

如果模型错误地把"喜欢"的概率压到 0.01，则：

$$\mathcal{L} = -\log(0.01) = 4.605$$

可见交叉熵对"错误且自信"的预测惩罚极大。

### 4.3 遮盖位置示例

原句：`深度学习 是 机器学习 的 一个 分支`

- 随机选 15% 位置，假设选中第 2、5 个 token（"是"、"一个"）。
- 80% 概率：`深度学习 [MASK] 机器学习 的 [MASK] 分支`
- 10% 概率（随机替换）：`深度学习 苹果 机器学习 的 [MASK] 分支`
- 10% 概率（不变）：`深度学习 是 机器学习 的 一个 分支`（但模型仍需在此位置预测"一个"）

损失只在这两个位置计算，其余位置不产生 MLM 损失。

## 5. PyTorch 实现要点

### 5.1 简化版 BERT MLM

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MiniBERTMLM(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=4, num_layers=4):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(512, d_model)  # 最大序列长度 512
        # 标准 Transformer Encoder，双向注意力（无 causal mask）
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=1024,
            batch_first=True, activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.mlm_head = nn.Linear(d_model, vocab_size)
        # MLM head 通常与 token embedding 权重共享（weight tying）
        self.mlm_head.weight = self.token_emb.weight

    def forward(self, input_ids):
        L = input_ids.size(1)
        pos = torch.arange(L, device=input_ids.device).unsqueeze(0)
        x = self.token_emb(input_ids) + self.pos_emb(pos)
        # 关键：不传 mask 参数，即双向全可见
        h = self.encoder(x)
        logits = self.mlm_head(h)  # [batch, L, vocab_size]
        return logits
```

### 5.2 遮盖策略实现

```python
def create_mlm_labels(input_ids, mask_prob=0.15, mask_token_id=103, vocab_size=30000):
    """实现 BERT 的 80/10/10 遮盖策略"""
    labels = input_ids.clone()
    # 概率掩码矩阵
    prob_matrix = torch.full(input_ids.shape, mask_prob)
    masked_indices = torch.bernoulli(prob_matrix).bool()
    labels[~masked_indices] = -100  # 非 MASK 位置不计算损失

    # 80% 替换为 [MASK]
    replace_mask = torch.bernoulli(torch.full(input_ids.shape, 0.8)).bool() & masked_indices
    input_ids[replace_mask] = mask_token_id

    # 10% 替换为随机词
    random_mask = torch.bernoulli(torch.full(input_ids.shape, 0.5)).bool() & masked_indices & ~replace_mask
    random_words = torch.randint(0, vocab_size, input_ids.shape, dtype=input_ids.dtype)
    input_ids[random_mask] = random_words[random_mask]

    # 剩余 10% 保持不变
    return input_ids, labels
```

### 5.3 损失计算

```python
def mlm_loss(logits, labels):
    # logits: [batch, L, V], labels: [batch, L]（-100 处忽略）
    loss = F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        labels.view(-1),
        ignore_index=-100  # 非 MASK 位置不参与
    )
    return loss
```

## 6. 看代码时重点关注什么

1. **没有因果掩码**：`nn.TransformerEncoder` 默认 `attn_mask=None`，这是 BERT "双向" 的本质。如果误传了 causal mask，BERT 就退化成 GPT 了。
2. **[MASK] token 的 ID**：通常是词表中的固定 ID（如 BERT 词表中为 103）。输入预处理时必须正确替换。
3. **损失只算 MASK 位置**：用 `ignore_index=-100` 让 PyTorch 自动忽略非遮盖位置，否则损失会被大量"不需要预测"的位置稀释。
4. **权重共享（Weight Tying）**：`mlm_head.weight = token_emb.weight` 是常见做法，能减少参数量并提升性能，但要注意维度匹配。
5. **Position Embedding 是可学习的**：与原始 Transformer 的正弦编码不同，BERT 用 `nn.Embedding` 学习位置编码，最大长度固定（512）。
6. **GELU 激活函数**：BERT 用 GELU 而非 ReLU，`activation='gelu'` 是关键参数。
7. **Pre-LN vs Post-LN**：原始 BERT 用 Post-LN（`LayerNorm(x + Sublayer(x))`），深层训练不如 Pre-LN 稳定，但配合 warmup 可以训练。

## 7. 论文背景与动机

- **论文**：Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", NAACL 2019（arXiv 2018.10）。
- **时代背景**：2018 年 GPT-1 已证明单向预训练有效，但单向模型无法充分利用右侧上下文。ELMo 用双向 LSTM 拼接，但 LSTM 长程能力弱且拼接而非真正融合。
- **动机**：用 Transformer Encoder 的全连接注意力实现**真正的双向**上下文融合，同时用 MLM 任务让双向预训练成为可能（单向语言模型无法做 MLM，因为 MLM 需要看右边）。
- **影响**：BERT 在 GLUE（89.3）、SQuAD（93.2 F1）、SWAG 等 11 项任务上刷新 SOTA，开启了"预训练 + 微调"范式，NLP 从此进入大模型时代。

## 8. 工程实践与调参直觉

- **学习率**：BERT-base 预训练用 $1e-4$，微调用 $2e-5 \sim 5e-5$。微调学习率过高会导致灾难性遗忘。
- **Batch Size**：BERT 预训练用大 batch（256~8192），大 batch 配合 LayerNorm 更稳定。RoBERTa 发现增大 batch 能显著提升性能。
- **遮盖比例**：15% 是经验最优。太低训练信号不足，太高上下文信息丢失过多。
- **最大序列长度**：512 是 BERT 的硬限制。处理长文档需用滑动窗口或 Longformer 等变体。
- **微调策略**：分类任务在 [CLS] 上接线性层；QA 任务取起止位置 span；序列标注每个 token 输出标签。
- **Warmup**：Post-LN 结构必须用 warmup（前 10% 步数线性增加学习率），否则早期训练不稳定。

## 9. 常见误区与陷阱

1. **"BERT 能做文本生成"**：错误。BERT 的 MLM 是填空，不是自回归。强行用 BERT 生成需要迭代式遮盖解码（如 Mask-Predict），效率低且效果差。
2. **"双向一定比单向好"**：不一定。生成任务必须单向（不能看未来），BERT 的双向优势主要体现在理解任务。
3. **"遮盖就是替换成 [MASK]"**：忽略了 80/10/10 策略，这是 BERT 论文的关键细节。
4. **"NSP 很重要"**：RoBERTa 实验证明去掉 NSP 反而更好，NSP 任务太简单（只判断句子连贯性），可能干扰 MLM 学习。
5. **"BERT 的位置编码是正弦的"**：错，BERT 用可学习位置编码，且是绝对位置。
6. **"微调时要重新初始化"**：错，微调从预训练权重开始，只新增任务相关的输出层。

## 10. 与其他方法对比

| 维度 | BERT | GPT | ELMo | Word2Vec |
| --- | --- | --- | --- | --- |
| 架构 | Transformer Encoder | Transformer Decoder | 双向 LSTM | 浅层 NN |
| 上下文 | 双向真正融合 | 单向 | 双向拼接 | 无 |
| 训练目标 | MLM + NSP | 自回归 LM | 语言模型 | CBOW/Skip-gram |
| 表示 | 动态上下文相关 | 动态上下文相关 | 动态上下文相关 | 静态 |
| 擅长 | 理解任务 | 生成任务 | 通用特征 | 词相似度 |
| 微调 | 全量微调 | 全量微调 | 特征提取 | 不微调 |

**BERT vs RoBERTa**：RoBERTa 去掉 NSP、增大 batch、增大数据、动态遮盖（每轮重新遮盖），性能显著提升，说明 BERT 原始训练策略并非最优。

**BERT vs T5**：T5 用 Encoder-Decoder 统一所有任务为 text-to-text，BERT 只用 Encoder，T5 既能理解也能生成。

## 11. 扩展阅读

- **原始论文**：Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", arXiv:1810.04805
- **RoBERTa**：Liu et al., "RoBERTa: A Robustly Optimized BERT Pretraining Approach", arXiv:1907.11692
- **ALBERT**：Lan et al., "ALBERT: A Lite BERT for Self-supervised Learning of Language Representations", arXiv:1909.11942
- **DeBERTa**：He et al., "DeBERTa: Decoding-enhanced BERT with Disentangled Attention", arXiv:2006.03654
- **可视化**：Jay Alammar, "The Illustrated BERT, ELMo, and co."，经典图解博客
- **代码**：HuggingFace `transformers` 库的 `BertModel` 实现，是阅读工业级 BERT 代码的最佳起点
