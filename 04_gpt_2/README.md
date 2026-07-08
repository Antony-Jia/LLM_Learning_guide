# 04 GPT-2 (Zero-shot & Scaling)

## 1. 这个模块在做什么

GPT-2 是 OpenAI 在 2019 年发布的自回归语言模型，它在 GPT-1 的基础上做了若干**架构与训练策略的关键改进**，并首次系统性地证明了：**在海量无监督文本上训练的足够大的语言模型，无需任何有监督微调，就能在多种任务上展现出"零样本"（Zero-shot）泛化能力**。这一发现是通往现代大语言模型（LLM）的关键一步。

### 1.1 要解决的核心问题

GPT-1 证明了"预训练 + 微调"有效，但仍需为每个下游任务收集标注数据并微调。OpenAI 想回答一个更激进的问题：

> **能否完全不做微调，仅靠一个通用语言模型就完成各种任务？**

GPT-2 的答案是：可以，只要模型足够大、数据足够多。模型通过**任务格式化**（把任务表示成文本续写问题）实现零样本。例如翻译任务，输入"Translate English to French: cheese"，模型续写出"fromage"即可。

### 1.2 核心思想

1. **Zero-shot 任务泛化**：不微调，通过 prompt 引导模型完成任务。模型把一切任务都当作"续写文本"。
2. **Pre-LN 架构**：将 LayerNorm 移到子层之前（`x + Sublayer(LN(x))`），提升深层网络训练稳定性。
3. **残差初始化缩放**：残差投影层权重按 $1/\sqrt{2N}$ 缩放，防止深层残差累积导致方差爆炸。
4. **更大规模**：最大版本 15 亿参数（GPT-1 是 1.17 亿），训练数据 WebText 约 40GB。

### 1.3 在 Transformer 发展史中的位置

- **GPT-1（2018）**：预训练 + 微调范式。
- **GPT-2（2019）**：零样本范式，证明规模带来新能力，"Language Models are Unsupervised Multitask Learners"。
- **GPT-3（2020）**：上下文学习（few-shot），规模进一步扩大。
- **InstructGPT/ChatGPT（2022）**：人类反馈强化学习对齐。

GPT-2 是"规模即能力"这一信念的首次实证，直接启发了 Scaling Laws 研究和 GPT-3 的诞生。

### 1.4 GPT-2 相对 GPT-1 的具体改动

| 改动 | GPT-1 | GPT-2 |
| --- | --- | --- |
| LayerNorm 位置 | Post-LN | Pre-LN |
| 残差初始化 | 标准 $\mathcal{N}(0, 0.02)$ | 残差投影层缩放 $1/\sqrt{2N}$ |
| 词表 | BPE ~40K | Byte-level BPE ~50K |
| 位置编码 | 可学习 | 可学习（沿用） |
| 最大长度 | 512 | 1024 |
| 参数量 | 117M | 117M / 345M / 762M / 1542M |
| 训练数据 | BookCorpus (~5GB) | WebText (~40GB) |
| 微调 | 需要 | 零样本，不微调 |

## 2. 所需数学知识

| 数学知识 | 在本文中的作用 |
| --- | --- |
| 初始化方差分析 | 理解为什么深层残差网络需要缩放初始化，防止方差爆炸或消失 |
| 残差连接的方差累积 | 分析 $N$ 层残差叠加后输出方差的演化规律 |
| Pre-LN vs Post-LN | 理解 LayerNorm 位置对梯度流和训练稳定性的影响 |
| 零样本条件概率 | 理解 GPT-2 如何用自回归模型直接做下游任务 |
| Byte-level BPE | 理解 GPT-2 的分词策略，避免 OOV 问题 |
| 幂律直觉（规模效应） | GPT-2 是"规模带来能力"的早期证据，为 Scaling Laws 铺路 |

### 2.1 残差连接的方差累积

考虑 $N$ 层残差网络，每层输出 $x^{(l+1)} = x^{(l)} + f^{(l)}(x^{(l)})$。假设每层 $f^{(l)}$ 的输出方差为 $\sigma_f^2$，且各层独立，则：

$$\text{Var}(x^{(N)}) \approx \text{Var}(x^{(0)}) + N \cdot \sigma_f^2$$

如果不控制 $\sigma_f$，深层网络（$N$ 大）的输出方差会线性增长，导致前向传播数值不稳定。GPT-2 通过将残差投影层权重缩放 $1/\sqrt{2N}$，使每层贡献的方差 $\sigma_f^2 \propto 1/N$，从而总方差保持 $O(1)$。

### 2.2 Pre-LN 的梯度流

Post-LN：$x' = \text{LN}(x + \text{Sublayer}(x))$。残差路径经过 LN，深层梯度可能消失。

Pre-LN：$x' = x + \text{Sublayer}(\text{LN}(x))$。残差路径是**直通**的（identity），梯度可以无损回传到最底层。这是深层 Transformer 训练稳定的关键。

数学上，Pre-LN 的残差路径梯度为 $\frac{\partial x'}{\partial x} = I + \frac{\partial \text{Sublayer}}{\partial x}$，其中 $I$ 保证梯度直通；而 Post-LN 的 $\frac{\partial x'}{\partial x} = \frac{\partial \text{LN}}{\partial x}(I + \frac{\partial \text{Sublayer}}{\partial x})$，$\frac{\partial \text{LN}}{\partial x}$ 可能小于 1，导致梯度衰减。

## 3. 核心公式

### 3.1 残差初始化缩放

GPT-2 对残差路径上的投影层（即注意力输出投影 $W_O$ 和 FFN 第二层 $W_2$）的初始化做特殊处理。标准初始化为 $\mathcal{N}(0, \sigma^2)$，GPT-2 将其缩放：

$$W \sim \mathcal{N}\left(0, \frac{\sigma^2}{2N}\right)$$

其中 $N$ 是 Transformer Block 数（残差层数），因子 2 是因为每个 Block 有两个残差子层（注意力 + FFN）。

**推导**：设标准初始化下，每个残差子层输出方差为 $\sigma^2$。缩放后变为 $\sigma^2 / (2N)$。$N$ 层共有 $2N$ 个子层，总方差贡献：

$$\sum_{l=1}^{2N} \frac{\sigma^2}{2N} = \sigma^2$$

即总方差贡献为常数 $\sigma^2$，与层数 $N$ 无关，实现了**深度无关的方差稳定性**。

### 3.2 Pre-LN Transformer Block

GPT-2 的每个 Block：

$$h = x + \text{Attn}(\text{LN}_1(x))$$
$$x' = h + \text{FFN}(\text{LN}_2(h))$$

其中 $\text{LN}$ 是 LayerNorm，$\text{Attn}$ 是带因果掩码的多头注意力，$\text{FFN}(x) = W_2 \cdot \text{GELU}(W_1 x + b_1) + b_2$。

对比 Post-LN（GPT-1）：

$$h = \text{LN}_1(x + \text{Attn}(x))$$
$$x' = \text{LN}_2(h + \text{FFN}(h))$$

### 3.3 零样本任务的条件概率

对于任务 $T$（如翻译），GPT-2 将其表示为文本前缀 $p_T$（如"Translate English to French: cheese =>"），然后生成：

$$y^* = \arg\max_{y} P(y \mid p_T) = \arg\max_{y} \prod_{t=1}^{|y|} P(y_t \mid p_T, y_{<t})$$

模型完全冻结，不更新参数，仅靠 prompt 引导。这是"任务即续写"的核心思想。

### 3.4 Byte-level BPE

GPT-2 用字节级 BPE 分词，词表大小 50257。所有文本先编码为 UTF-8 字节，再在字节序列上做 BPE 合并。好处：

- **无 OOV**：任何字符串都能表示为字节序列。
- **词表可控**：BPE 合并产生子词，平衡词表大小和序列长度。

## 4. 小例子

### 4.1 残差初始化缩放手算

假设标准初始化 $\sigma = 0.02$，$N = 24$（GPT-2 Medium 有 24 层）：

$$\sigma_{\text{scaled}} = \frac{0.02}{\sqrt{2 \times 24}} = \frac{0.02}{\sqrt{48}} \approx \frac{0.02}{6.928} \approx 0.00289$$

即残差投影权重的标准差从 0.02 缩小到约 0.00289，缩小约 6.9 倍。

**方差对比**：

- 不缩放：每子层输出方差 $\approx 0.02^2 = 4 \times 10^{-4}$，48 个子层总方差 $\approx 48 \times 4 \times 10^{-4} = 0.0192$。
- 缩放后：每子层方差 $\approx 0.00289^2 \approx 8.35 \times 10^{-6}$，48 个子层总方差 $\approx 48 \times 8.35 \times 10^{-6} \approx 4 \times 10^{-4}$。

缩放后总方差与单层标准初始化相当，数值稳定。

### 4.2 零样本翻译示例

Prompt：`Translate English to French: cheese =>`

模型逐 token 生成：

1. 输入上述 prompt，预测下一个 token。
2. 假设词表中"from"、"age"、"是"的 logit 分别为 8.2、6.1、2.0。
3. Softmax 后"from"概率最高，生成"from"。
4. 继续生成"age"，组合为"fromage"（法语"奶酪"）。

整个过程不更新任何参数，纯靠预训练学到的"翻译"模式。

### 4.3 Pre-LN vs Post-LN 数值对比

假设 4 层网络，输入 $x^{(0)}$ 方差为 1.0，每子层输出方差 0.5：

- **Post-LN**：每层 LN 会重整方差为 1.0，但残差贡献被 LN 压缩，深层信号可能弱。
- **Pre-LN**：残差直通，$x^{(4)} = x^{(0)} + f_1 + f_2 + f_3 + f_4$，方差 $= 1 + 4 \times 0.5 = 3.0$，梯度也能直通。

Pre-LN 的方差虽增长，但配合初始化缩放可控制；而梯度直通是 Post-LN 做不到的。

## 5. PyTorch 实现要点

### 5.1 Pre-LN Block 实现

```python
import torch
import torch.nn as nn

class GPT2Block(nn.Module):
    def __init__(self, d_model, nhead, dim_ff):
        super().__init__()
        # Pre-LN: LN 在子层之前
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.ln_2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Linear(dim_ff, d_model)
        )

    def forward(self, x, causal_mask):
        # Pre-LN: x + Sublayer(LN(x))
        h = self.ln_1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask)
        x = x + attn_out
        h = self.ln_2(x)
        x = x + self.ffn(h)
        return x
```

### 5.2 残差初始化缩放

```python
class GPT2BlockInit(nn.Module):
    def __init__(self, d_model, nhead, dim_ff, n_layers):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.ln_2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Linear(dim_ff, d_model)
        )
        # 关键：残差投影层缩放初始化
        self._init_residual_scaling(n_layers)

    def _init_residual_scaling(self, n_layers):
        scale = 1.0 / (2 * n_layers) ** 0.5
        # 注意力输出投影 W_O
        nn.init.normal_(self.attn.out_proj.weight, mean=0.0, std=0.02 * scale)
        # FFN 第二层 W_2
        nn.init.normal_(self.ffn[2].weight, mean=0.0, std=0.02 * scale)
```

### 5.3 完整 GPT-2 模型

```python
class MiniGPT2(nn.Module):
    def __init__(self, vocab_size=50257, d_model=768, nhead=12,
                 num_layers=12, dim_ff=3072, max_len=1024):
        super().__init__()
        self.wte = nn.Embedding(vocab_size, d_model)  # token embedding
        self.wpe = nn.Embedding(max_len, d_model)     # position embedding
        self.blocks = nn.ModuleList([
            GPT2BlockInit(d_model, nhead, dim_ff, num_layers)
            for _ in range(num_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)  # 最终 LN
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # weight tying

    def forward(self, input_ids):
        L = input_ids.size(1)
        pos = torch.arange(L, device=input_ids.device).unsqueeze(0)
        x = self.wte(input_ids) + self.wpe(pos)
        mask = torch.triu(torch.full((L, L), float('-inf'), device=x.device), diagonal=1)
        for block in self.blocks:
            x = block(x, mask)
        x = self.ln_f(x)
        return self.lm_head(x)
```

## 6. 看代码时重点关注什么

1. **Pre-LN 的 LayerNorm 位置**：`ln_1` 在 `attn` 之前，`ln_2` 在 `ffn` 之前。残差路径上没有 LN，这是 Pre-LN 的核心。
2. **残差缩放只作用于投影层**：只有 $W_O$（注意力输出）和 $W_2$（FFN 第二层）缩放，因为它们直接加到残差流上。$W_Q, W_K, W_V, W_1$ 不缩放。
3. **最终 LayerNorm `ln_f`**：Pre-LN 架构在最后一层后必须加一个 LN，因为最后一层的输出未经归一化。
4. **Weight Tying**：`lm_head.weight = wte.weight`，输入输出 embedding 共享。
5. **Byte-level BPE 分词器**：GPT-2 的 tokenizer 与 GPT-1 不同，处理任意字节序列，无 UNK token。
6. **因果掩码**：与 GPT 相同，下三角 $-\infty$ 掩码。
7. **GELU 激活**：FFN 用 GELU 而非 ReLU，`nn.GELU()`。
8. **初始化顺序**：先标准初始化所有层，再对残差投影层额外缩放。注意不要缩放非残差层。

## 7. 论文背景与动机

- **论文**：Radford et al., "Language Models are Unsupervised Multitask Learners", OpenAI 2019（技术报告，未正式发表）。
- **时代背景**：GPT-1 的"预训练+微调"虽好，但每个任务仍需标注数据。OpenAI 追求更通用的模型，目标是"一个模型做所有任务"。
- **动机**：验证假设——语言建模本质上是在学习执行各种任务，只要模型和数据足够大，零样本就能工作。
- **数据**：WebText，从 Reddit 上 karma ≥ 3 的外链抓取约 40GB 文本，质量高于 Common Crawl。
- **争议**：GPT-2 因生成能力过强，OpenAI 一度以"可能被滥用"为由分阶段发布（先发小模型，后发完整模型），引发"AI 安全"讨论。
- **影响**：确立了"规模 + 零样本"路线，直接催生 GPT-3 和 Scaling Laws 研究。

## 8. 工程实践与调参直觉

- **Pre-LN 是深层标配**：超过 12 层的 Transformer 几乎都用 Pre-LN，否则训练不稳定。GPT-2 的 48 层（1542M 版本）靠 Pre-LN + 残差缩放才训得动。
- **残差缩放系数**：$1/\sqrt{2N}$ 是经验值，部分实现用 $1/\sqrt{N}$（只缩放一个子层）。看代码时确认具体因子。
- **零样本 prompt 设计**：GPT-2 对 prompt 格式敏感，"Translate English to French:"比"翻译："效果好，因为训练数据中前者格式更多。
- **学习率**：GPT-2 用 $2e-4$ ~ $6e-4$，配合 warmup 和 cosine decay。
- **数据质量 > 数据量**：WebText 经 Reddit karma 过滤，质量高于原始爬虫。这一直觉后来被 Chinchilla、Llama 系列验证。
- **生成长度控制**：零样本生成时用 top-p=0.9、temperature=0.7，避免重复和退化。

## 9. 常见误区与陷阱

1. **"GPT-2 的主要创新是更大"**：不完全。Pre-LN 和残差缩放是让深层可训练的关键架构创新，没有它们 48 层根本训不动。
2. **"零样本 = 零 prompt 工程"**：错。零样本指不微调参数，但 prompt 格式仍需设计，且对效果影响很大。
3. **"残差缩放缩放所有权重"**：错，只缩放直接加到残差流的投影层（$W_O$, $W_2$），不缩放 $W_Q, W_K, W_V, W_1$。
4. **"Pre-LN 一定比 Post-LN 好"**：Pre-LN 训练更稳定但最终性能可能略低（有研究指出 Pre-LN 的"表示能力"略弱）。浅层模型 Post-LN 仍可用。
5. **"GPT-2 能做所有任务"**：零样本效果在许多任务上远低于微调模型，GPT-2 的零样本翻译/摘要质量有限，真正实用化要等到 GPT-3。
6. **"Byte-level BPE = 字符级"**：不是。它是字节级 BPE 子词，介于字符和词之间，词表 50K。

## 10. 与其他方法对比

| 维度 | GPT-1 | GPT-2 | BERT | T5 |
| --- | --- | --- | --- | --- |
| 架构 | Decoder, Post-LN | Decoder, Pre-LN | Encoder, Post-LN | Enc-Dec |
| 任务适应 | 微调 | 零样本 | 微调 | 微调 |
| 分词 | BPE | Byte-BPE | WordPiece | SentencePiece |
| 最大参数 | 117M | 1542M | 340M | 11B |
| 残差缩放 | 无 | 有 | 无 | 无 |
| 生成能力 | 中 | 强 | 弱 | 强 |

**GPT-2 vs BERT 的深层差异**：BERT 优化理解（双向），GPT-2 优化生成（单向 + 零样本）。GPT-2 的 Pre-LN + 残差缩放后来被几乎所有 LLM 采用，BERT 系列则因 Post-LN 难以做深，规模扩展受限。

**GPT-2 vs T5**：T5 用 Encoder-Decoder + text-to-text 统一范式，需微调；GPT-2 用纯 Decoder + 零样本。T5 在微调设定下更强，GPT-2 在零样本设定下更灵活。

## 11. 扩展阅读

- **原始论文**：Radford et al., "Language Models are Unsupervised Multitask Learners", OpenAI 2019
- **GPT-2 官方代码**：OpenAI 的 TensorFlow 实现（github.com/openai/gpt-2）
- **minGPT / nanoGPT**：Karpathy 的 PyTPT 实现，复现 GPT-2 训练
- **HuggingFace transformers**：`GPT2LMHeadModel`，工业级实现参考
- **Pre-LN 分析**：Xiong et al., "On Layer Normalization in the Transformer Architecture", ICML 2020，理论分析 Pre-LN 为何更稳定
- **可视化**：Jay Alammar, "The Illustrated GPT-2"
- **GPT-2 解码策略**：Holtzman et al., "The Curious Case of Neural Text Degeneration", ICLR 2020（top-p sampling）
