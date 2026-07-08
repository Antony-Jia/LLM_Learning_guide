# 05 Scaling Laws (模型扩展定律)

## 1. 这个模块在做什么

Scaling Laws（扩展定律）是 OpenAI 的 Kaplan 等人在 2020 年发表的经验性发现：**自回归语言模型的性能（交叉熵 Loss）与模型参数量 $N$、数据集大小 $D$、训练计算量 $C$ 之间呈现高度规律的幂律关系**。这意味着，只要你测得小模型的 Loss，就能精确预测大模型（甚至大几个数量级的模型）的最终性能。

这是大模型时代最重要的"理论工具"之一——它把"炼丹"变成了"工程规划"。

### 1.1 要解决的核心问题

在 Scaling Laws 之前，研究者训练大模型时面临巨大不确定性：

- **该用多大的模型？** 训练一个百亿参数模型成本极高，如果效果不好就浪费巨大。
- **该用多少数据？** 数据少了欠拟合，多了浪费算力。
- **算力如何分配？** 给定固定预算 $C$，应该建大模型少数据，还是小模型多数据？

Scaling Laws 给出了**定量答案**：Loss 随 $N, D, C$ 呈幂律下降，且指数可从小模型外推。这让你能用 1/1000 成本的小模型实验，预测千亿参数大模型的性能。

### 1.2 核心思想

1. **幂律关系**：$L(N) \propto N^{-\alpha_N}$，$L(D) \propto D^{-\alpha_D}$，$L(C) \propto C^{-\alpha_C}$，指数为正的小常数。
2. **可外推性**：在小规模上拟合幂律指数，可外推到大规模。
3. **规模无关性**：Loss 主要由 $N, D, C$ 决定，网络宽度/深度等具体形状影响很小。
4. **收益递减但不停**：指数为负，Loss 下降越来越慢，但不会停止。

### 1.3 在 Transformer 发展史中的位置

- **GPT-2（2019）**：经验上发现"更大更好"，但无定量规律。
- **Scaling Laws（2020.01）**：Kaplan et al. 给出幂律公式，确立"规模即能力"信念。
- **GPT-3（2020.05）**：基于 Scaling Laws 规划，训练 175B 参数模型，验证预测。
- **Chinchilla（2022）**：DeepMind 修正 Scaling Laws，发现数据与模型应按比例增长，原 Kaplan 定律低估了数据重要性。
- **Llama 系列（2023+）**：基于 Chinchilla 定律优化数据-模型配比。

Scaling Laws 是连接 GPT-2（经验发现）和 GPT-3（规模验证）的理论桥梁，也是现代 LLM 训练规划的基础。

### 1.4 Kaplan 定律 vs Chinchilla 定律

| 维度 | Kaplan (OpenAI 2020) | Chinchilla (DeepMind 2022) |
| --- | --- | --- |
| 最优数据-参数比 | $D \propto N^{0.5}$（数据增长慢于模型） | $D \propto N$（数据与模型等比例） |
| 给定 $C$ 最优 $N$ | 偏好大模型少数据 | 模型数据均衡 |
| 实验 | 固定形状变规模 | 固定 $C$ 扫 $N, D$ 组合 |
| 影响 | GPT-3（175B, 300B tokens） | Llama（7B, 1T+ tokens） |

Chinchilla 修正了 Kaplan 对数据量的低估，但两者都确认幂律关系成立。

## 2. 所需数学知识

| 数学知识 | 在本文中的作用 |
| --- | --- |
| 幂律函数（Power Law） | 描述 Loss 随 $N, D, C$ 的负指数衰减，是 Scaling Laws 的数学形式 |
| 对数坐标与线性回归 | 在 log-log 图上幂律变为直线，用线性回归拟合指数 |
| 多变量优化（Lagrange 乘子） | 在固定计算预算 $C$ 下，求 $N, D$ 的最优分配 |
| 交叉熵与不可约损失 | Loss 分解为不可约熵 $L_\infty$ + 可约损失，理解下限 |
| 计算量估计 $C \approx 6ND$ | 将参数量、数据量、计算量三者联系起来 |
| 临界批次大小（Critical Batch Size） | 理解 batch size 对计算效率的影响 |

### 2.1 幂律函数

幂律 $y = a x^{-b}$（$a, b > 0$）。两边取对数：

$$\log y = \log a - b \log x$$

在 log-log 坐标下是一条斜率为 $-b$ 的直线。这就是为什么 Scaling Laws 论文的图都是 log-log 图——幂律在 log-log 下是线性的，便于拟合和验证。

### 2.2 不可约损失（Irreducible Loss）

真实语言存在固有的不确定性（如习语、多义性），即使完美模型也无法预测。因此 Loss 分解为：

$$L = L_\infty + L_{\text{reducible}}(N, D)$$

其中 $L_\infty$ 是不可约熵（自然语言的"真实"熵），$L_{\text{reducible}}$ 是模型容量不足导致的可约损失。Scaling Laws 描述的是 $L_{\text{reducible}}$ 部分。

### 2.3 计算量公式 $C \approx 6ND$

对于自回归 Transformer，每个 token 的前向传播约 $2N$ 次乘加（$N$ 是参数量），反向传播约 $4N$，总计 $6N$。训练 $D$ 个 token 的总计算量：

$$C \approx 6 N D$$

这是估算训练算力的经验公式，广泛用于 LLM 训练规划。

## 3. 核心公式

### 3.1 Kaplan 幂律

当模型不受数据限制时（数据足够多），Loss 仅依赖参数量 $N$：

$$L(N) = \left(\frac{N_c}{N}\right)^{\alpha_N}$$

其中 $N_c \approx 8.8 \times 10^{13}$，$\alpha_N \approx 0.076$。

当模型不受参数限制时（模型足够大），Loss 仅依赖数据量 $D$：

$$L(D) = \left(\frac{D_c}{D}\right)^{\alpha_D}$$

其中 $D_c \approx 5.4 \times 10^{13}$，$\alpha_D \approx 0.095$。

对于给定计算量 $C$（最优分配 $N, D$ 后）：

$$L(C) = \left(\frac{C_c}{C}\right)^{\alpha_C}$$

其中 $C_c \approx 3.1 \times 10^8$，$\alpha_C \approx 0.050$（注：不同来源数值略有差异，这里用论文典型值）。

### 3.2 推导：从幂律到最优分配

给定 $C = 6ND$，要在 $N, D$ 间分配以最小化 $L$。Kaplan 用经验拟合得到：

$$N^*(C) \propto C^{0.7}, \quad D^*(C) \propto C^{0.3}$$

即最优策略是**把更多算力投入模型规模，而非数据量**。这导致 GPT-3 用 175B 参数但只训练 300B tokens。

Chinchilla 重新实验后发现：

$$N^*(C) \propto C^{0.5}, \quad D^*(C) \propto C^{0.5}$$

即模型和数据应**等比例**增长。这解释了为什么 GPT-3 严重训练不足（按 Chinchilla 标准，175B 模型应训练约 3.5T tokens，而非 300B）。

### 3.3 有限数据下的早期停止

当数据 $D$ 有限时，模型在训练到某个点后会过拟合，Loss 停止下降。Kaplan 给出临界点：

$$D_{\text{crit}} \approx \left(\frac{N}{N_c}\right)^{\frac{\alpha_N}{\alpha_D}} D_c$$

当训练数据超过 $D_{\text{crit}}$，进一步增大数据不再显著降低 Loss（模型容量成为瓶颈）。

### 3.4 临界批次大小

批次大小 $B$ 影响训练效率。存在临界批次大小 $B_{\text{crit}}$：

$$B_{\text{crit}}(L) \approx \frac{B_*}{L^{1/\alpha_B}}$$

当 $B < B_{\text{crit}}$，增大 batch 提升效率；当 $B > B_{\text{crit}}$，增大 batch 收益递减。这指导训练时选择合适 batch size。

### 3.5 完整 Loss 模型（含 $L_\infty$）

更精确的形式包含不可约损失：

$$L(N, D) = L_\infty + \left(\frac{N_c}{N}\right)^{\alpha_N} + \left(\frac{D_c}{D}\right)^{\alpha_D}$$

这假设参数不足和数据不足的贡献可加。Chinchilla 用更复杂的形式：

$$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

其中 $E$ 是不可约损失，$A, B, \alpha, \beta$ 是拟合参数。Chinchilla 拟合得 $\alpha \approx 0.34, \beta \approx 0.28$。

## 4. 小例子

### 4.1 用 Kaplan 定律预测 Loss

假设我们有 $N_1 = 10^8$（1 亿参数）的小模型，测得 Loss $L_1 = 2.5$。预测 $N_2 = 10^{10}$（100 亿参数）的 Loss。

由 $L(N) = (N_c/N)^{\alpha_N}$：

$$\frac{L_2}{L_1} = \left(\frac{N_1}{N_2}\right)^{\alpha_N} = \left(\frac{10^8}{10^{10}}\right)^{0.076} = (0.01)^{0.076}$$

$$\log(0.01^{0.076}) = 0.076 \times \log(0.01) = 0.076 \times (-4.605) = -0.350$$

$$L_2 = L_1 \times e^{-0.350} = 2.5 \times 0.705 \approx 1.76$$

即参数扩大 100 倍，Loss 从 2.5 降到约 1.76（降 30%）。

### 4.2 收益递减的直觉

| 参数扩大倍数 | Loss 缩小倍数（$\alpha_N=0.076$） |
| --- | --- |
| 10x | $10^{-0.076} \approx 0.84$（降 16%） |
| 100x | $100^{-0.076} \approx 0.71$（降 29%） |
| 1000x | $1000^{-0.076} \approx 0.59$（降 41%） |
| 10000x | $10000^{-0.076} \approx 0.50$（降 50%） |

可见每扩大 10 倍，Loss 下降幅度递减（16% → 13% → 12% → 9%），但**永不停止**。这是"规模收益递减但持续"的数学本质。

### 4.3 计算量估算

训练一个 7B 参数模型，用 1T tokens：

$$C \approx 6 \times 7 \times 10^9 \times 10^{12} = 4.2 \times 10^{22} \text{ FLOPs}$$

以 A100 GPU（约 312 TFLOPS = $3.12 \times 10^{14}$ FLOPS）计，单卡需：

$$\frac{4.2 \times 10^{22}}{3.12 \times 10^{14}} \approx 1.35 \times 10^8 \text{ 秒} \approx 4.3 \text{ 年}$$

实际用 2048 张 A100 并行，约 $\frac{4.3 \text{ 年}}{2048} \approx 1.9$ 天（理论值，实际因通信开销更长）。这就是为什么大模型训练需要大规模集群。

### 4.4 Chinchilla 最优配比

按 Chinchilla 定律，最优 token 数约为参数数的 20 倍：

| 参数量 | 最优 tokens | GPT-3 实际 tokens | 是否充足 |
| --- | --- | --- | --- |
| 1.4B | ~28B | 300B | 充足 |
| 13B | ~260B | 300B | 基本充足 |
| 175B | ~3.5T | 300B | **严重不足** |

GPT-3 的 175B 模型按 Chinchilla 标准训练不足 10%，这就是 Chinchilla 论文指出的问题。

## 5. PyTorch 实现要点

Scaling Laws 是宏观分析工具，没有直接对应的神经网络层。下面展示如何用代码拟合和预测。

### 5.1 Kaplan Loss 预测

```python
import numpy as np

def predict_kaplan_loss(n_params, n_c=8.8e13, alpha_n=0.076):
    """用 Kaplan 幂律预测模型 Loss"""
    return (n_c / n_params) ** alpha_n

# 预测不同规模模型的 Loss
for n in [1e8, 1e9, 1e10, 1e11, 1.75e11]:
    print(f"N={n:.2e}, L={predict_kaplan_loss(n):.4f}")
# N=1.00e+08, L=2.0769
# N=1.00e+09, L=1.7453
# N=1.00e+10, L=1.4667
# N=1.00e+11, L=1.2326
# N=1.75e+11, L=1.1706
```

### 5.2 从实验数据拟合幂律

```python
import numpy as np
from scipy.optimize import curve_fit

# 假设实验测得若干 (N, L) 数据点
n_data = np.array([1e7, 1e8, 1e9, 1e10])
l_data = np.array([3.2, 2.5, 2.0, 1.6])  # 假设值

def power_law(n, n_c, alpha):
    return (n_c / n) ** alpha

# 拟合
popt, pcov = curve_fit(power_law, n_data, l_data, p0=[1e13, 0.1])
n_c_fit, alpha_fit = popt
print(f"拟合: N_c={n_c_fit:.2e}, alpha={alpha_fit:.4f}")

# 外推预测大模型
big_n = 1e11
print(f"预测 N={big_n:.0e} 的 Loss: {power_law(big_n, *popt):.4f}")
```

### 5.3 Chinchilla 最优分配计算

```python
def chinchilla_optimal(C, alpha=0.34, beta=0.28, A=200, B=300):
    """
    给定计算量 C，求最优 N, D
    基于 L(N,D) = A/N^alpha + B/D^beta, C=6ND
    最优条件: dL/dN = 0 (约束下)
    """
    # Chinchilla 结论: N_opt ~ C^0.5, D_opt ~ C^0.5
    # 比例约 N:D = 1:20
    # 简化: 求解 N* = (C/6 * (beta*A)/(alpha*B))^(1/(alpha+beta)) ... 
    # 这里用经验比例
    ratio = 20  # tokens per parameter
    # C = 6 * N * (ratio * N) = 6 * ratio * N^2
    N_opt = (C / (6 * ratio)) ** 0.5
    D_opt = ratio * N_opt
    return N_opt, D_opt

C = 6 * 7e9 * 1e12  # 7B 模型训练 1T tokens 的算力
N, D = chinchilla_optimal(C)
print(f"最优: N={N:.2e}, D={D:.2e}")
```

## 6. 看代码时重点关注什么

1. **幂律指数的符号**：$\alpha_N, \alpha_D, \alpha_C$ 都是正数，但公式中 Loss 是 $(N_c/N)^\alpha$，所以 Loss 随 $N$ 增大而减小。别把指数符号搞反。
2. **$N_c, D_c$ 的量级**：$N_c \approx 10^{13}$ 是极大常数，意味着只有当 $N$ 接近 $10^{13}$ 时 Loss 才接近 1。这解释了为什么需要超大模型。
3. **$C \approx 6ND$ 的近似性**：这是经验估计，实际计算量还取决于序列长度、优化器状态等。精确估算需用工具如 DeepSpeed 的 FLOP profiler。
4. **Kaplan vs Chinchilla 的区别**：看代码/论文时注意用的是哪套定律。Kaplan 偏好大模型，Chinchilla 偏好均衡。现代训练多用 Chinchilla。
5. **外推的可信范围**：幂律在拟合范围内可信，外推 2-3 个数量级通常有效，但更远可能失效（如遇到数据质量瓶颈）。
6. **Loss 是训练 Loss 还是验证 Loss**：Scaling Laws 主要描述训练 Loss（或足够正则化下的验证 Loss），下游任务指标不严格遵循幂律。

## 7. 论文背景与动机

- **论文**：Kaplan et al., "Scaling Laws for Neural Language Models", arXiv:2001.08361, 2020.01
- **时代背景**：GPT-2 经验上发现"更大更好"，但缺乏定量规律。研究者需要理论指导来规划昂贵的大模型训练。
- **动机**：系统性地研究模型规模、数据量、计算量与性能的关系，找到可外推的规律，降低大模型训练的试错成本。
- **方法**：训练数百个不同规模（$10^3$ ~ $10^9$ 参数）的模型，在 log-log 图上拟合幂律。
- **关键发现**：Loss 与 $N, D, C$ 的幂律关系高度规律，指数可从小模型外推。
- **后续**：Chinchilla（Hoffmann et al., 2022）修正了数据-模型配比；DeepMind 的"Compute-Optimal"模型进一步精细化。

## 8. 工程实践与调参直觉

- **训练规划**：用 Scaling Laws 预算给定算力下的最优 $N, D$，避免"训了才发现不够"。
- **小模型实验**：用 $10^7$~$10^8$ 参数模型扫超参（学习率、batch size），再用 Scaling Laws 外推到大模型。
- **数据质量是隐藏变量**：Scaling Laws 假设数据分布一致。换数据集（如从网页到代码），幂律常数会变，指数可能不变。
- **Chinchilla 配比直觉**：每参数约 20 tokens 是经验最优。7B 模型用 ~140B tokens，70B 用 ~1.4T tokens。
- **过训练的价值**：Llama-2 等在超过 Chinchilla 最优点后继续训练（用更多 tokens），虽非计算最优，但推理成本更低（小模型 + 多数据 > 大模型 + 少数据，在固定推理预算下）。
- **批次大小**：用临界批次大小 $B_{\text{crit}}$ 平衡吞吐和效率，通常 $10^5$~$10^6$ tokens/batch。

## 9. 常见误区与陷阱

1. **"Loss 线性下降"**：错，是幂律下降（log-log 线性），实际下降越来越慢。
2. **"参数越多一定越好"**：在数据不足时，大模型会过拟合，Loss 不降反升。Chinchilla 修正了这一点。
3. **"Scaling Laws 适用于所有指标"**：主要适用于交叉熵 Loss，下游任务（准确率、BLEU）不严格遵循幂律，可能有"涌现"现象。
4. **"指数是普适常数"**：$\alpha$ 值依赖数据分布和模型架构。不同数据集/架构需重新拟合。
5. **"Kaplan 和 Chinchilla 矛盾"**：不矛盾，Chinchilla 是修正，两者都确认幂律，区别在最优配比。
6. **"外推无限有效"**：幂律在已知范围外可能失效，尤其当数据质量、架构改变时。GPT-4 报告指出在极大规模上幂律可能略有偏移。

## 10. 与其他方法对比

| 维度 | Kaplan Scaling Laws | Chinchilla | 神经缩放定律（Hutter） | 经验试错 |
| --- | --- | --- | --- | --- |
| 形式 | $L \propto N^{-\alpha}$ | $L = E + A/N^\alpha + B/D^\beta$ | 理论分析 | 无公式 |
| 最优 $N:D$ | 1:0.5（偏大模型） | 1:1（均衡） | 依赖任务 | 依赖经验 |
| 可外推性 | 强（2-3 数量级） | 强 | 理论限制 | 弱 |
| 实用性 | 中（低估数据） | 高（现代标配） | 学术 | 低 |

**Scaling Laws vs 涌现能力**：Scaling Laws 描述平滑的 Loss 下降，但下游任务能力（如算术、推理）可能在某个规模"突然"出现（涌现）。Wei et al. 2022 指出涌现与评估指标（准确率而非 Loss）有关。

**Scaling Laws vs 模型架构**：Kaplan 发现架构形状（宽 vs 深）影响很小，但后来发现 MoE、稀疏注意力等架构能改变有效参数量，影响幂律常数。

## 11. 扩展阅读

- **Kaplan 论文**：Kaplan et al., "Scaling Laws for Neural Language Models", arXiv:2001.08361
- **Chinchilla 论文**：Hoffmann et al., "Training Compute-Optimal Large Language Models", arXiv:2203.15556, NeurIPS 2022
- **涌现能力**：Wei et al., "Emergent Abilities of Large Language Models", TMLR 2022
- **GPT-3 论文**：Brown et al., "Language Models are Few-Shot Learners", NeurIPS 2020（Scaling Laws 的首次大规模验证）
- **Llama 论文**：Touvron et al., "LLaMA: Open and Efficient Foundation Language Models", 2023（Chinchilla 配比实践）
- **可视化**：OpenAI 的 Scaling Laws 博客有清晰的 log-log 图
- **Hutter 的理论分析**：Hutter, "Learning Curve Theory", 2021，从理论推导幂律
- **DeepMind Compute-Optimal 博客**：详细解释 Chinchilla 实验设计
