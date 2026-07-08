# 08 Chinchilla (计算最优扩展定律)

## 1. 这个模块在做什么

Chinchilla 是 DeepMind 的 Hoffmann 等人于 2022 年发表的工作，它**重新评估了大语言模型的扩展定律（Scaling Laws）**，提出了"计算最优（Compute-Optimal）"的概念，并给出一个改变行业实践的核心结论：

> **在给定计算预算 $C$（以 FLOPs 计）下，模型参数量 $N$ 与训练 token 数 $D$ 应该近似按 1:1 的比例同步增长**，而不是像 GPT-3 那样把绝大部分预算花在增大参数量上、却只用相对很少的数据训练。

具体而言，Chinchilla 论文通过 **400+ 次不同规模（从 7000 万到 160 亿参数）的模型训练实验**，拟合出一条新的损失-规模关系，并在约束 $C\approx 6ND$ 下求解最优分配。结论是：最优分配下 $N_{\text{opt}}\propto C^{0.5}$，$D_{\text{opt}}\propto C^{0.5}$，即**计算预算每增加 100 倍，参数量和数据量各应增加约 10 倍**。

这个结论直接推翻了此前 Kaplan 等人（2020）提出的"第一代"扩展定律——后者认为参数量应比数据量增长更快（$N\propto C^{0.73}$，$D\propto C^{0.27}$），导致 GPT-3（175B 参数）只用约 300B tokens 训练，被 Chinchilla 判定为**严重训练不足（undertrained）**。

Chinchilla 模型本身：在**与 GPT-3 相同的计算预算**下，用 70B 参数 + **1.4T tokens** 训练，性能却**超过** 175B 的 GPT-3。这用事实证明了"计算最优"分配的威力。

在 Transformer 发展史中的位置：
- 它是**扩展定律的第二代里程碑**，把"如何花钱（算力）"从经验主义提升为有理论指导的工程准则。
- 它直接影响了此后几乎所有大模型的训练配比：LLaMA（7B 用 1T tokens、65B 用 1.4T tokens）、Falcon、Mistral 等都遵循"数据远多于参数"的 Chinchilla 式配比。
- 它把"数据"推到了与"参数"同等重要的位置，与 The Pile 的"数据质量"主张形成互补：**既要够多（Chinchilla），又要够好（The Pile）**。

核心思想一句话：**把训练大模型看作一个带约束的优化问题——在固定算力 $C=6ND$ 下，寻找 $(N,D)$ 使损失最小；解出来发现 $N$ 与 $D$ 应等比例增长。**

## 2. 所需数学知识

| 数学概念 | 在本文中的作用 |
| --- | --- |
| 幂律关系（Power Law） | 损失随 $N$、$D$ 呈幂律衰减，是拟合扩展定律的函数形式 |
| 拉格朗日乘子法 | 在等式约束 $C=6ND$ 下求 $L(N,D)$ 的极小值，推导最优分配 |
| 对数-线性回归 | 在 log-log 空间对实验数据做线性回归，拟合幂律指数 $\alpha,\beta$ |
| 偏导数与极值条件 | 对拉格朗日函数求偏导并令其为零，解出 $N_{\text{opt}},D_{\text{opt}}$ |
| FLOPs 估计 | 用 $C\approx 6ND$ 近似前向+反向的总计算量，是约束式的来源 |
| 指数与对数运算 | 处理幂律形式的代数化简与求解 |

**逐一解释**：

- **幂律关系**：经验上，损失 $L$ 随参数量 $N$ 和数据量 $D$ 各自呈幂律下降：$L\approx E+A/N^\alpha+B/D^\beta$。幂律是自然界与深度学习中常见的标度现象，理解它才能理解"为什么指数 $\alpha,\beta$ 决定了最优配比"。
- **拉格朗日乘子法**：我们要最小化 $L(N,D)$，但 $N$ 和 $D$ 不是自由的——它们受算力约束 $C=6ND$ 联系在一起。拉格朗日乘子法把约束优化转化为无约束优化：构造 $\mathcal{J}=L(N,D)+\lambda(6ND-C)$，对 $N,D,\lambda$ 求偏导令为零即可解出最优解。这是推导 Chinchilla 最优分配的核心工具。
- **对数-线性回归**：对 $L=E+A/N^\alpha$ 取对数后关于 $\log N$ 近似线性，可用最小二乘拟合 $\alpha$。论文用大量实验点拟合 $\alpha,\beta,A,B,E$。
- **偏导数与极值条件**：$\partial\mathcal{J}/\partial N=0$、$\partial\mathcal{J}/\partial D=0$、$\partial\mathcal{J}/\partial\lambda=0$ 三个方程解三个未知数 $N,D,\lambda$。
- **FLOPs 估计**：对 Transformer，每个 token 的前向约 $2N$ FLOPs，前向+反向约 $6N$ FLOPs，训练 $D$ 个 token 总计 $C\approx 6ND$。这是约束式的物理依据。

## 3. 核心公式

### 3.1 损失的幂律拟合形式

Chinchilla 将最终损失拟合为关于参数量 $N$ 与数据量 $D$ 的**可分离幂律**：

$$
L(N,D)=E+\frac{A}{N^{\alpha}}+\frac{B}{D^{\beta}}
$$

**符号含义**：
- $L$：在下游/验证集上的交叉熵损失（nat/token）。
- $N$：模型参数量（不含 embedding 也可，论文中主要指非嵌入参数）。
- $D$：训练 token 数。
- $E$：不可约损失（irreducible loss），即即使无限参数与无限数据，信息论上也无法消除的部分（来自数据的内在熵）。
- $A,N^{-\alpha}$：参数不足导致的损失衰减项，$\alpha$ 刻画"增参数的边际收益递减速度"。
- $B,D^{-\beta}$：数据不足导致的损失衰减项，$\beta$ 刻画"增数据的边际收益递减速度"。
- $A,B$：正常数，由拟合得到。

**拟合值（论文）**：$\alpha\approx 0.34$，$\beta\approx 0.37$，$A\approx 406.4$，$B\approx 410.7$，$E\approx 1.69$（具体随实验设置略有差异）。

**直觉**：$\alpha\approx\beta$ 意味着"加参数"和"加数据"的边际收益衰减速度几乎一样——这正是后面推出 1:1 配比的根源。

### 3.2 算力约束

训练一个参数量为 $N$ 的 Transformer，前向+反向在 $D$ 个 token 上的总 FLOPs：

$$
C \approx 6\,N\,D
$$

**推导**：前向每个 token 约 $2N$ 次乘加（权重 $\times$ 激活），反向梯度计算约 $4N$（对权重和对输入各一遍），合计约 $6N$ FLOPs/token。乘以 $D$ 个 token 得 $C\approx 6ND$。这是工程上广泛使用的近似。

### 3.3 用拉格朗日乘子法求最优分配

要在 $C=6ND$ 约束下最小化 $L(N,D)$。构造拉格朗日函数：

$$
\mathcal{J}(N,D,\lambda)=E+\frac{A}{N^{\alpha}}+\frac{B}{D^{\beta}}+\lambda(6ND-C)
$$

对 $N$ 求偏导并令为零：

$$
\frac{\partial\mathcal{J}}{\partial N}=-\frac{\alpha A}{N^{\alpha+1}}+6\lambda D=0
\quad\Rightarrow\quad
6\lambda D=\frac{\alpha A}{N^{\alpha+1}}
\tag{1}
$$

对 $D$ 求偏导并令为零：

$$
\frac{\partial\mathcal{J}}{\partial D}=-\frac{\beta B}{D^{\beta+1}}+6\lambda N=0
\quad\Rightarrow\quad
6\lambda N=\frac{\beta B}{D^{\beta+1}}
\tag{2}
$$

(1) 除以 (2) 消去 $\lambda$：

$$
\frac{D}{N}=\frac{\alpha A\,D^{\beta+1}}{\beta B\,N^{\alpha+1}}
\;\Rightarrow\;
\frac{\beta B}{\alpha A}=\frac{D^{\beta}}{N^{\alpha}}
\;\Rightarrow\;
\frac{N^{\alpha}}{D^{\beta}}=\frac{\alpha B}{\beta A}
\tag{3}
$$

（注意：此处 $\alpha B/(\beta A)$，注意 $A$ 与 $B$ 的位置，下面代入约束求解。）

结合约束 $D=C/(6N)$，代入 (3)：

$$
N^{\alpha}\left(\frac{6N}{C}\right)^{\beta}=\frac{\alpha B}{\beta A}
\;\Rightarrow\;
N^{\alpha+\beta}=\frac{\alpha B}{\beta A}\left(\frac{C}{6}\right)^{\beta}
$$

解得：

$$
\boxed{\,N_{\text{opt}}=\left(\frac{\alpha B}{\beta A}\right)^{\frac{1}{\alpha+\beta}}\left(\frac{C}{6}\right)^{\frac{\beta}{\alpha+\beta}}\,}
$$

同理：

$$
\boxed{\,D_{\text{opt}}=\left(\frac{\beta A}{\alpha B}\right)^{\frac{1}{\alpha+\beta}}\left(\frac{C}{6}\right)^{\frac{\alpha}{\alpha+\beta}}\,}
$$

**定义指数**：

$$
a=\frac{\beta}{\alpha+\beta},\qquad b=\frac{\alpha}{\alpha+\beta}
$$

代入拟合值 $\alpha\approx0.34,\beta\approx0.37$：

$$
a=\frac{0.37}{0.34+0.37}\approx 0.52,\qquad b=\frac{0.34}{0.71}\approx 0.48
$$

即 $a\approx b\approx 0.5$。这就是**"参数量和数据量应以近似 1:1 速度同步增长"**的数学来源：$N_{\text{opt}}\propto C^{0.5}$，$D_{\text{opt}}\propto C^{0.5}$。

### 3.4 近似工程公式

论文给出便于工程使用的近似（基于其拟合常数）：

$$
N_{\text{opt}}\approx 0.096\,C^{0.5},\qquad D_{\text{opt}}\approx 1.73\,C^{0.5}
$$

两者比值：

$$
\frac{D_{\text{opt}}}{N_{\text{opt}}}\approx \frac{1.73}{0.096}\approx 18\approx 20
$$

即**最优训练 token 数约为参数量的 20 倍**。这就是常被引用的"Chinchilla 1:20 法则"。

### 3.5 与 Kaplan 扩展定律的对比

Kaplan et al. (2020) 给出 $N_{\text{opt}}\propto C^{0.73}$，$D_{\text{opt}}\propto C^{0.27}$，即参数应比数据增长快得多。Chinchilla 指出 Kaplan 的实验存在两个问题：
1. Kaplan 用了**未收敛的小模型**外推到大模型，导致对 $\alpha$ 估计偏高。
2. Kaplan 的学习率调度未针对每个 $(N,D)$ 单独调优，使大模型显得"更划算"。

Chinchilla 通过让每个模型都训练到收敛、并使用独立的 cosine衰减学习率，得到更可靠的 $\alpha,\beta$，从而修正了配比结论。

## 4. 小例子

**例 1：计算预算增加 100 倍**

设当前最优配比为 $(N_0,D_0)$，对应算力 $C_0=6N_0D_0$。若算力增加到 $C_1=100C_0$：

$$
N_1=N_0\left(\frac{C_1}{C_0}\right)^{0.5}=N_0\sqrt{100}=10N_0
$$
$$
D_1=D_0\left(\frac{C_1}{C_0}\right)^{0.5}=D_0\sqrt{100}=10D_0
$$

即参数量和数据量**各增加 10 倍**。若按 Kaplan 定律，则 $N$ 增加 $100^{0.73}\approx28$ 倍，$D$ 仅增加 $100^{0.27}\approx3.7$ 倍——这正是 GPT-3 式的"大模型小数据"误区。

**例 2：手算一个 7B 模型的最优 token 数**

参数量 $N=7\times10^9$。按 1:20 法则：

$$
D_{\text{opt}}\approx 20N=20\times7\times10^9=1.4\times10^{11}=140\text{B tokens}
$$

对应算力：

$$
C=6ND=6\times7\times10^9\times1.4\times10^{11}=5.88\times10^{21}\text{ FLOPs}
$$

这与论文中 Chinchilla（70B, 1.4T tokens）的配比一致：$D/N=1.4\times10^{12}/(7\times10^{10})=20$。

**例 3：判断 GPT-3 是否训练不足**

GPT-3: $N=175\times10^9$，$D\approx300\times10^9$ tokens。比值 $D/N\approx1.7$，远小于 20。按 Chinchilla，175B 模型最优应训练约 $20\times175\text{B}=3.5\text{T tokens}$，而 GPT-3 只用了不到 1/10。故 GPT-3 严重训练不足——这正是 Chinchilla（70B）能用相同算力超过它的原因。

**例 4：代入完整公式手算**

取 $\alpha=0.34,\beta=0.37,A=406.4,B=410.7$，$C=5.88\times10^{21}$（7B 模型最优算力）。

$$
\frac{\alpha B}{\beta A}=\frac{0.34\times410.7}{0.37\times406.4}=\frac{139.6}{150.4}\approx0.928
$$

$$
\frac{1}{\alpha+\beta}=\frac{1}{0.71}\approx1.408,\qquad (0.928)^{1.408}\approx0.902
$$

$$
\frac{C}{6}=\frac{5.88\times10^{21}}{6}=9.8\times10^{20},\qquad (9.8\times10^{20})^{0.52}\approx?
$$

$\log_{10}(9.8\times10^{20})=20.99$，乘以 0.52 得 10.91，$10^{10.91}\approx8.13\times10^{10}$。于是：

$$
N_{\text{opt}}\approx0.902\times8.13\times10^{10}\approx7.3\times10^9
$$

与 7B 吻合，验证了公式自洽。

## 5. PyTorch 实现要点

扩展定律是宏观指导定律，不是某个神经网络层。下面给出**根据算力求解最优 $N,D$** 的可运行代码，以及一个**监控训练是否偏离最优**的辅助函数。

```python
import numpy as np

# 1) Chinchilla 拟合常数（论文中的代表性取值）
ALPHA = 0.34   # 参数幂律指数
BETA  = 0.37   # 数据幂律指数
A     = 406.4
B     = 410.7
E     = 1.69

def solve_chinchilla(C_flops):
    """
    给定计算预算 C（FLOPs），返回计算最优的 (N_opt, D_opt)。
    使用完整公式而非近似 0.5 次幂。
    """
    a = BETA / (ALPHA + BETA)   # N 的指数
    b = ALPHA / (ALPHA + BETA)  # D 的指数
    N_opt = (ALPHA * B / (BETA * A)) ** (1 / (ALPHA + BETA)) * (C_flops / 6) ** a
    D_opt = (BETA  * A / (ALPHA * B)) ** (1 / (ALPHA + BETA)) * (C_flops / 6) ** b
    return N_opt, D_opt

def chinchilla_loss(N, D):
    """根据拟合公式估计损失。"""
    return E + A / N**ALPHA + B / D**BETA

# 2) 近似工程公式（1:20 法则）
def solve_chinchilla_approx(C_flops):
    N_opt = 0.096 * C_flops**0.5
    D_opt = 1.73 * C_flops**0.5
    return N_opt, D_opt

# 3) 示例：给定 7B 模型，求最优 token 数与算力
N_target = 7e9
# 反推算力：C = 6 * N * D，且 D ≈ 20 N
D_opt_for_7B = 20 * N_target
C_for_7B = 6 * N_target * D_opt_for_7B
print(f"7B 模型最优 token 数: {D_opt_for_7B:.2e}")
print(f"所需算力: {C_for_7B:.2e} FLOPs")

# 4) 用完整公式验证
N_opt, D_opt = solve_chinchilla(C_for_7B)
print(f"完整公式求得 N_opt={N_opt:.2e}, D_opt={D_opt:.2e}")
print(f"D/N 比值: {D_opt/N_opt:.2f}")

# 5) 判断某模型是否训练不足
def is_undertrained(N, D):
    ratio = D / N
    status = "训练不足" if ratio < 15 else ("接近最优" if ratio < 25 else "数据充足/多轮")
    return ratio, status

print(is_undertrained(N=175e9, D=300e9))  # GPT-3
print(is_undertrained(N=7e9,   D=1e12))   # LLaMA-7B
```

**逐行解释要点**：
- `solve_chinchilla` 用完整公式，适合精确分析；`solve_chinchilla_approx` 用 0.5 次幂近似，适合快速估算。
- `chinchilla_loss` 可用于在规划阶段预估不同 $(N,D)$ 的损失，辅助决策。
- `is_undertrained` 用 $D/N$ 比值快速判断：低于 15 通常训练不足，20 左右最优，远高于 20 说明可能多轮训练或数据受限下的小模型策略（如 LLaMA 故意用更多数据训练小模型以提升推理效率）。

**注意**：实际训练中不会直接用这些公式"决定"架构，而是用它们做**预算规划**——给定 GPU 数量与训练时间，估算应训多大模型、用多少数据。

## 6. 看代码时重点关注什么

1. **FLOPs 估计的口径**：$C=6ND$ 是近似，不同实现可能用 $2N$（仅前向）或 $6N$（前向+反向）。比较算力时务必统一口径。
2. **参数量 $N$ 是否含 embedding**：embedding 参数在训练中复用次数远低于注意力/FFN 参数，Chinchilla 论文主要用非嵌入参数。看代码时注意 `model.num_parameters()` 是否排除了 embedding。
3. **token 数 $D$ 的定义**：是唯一 token 数还是含重复（多 epoch）？Chinchilla 的 $D$ 指**训练时实际见到的 token 总数**（含重复），但去重对泛化有影响，需结合数据去重研究解读。
4. **学习率调度**：Chinchilla 强调每个 $(N,D)$ 要用独立调优的 cosine 衰减学习率，否则拟合失真。看训练脚本时关注 LR schedule 是否随规模调整。
5. **是否训练到收敛**：扩展定律要求每个实验点都训练到收敛（或使用 IsoFLOP 曲线法），未收敛的点不能用于拟合。
6. **三种估计方法**：论文用了三种方法（参数拟合法、IsoFLOP 曲线法、梯度法）交叉验证，结论一致才可信。单一方法可能有偏。
7. **下游性能 vs 验证损失**：扩展定律拟合的是**验证损失**，下游任务性能与损失不完全单调，但大体一致。

## 7. 论文背景与动机

- **论文**：Hoffmann et al., *Training Compute-Optimal Large Language Models*, DeepMind, 2022. https://arxiv.org/abs/2203.15556
- **时代背景**：2020 年 Kaplan 扩展定律发布后，业界普遍相信"参数量比数据量更重要"，于是 GPT-3（175B/300B tokens）、Jurassic-1（178B）、MT-NLG（530B）等纷纷堆参数，数据相对不足。这些模型虽强，但单位算力的性价比存疑。
- **动机**：DeepMind 怀疑 Kaplan 定律高估了参数的收益。他们设计了**400+ 次受控实验**，每次都训练到收敛并独立调学习率，重新拟合扩展定律。
- **关键发现**：之前的模型普遍**严重训练不足**。正确做法是参数与数据等比例增长。Chinchilla（70B/1.4T）用与 GPT-3 相同算力却更优，一举证明结论。
- **影响**：此后 LLaMA 等明确采用"小模型 + 超量数据"策略（7B 训 1T tokens，远超 1:20），以在推理成本受限下最大化性能——这是 Chinchilla 定律的工程延伸。

## 8. 工程实践与调参直觉

- **预算规划三步走**：(1) 估算可用算力 $C$（GPU 数 × 每卡 FLOPs × 时间）；(2) 用 $N_{\text{opt}}\approx0.096\sqrt C$、$D_{\text{opt}}\approx1.73\sqrt C$ 定规模；(3) 检查数据是否够 $D_{\text{opt}}$，不够则降 $N$ 并多轮训练。
- **数据不够时的取舍**：若数据不足 $D_{\text{opt}}$，可降低 $N$ 使 $D/N$ 仍接近 20（小模型多数据），如 LLaMA-7B 用 1T tokens。这比"大模型少数据"更划算。
- **多轮训练的代价**：数据重复会降低边际收益（Chinchilla 拟合的 $D$ 含重复，但泛化收益递减）。实践中多轮训练需配合 dropout、数据增强。
- **推理预算视角**：若推理成本是主要约束，倾向"小模型 + 远超 1:20 的数据"，把成本从推理端转移到训练端（LLaMA 哲学）。
- **学习率与 batch size**：扩展定律假设 LR/batch 已调优。实际中 batch size 也有最优值（随算力增长），需联合调优。
- **Chinchilla 之后**：2024 年的研究（如 Llama-3 用 15T tokens 训 70B）显示，**远超 Chinchilla 最优的数据量**仍能持续提升性能，说明在数据充足时"过度训练"小模型以换取推理效率已成为新范式——但这不否定 Chinchilla 的"计算最优"定义，而是引入了"推理最优"的新维度。

## 9. 常见误区与陷阱

1. **"Chinchilla 说必须严格 1:20"**——不精确。1:20 是近似工程值，完整公式给出的是 $C^{0.5}$ 关系，且随拟合常数变化。20 是经验记忆数。
2. **"参数越多越好"**——在固定算力下错。参数过多而数据不足=训练不足，单位算力浪费。
3. **"数据越多越好，不用管参数"**——同样片面。数据过多而参数不足=模型容量不够，无法拟合数据规律。
4. **"用未收敛的 loss 拟合扩展定律"**——会高估大模型的收益（Kaplan 的错误）。必须训练到收敛或用 IsoFLOP 法。
5. **"Chinchilla 定律对下游任务也精确成立"**——定律拟合的是验证损失，下游任务有任务特异性，不能直接套用。
6. **"embedding 参数也算进 $N$"**——Chinchilla 主要用非嵌入参数，含 embedding 会扭曲配比。
7. **"Llama-3 用 15T tokens 训 70B 违反了 Chinchilla"**——不违反。Chinchilla 定义的是"给定算力下损失最优"，而 Llama-3 是"给定推理预算下性能最优"，二者目标不同。过度训练是为推理效率付的"训练税"。
8. **"扩展定律是物理定律"**——它是经验拟合，随数据质量、架构、优化器变化。换架构（如 MoE）需重新拟合。

## 10. 与其他方法对比

| 维度 | Kaplan (2020) | Chinchilla (2022) | LLaMA 策略 | Llama-3 / 过度训练 |
| --- | --- | --- | --- | --- |
| $N$ 指数 | 0.73 | 0.50 | — | — |
| $D$ 指数 | 0.27 | 0.50 | — | — |
| 最优 $D/N$ | ~1.7 | ~20 | ~20+（小模型多数据） | ~200+（过度训练） |
| 核心主张 | 参数优先 | 参数与数据等比 | 数据优先，小模型大推理效率 | 推理效率优先 |
| 典型模型 | GPT-3 (175B/300B) | Chinchilla (70B/1.4T) | LLaMA-7B (7B/1T) | Llama-3-8B (8B/15T) |
| 实验方法 | 未收敛外推 | 400+ 收敛实验 | 工程实践 | 工程实践 |

**要点**：
- Kaplan → Chinchilla 是从"参数优先"到"参数数据等比"的修正。
- Chinchilla → LLaMA 是从"计算最优"到"推理最优"的工程延伸（小模型多数据，牺牲训练算力换推理算力）。
- Llama-3 的"过度训练"进一步把"推理最优"推向极致，但 Chinchilla 的"计算最优"定义依然成立——它定义的是训练算力的最优用法，而非部署全周期的最优。

## 11. 扩展阅读

- **Chinchilla 论文**：Hoffmann et al., 2022. https://arxiv.org/abs/2203.15556
- **Kaplan 扩展定律**：Kaplan et al., *Scaling Laws for Neural Language Models*, 2020. https://arxiv.org/abs/2001.08361
- **后续修正**：Besiroglu et al., *Chinchilla Scaling Revisited*，对常数的再估计。
- **MoE 扩展定律**：*Scaling Laws for Mixture-of-Experts*，稀疏模型的扩展定律不同。
- **推理最优扩展**：Sardana et al., *Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws*, 2023. 引入推理成本的最优配比。
- **Llama-3 报告**：Meta, 2024. 展示过度训练的工程实践。
- **IsoFLOP 曲线法**：论文中第二种方法，固定多个 FLOPs 预算、各训多个规模，取每个预算下最优规模连成曲线，直观验证 $N\propto C^{0.5}$。
