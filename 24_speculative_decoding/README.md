# 24 Speculative Decoding (投机解码)

## 1. 这个模块在做什么

### 1.1 背景与动机

大语言模型（LLM）的自回归推理有一个根本性矛盾：**每生成一个 token，都要把整个模型权重和 KV Cache 从显存读进计算核**，但每个 token 只产生极少量的有效计算。这导致推理是**内存带宽受限（Memory-Bandwidth Bound）**的——GPU 的算力（TFLOPS）远未用满，瓶颈在于数据搬运。

具体而言，在 decode 阶段，batch size 通常较小（如 1~8），每步只处理 1 个 token，矩阵向量乘法（GEMV）的计算强度（Arithmetic Intensity = FLOPs / Bytes）极低，GPU 大量时间在等数据从 HBM 搬到 SRAM。

### 1.2 核心思想

**投机解码（Speculative Decoding）** 的灵感来自 CPU 的投机执行（Speculative Execution）：

> 用一个**小模型（Draft Model，草稿模型）**快速串行生成 $K$ 个候选 token，然后把这 $K$ 个 token **一次性并行**送入**大模型（Target Model，目标模型）**进行验证。大模型一次前向就能评估所有候选 token，相当于"批量解码"。

关键洞察：
- 小模型参数少，生成 $K$ 个 token 的总时间可能和大模型做 1 次前向差不多。
- 大模型一次前向可以并行处理 $K+1$ 个位置（用 KV Cache），计算密度高得多，算力利用率提升。
- 通过精心设计的**接受/拒绝采样**，可以保证最终输出分布与大模型单独采样**完全一致**——即"无损加速"。

### 1.3 在 Transformer 发展史中的位置

投机解码是**推理系统优化**的里程碑，属于"不改模型、只改推理流程"的加速方法：

```
量化 (INT8/INT4) ──► KV Cache 优化 (MQA/GQA) ──► PagedAttention ──► 投机解码
  压缩权重            压缩缓存              显存管理          计算调度
```

它由 Google（Chen et al., 2023）和 DeepMind（Leviathan et al., 2023）在 2022-2023 年几乎同时提出，迅速被集成进 vLLM、TensorRT-LLM 等推理框架。

## 2. 所需数学知识

| 数学知识 | 用途 |
| --- | --- |
| 拒绝采样 (Rejection Sampling) | 判定大模型是否接受小模型生成的候选 token |
| 均匀分布采样 | 生成随机数 $r \sim U(0,1)$ 用于接受判定 |
| 概率分布归一化 | 拒绝后从残差分布重新采样 |
| 期望加速比分析 | 计算平均接受 token 数与理论加速上限 |
| 自回归条件概率 | 理解 token 序列的联合概率分解 |

### 2.1 拒绝采样回顾

经典拒绝采样：要从分布 $q$（难以直接采样）采样，借助易采样的分布 $p$（满足 $p(x) \ge 0$ 且存在常数 $M$ 使 $q(x) \le M \cdot p(x)$）：
1. 从 $p$ 采样 $x \sim p$。
2. 以概率 $q(x) / (M \cdot p(x))$ 接受 $x$，否则拒绝重采。

投机解码的接受准则正是拒绝采样的变体，其中 $M=1$（因为概率分布最大值为 1），接受概率为 $\min(1, q(x)/p(x))$。

### 2.2 为什么能保证无损

关键定理：经过"接受/拒绝 + 残差重采样"后，最终输出的 token 分布恰好等于大模型的分布 $q$。证明思路：
- 接受 $x$ 的概率：$p(x) \cdot \min(1, q(x)/p(x)) = \min(p(x), q(x))$。
- 拒绝后从残差 $\text{norm}(\max(0, q - p))$ 采样得到 $x$ 的概率：$(1 - \sum_z \min(p(z), q(z))) \cdot \frac{\max(0, q(x)-p(x))}{\sum_z \max(0, q(z)-p(z))}$。
- 利用 $\sum_z \min(p(z),q(z)) + \sum_z \max(0, q(z)-p(z)) = 1$，可证两者之和 $= q(x)$。

### 2.3 期望接受长度

设小模型与大模型在每个位置的分布有"匹配度" $\alpha = \sum_x \min(p(x), q(x))$（即单步接受概率）。则 $K$ 个候选 token 的期望接受数（含第一个被拒绝的 token 会被替换）为：
$$\mathbb{E}[\text{accepted}] = \frac{1 - \alpha^{K+1}}{1 - \alpha}$$

当 $\alpha$ 接近 1（小模型很准）时，期望接受数接近 $K+1$；当 $\alpha$ 较低时，加速有限。

## 3. 核心公式

### 3.1 符号定义

- $p(x)$：小模型（Draft）在当前上下文下输出 token $x$ 的概率。
- $q(x)$：大模型（Target）在相同上下文下输出 token $x$ 的概率。
- $K$：小模型一次生成的候选 token 数（草稿长度）。
- $r \sim U(0,1)$：均匀分布随机数。

### 3.2 接受判定准则

对小模型生成的第 $i$ 个候选 token $x_i$：

1. 采样 $r \sim U(0, 1)$。
2. 计算 $A = \min\left(1, \frac{q(x_i)}{p(x_i)}\right)$。
3. 若 $r \le A$，**接受** $x_i$，继续验证 $x_{i+1}$。
4. 若 $r > A$，**拒绝** $x_i$，丢弃 $x_i$ 及其后所有候选，并从残差分布采样一个替代 token。

### 3.3 残差重采样

拒绝时，构造残差分布：
$$p'(x) = \max\left(0, \, q(x) - p(x)\right)$$

归一化后采样：
$$x_{\text{new}} \sim \frac{p'(x)}{\sum_z p'(z)}$$

这个 $x_{\text{new}}$ 作为该位置的最终输出，然后从大模型在此位置的 KV Cache 继续解码。

### 3.4 全部接受时的 bonus token

如果 $K$ 个候选全部被接受，大模型在验证最后一个位置时还会输出一个额外的概率分布 $q_{K+1}$，可以直接从中采样一个"bonus token"——相当于免费多得一个 token。因此最多一次生成 $K+1$ 个 token。

### 3.5 加速比分析

设大模型单步时间为 $T_b$，小模型单步时间为 $T_s$（通常 $T_s \ll T_b$），大模型并行验证 $K$ 个 token 的时间约 $T_b$（一次前向）。

每轮（一轮 = 小模型生成 $K$ 个 + 大模型验证一次）的期望产出 token 数：
$$\mathbb{E}[\text{tokens per round}] = \mathbb{E}[\text{accepted}] + \alpha^K \cdot 1 \quad (\text{bonus token 仅在全接受时获得})$$

近似地，若平均接受 $\mu$ 个 token，则加速比：
$$\text{Speedup} \approx \frac{\mu \cdot T_b}{T_b + K \cdot T_s}$$

当 $T_s \ll T_b$ 且 $\mu$ 接近 $K$ 时，加速比接近 $\mu$。实践中常见 1.5x~3x 加速。

### 3.6 修正版投机解码（Modified Speculative Decoding）

上述方法要求小模型和大模型用**相同的 tokenizer**（否则 $p, q$ 定义在不同词表上无法比较）。若 tokenizer 不同，需要用"投机采样"的变体或对齐词表。

## 4. 小例子

### 4.1 单步接受判定

小模型生成候选词"学习"，$p(\text{学习}) = 0.6$，大模型 $q(\text{学习}) = 0.8$。

- $A = \min(1, 0.8/0.6) = \min(1, 1.33) = 1.0$。
- 任何 $r \in [0,1]$ 都满足 $r \le 1.0$，**必定接受**。
- 直觉：大模型比小模型更倾向于这个词，当然接受。

### 4.2 单步拒绝

小模型生成"游戏"，$p(\text{游戏}) = 0.7$，大模型 $q(\text{游戏}) = 0.3$。

- $A = \min(1, 0.3/0.7) = 0.428$。
- 采样 $r = 0.6 > 0.428$，**拒绝**。
- 残差分布：$p'(x) = \max(0, q(x) - p(x))$。
  - 对"游戏"：$\max(0, 0.3 - 0.7) = 0$。
  - 对"学习"：$\max(0, 0.5 - 0.1) = 0.4$（假设 $q(\text{学习})=0.5, p(\text{学习})=0.1$）。
  - 对"阅读"：$\max(0, 0.2 - 0.2) = 0$。
- 归一化：$p'(\text{学习}) = 0.4 / 0.4 = 1.0$，从残差采样得"学习"。
- 最终该位置输出"学习"，与大模型分布一致。

### 4.3 多步序列示例

设 $K = 4$，小模型生成 `["我", "爱", "北京", "天安门"]`。

| 步 | 候选 | $p$ | $q$ | $A$ | $r$ | 结果 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 我 | 0.9 | 0.85 | 0.944 | 0.3 | 接受 |
| 2 | 爱 | 0.8 | 0.7 | 0.875 | 0.5 | 接受 |
| 3 | 北京 | 0.6 | 0.5 | 0.833 | 0.9 | **拒绝** |
| 4 | 天安门 | — | — | — | — | 丢弃 |

- 步 3 被拒绝，步 4 丢弃。
- 从步 3 的残差分布采样替代 token（如"上海"）。
- 本轮产出 3 个 token（"我"、"爱"、替代词），而非 1 个。
- 大模型只做了 1 次前向（验证 4 个位置），而非 3 次串行前向。

### 4.4 全接受 bonus

若 4 步全接受，大模型在验证第 4 步时还输出了第 5 位的分布，直接采样得 bonus token，本轮产出 5 个 token。

## 5. PyTorch 实现要点

```python
import torch
import torch.nn.functional as F

def speculative_sampling_step(
    draft_logits: torch.Tensor,   # [vocab_size] 小模型在候选位置的 logits
    target_logits: torch.Tensor,  # [vocab_size] 大模型在对应位置的 logits
    draft_token: int,             # 小模型生成的候选 token id
    temperature: float = 1.0,
):
    """
    对单个候选 token 执行接受/拒绝判定。
    返回: (accepted: bool, replacement_token: int or None)
    """
    # 1. 转为概率分布
    p = F.softmax(draft_logits / temperature, dim=-1)   # 小模型概率 p(x)
    q = F.softmax(target_logits / temperature, dim=-1)  # 大模型概率 q(x)

    # 2. 接受概率
    p_x = p[draft_token].item()
    q_x = q[draft_token].item()
    accept_prob = min(1.0, q_x / (p_x + 1e-10))

    # 3. 采样随机数判定
    r = torch.rand(1).item()
    if r <= accept_prob:
        return True, None   # 接受，无需替换
    else:
        # 4. 拒绝：从残差分布采样
        residual = torch.clamp(q - p, min=0.0)           # max(0, q - p)
        residual_sum = residual.sum().item()
        if residual_sum < 1e-10:
            # 极端情况：残差为零，直接从 q 采样
            replacement = torch.multinomial(q, num_samples=1).item()
        else:
            residual_prob = residual / residual_sum       # 归一化
            replacement = torch.multinomial(residual_prob, num_samples=1).item()
        return False, replacement


def speculative_decode(
    draft_model,
    target_model,
    prompt: torch.Tensor,   # [seq_len]
    max_new_tokens: int,
    K: int = 4,             # 草稿长度
):
    """
    投机解码主循环（简化版，省略 KV Cache 管理细节）。
    """
    generated = prompt.clone()
    while generated.size(0) - prompt.size(0) < max_new_tokens:
        # 1. 小模型串行生成 K 个候选 token
        draft_tokens = []
        draft_probs_list = []
        cur = generated
        for _ in range(K):
            draft_logits = draft_model(cur[:, None])[-1, 0]  # [vocab]
            draft_token = torch.multinomial(
                F.softmax(draft_logits, dim=-1), 1
            ).item()
            draft_tokens.append(draft_token)
            draft_probs_list.append(draft_logits)
            cur = torch.cat([cur, torch.tensor([draft_token])])

        # 2. 大模型并行验证 K+1 个位置
        #    把 generated + draft_tokens 一次性送入大模型
        verify_input = torch.cat([generated, torch.tensor(draft_tokens)])
        target_logits_all = target_model(verify_input[:, None])
        # target_logits_all[i] 对应位置 i 的下一个 token 预测

        # 3. 逐个判定接受/拒绝
        accepted_count = 0
        for i in range(K):
            target_logits = target_logits_all[len(generated) - 1 + i]
            accepted, replacement = speculative_sampling_step(
                draft_probs_list[i], target_logits, draft_tokens[i]
            )
            if accepted:
                accepted_count += 1
                generated = torch.cat([generated, torch.tensor([draft_tokens[i]])])
            else:
                # 拒绝：加入替代 token，停止本轮
                generated = torch.cat([generated, torch.tensor([replacement])])
                break
        else:
            # 4. 全部接受：bonus token
            bonus_logits = target_logits_all[-1]
            bonus_token = torch.multinomial(
                F.softmax(bonus_logits, dim=-1), 1
            ).item()
            generated = torch.cat([generated, torch.tensor([bonus_token])])

    return generated
```

### 逐行解释要点

1. **`F.softmax(draft_logits / temperature)`**：温度采样，temperature > 1 使分布更平滑，提高小模型多样性。
2. **`accept_prob = min(1.0, q_x / p_x)`**：核心接受准则。$q > p$ 时必定接受（$\min = 1$），$q < p$ 时按比例概率接受。
3. **`residual = torch.clamp(q - p, min=0.0)`**：残差分布只保留大模型比小模型"多出来"的概率质量。
4. **`torch.multinomial`**：按概率分布采样，是投机解码的随机性来源。
5. **大模型并行验证**：`verify_input` 包含 prompt + 所有候选 token，大模型一次前向得到所有位置的 logits，这是加速的核心。
6. **bonus token**：全接受时从大模型最后一个位置的 logits 采样，免费多一个 token。

## 6. 看代码时重点关注什么

### 6.1 KV Cache 的管理

投机解码的 KV Cache 管理是工程难点：
- 小模型维护自己的 KV Cache（串行生成 $K$ 步）。
- 大模型一次前向处理 $K+1$ 个位置，需要正确拼接 prompt 的 KV Cache 和候选 token 的 KV。
- 拒绝时，需要**回滚**大模型 KV Cache 到被拒绝位置（丢弃被拒绝 token 及之后的 KV）。

vLLM 等框架用 PagedAttention 的块表机制高效处理这种动态增删。

### 6.2 小模型与大模型的兼容性

- **Tokenizer 必须一致**：否则 $p(x)$ 和 $q(x)$ 定义在不同词表上，接受准则无意义。
- **上下文对齐**：小模型和大模型看到的 prompt 必须完全相同（包括特殊 token）。
- **温度一致**：采样温度需统一，否则概率分布不可比。

### 6.3 草稿长度 $K$ 的选择

- $K$ 太小：并行度不够，加速有限。
- $K$ 太大：小模型生成耗时增加，且后段候选接受率低（误差累积），浪费。
- 经验值：$K = 4 \sim 8$，取决于小模型与大模型的匹配度。

### 6.4 小模型的选择

- 理想小模型：与大模型同源（如同一家族的小尺寸版本），分布接近，接受率高。
- 常见搭配：LLaMA 70B + LLaMA 7B；GPT-4 + GPT-3.5。
- 也可用 **n-gram 模型** 或 **蒸馏小模型** 作为 draft。

### 6.5 批量投机解码

当 batch size > 1 时，不同请求的接受长度不同，导致批量内 token 数不齐。需要 padding 或动态批处理。这是工程实现的复杂点。

## 7. 论文背景与动机

- **论文 1**：Leviathan, Y., Kalman, M., & Matias, Y. (2023). *Fast Inference from Transformers via Speculative Decoding*. ICML 2023.（Google）
- **论文 2**：Chen, C., Borgeaud, S., Irving, G., Lespiau, J., Press, O., & Sifre, L. (2023). *Accelerating Large Language Model Decoding with Speculative Sampling*. arXiv:2302.01318.（DeepMind）
- **时代背景**：2022-2023 年，LLM 推理成本成为商业化瓶颈。传统加速（量化、KV 压缩）都在"压缩模型"，而投机解码另辟蹊径——**不改模型，改解码流程**，且保证输出分布不变。
- **核心动机**：利用大模型并行计算能力强但串行解码慢的矛盾，用小模型的"猜测"喂给大模型"批量验证"，把串行问题转化为并行问题。

## 8. 工程实践与调参直觉

### 8.1 何时使用投机解码

- **适合**：batch size 小（1~8）、生成长序列、对延迟敏感的场景。
- **不适合**：batch size 很大（>64）时，大模型本身已算力受限（而非带宽受限），投机解码的并行验证不再有优势，甚至变慢。

### 8.2 小模型质量 vs 速度的权衡

- 小模型太小：生成快但接受率低，浪费验证。
- 小模型太大：接受率高但生成慢，抵消加速。
- 经验：小模型参数量约为大模型的 1/10 ~ 1/50。

### 8.3 自投机解码（Self-Speculative Decoding）

用**同一个模型的不同层**做 draft：早期层输出粗略预测作为候选，完整模型验证。省去维护两个模型，但实现复杂。Medusa、EAGLE 等方法属于此类变体。

### 8.4 接受率的监控

生产环境应监控平均接受长度 $\mu$。若 $\mu < 2$，说明小模型与大模型分歧大，投机解码收益微薄，应考虑换更匹配的小模型或关闭投机解码。

## 9. 常见误区与陷阱

### 9.1 "投机解码会改变输出质量"

**错误**（在正确实现下）。投机解码的接受/拒绝准则经过数学证明保证最终输出分布与大模型独立采样完全一致，是**无损**的。如果实现有 bug（如残差分布计算错误、随机数不正确），才会导致分布偏移。

### 9.2 "小模型生成的 token 被接受就用，不被接受就丢"

**不完整**。被拒绝时不是简单丢弃，而是从残差分布 $\max(0, q-p)$ 采样一个替代 token。这个替代步骤是保证无损的关键，不能省略。

### 9.3 "草稿越长越好"

**错误**。由于自回归误差累积，小模型生成的越后面的 token 与大模型分歧越大，接受率递减。过长的草稿浪费小模型生成时间和验证计算。$K$ 应根据接受率动态调整。

### 9.4 "投机解码对任何模型都加速"

**错误**。当大模型本身已算力受限（大 batch、长 prefill）时，投机解码无益甚至有害。它只在**带宽受限的 decode 阶段**有效。

### 9.5 忽略 tokenizer 一致性

若小模型和大模型 tokenizer 不同（如 BPE vs SentencePiece），候选 token id 无法对应，接受准则失效。必须确保词表完全一致。

## 10. 与其他方法对比

| 方法 | 原理 | 无损？ | 加速比 | 额外需求 |
| --- | --- | --- | --- | --- |
| 量化 | 降低权重精度 | 有损 | 2-4x | 量化校准 |
| MQA/GQA | 压缩 KV Cache | 轻微有损 | 2-8x（KV） | 修改模型结构 |
| 投机解码 | 小模型猜测+大模型验证 | **无损** | 1.5-3x | 额外小模型 |
| 投机解码+GQA | 组合 | 无损 | 叠加 | 小模型 + GQA |
| Medusa | 多头并行预测 | 无损 | 2-3x | 训练额外头 |
| Lookahead Decoding | n-gram 并行 | 无损 | 1.5-2x | 无额外模型 |

### 投机解码 vs 量化

量化改模型权重（有损但通用），投机解码不改模型（无损但需额外小模型）。两者可叠加使用。

### 投机解码 vs Medusa

Medusa 在大模型上额外训练多个"预测头"并行预测未来多个 token，省去独立小模型，但需要训练额外参数且预测头数量有限。投机解码更通用但需维护两个模型。

## 11. 扩展阅读

- **原始论文 1**：Leviathan et al. (2023). *Fast Inference from Transformers via Speculative Decoding*. ICML 2023.
- **原始论文 2**：Chen et al. (2023). *Accelerating Large Language Model Decoding with Speculative Sampling*. arXiv:2302.01318.
- **Medusa**：Cai et al. (2024). *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*. arXiv:2401.10774.
- **EAGLE**：Li et al. (2024). *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty*. arXiv:2401.15077.
- **Lookahead Decoding**：Fu et al. (2024). *Break the Sequential Dependency of LLM Inference via Lookahead Decoding*. arXiv:2402.02057.
- **vLLM 投机解码实现**：vLLM 0.4+ 支持 `--speculative-model` 参数启用投机解码。
- **TensorRT-LLM**：NVIDIA 推理框架内置投机解码支持，文档见 NVIDIA Developer 页面。
- **Self-Speculative Decoding**：用同一模型的不同层做 draft，省去独立小模型。
