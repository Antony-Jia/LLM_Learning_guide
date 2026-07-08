# 25 PagedAttention (分页注意力)

## 1. 这个模块在做什么

### 1.1 背景与动机

在 LLM 推理服务中，**KV Cache 的显存管理**是影响吞吐量的核心问题。传统推理框架（如 HuggingFace Transformers、早期 FasterTransformer）为每个请求**预分配一段连续的显存**存放 KV Cache，其大小按"最大可能序列长度"分配。这种做法带来严重的显存浪费：

1. **内部碎片（Internal Fragmentation）**：预分配按最大长度，但实际生成长度往往远短于最大值。例如最大设 2048，实际只生成 200，浪费 90%。
2. **外部碎片（External Fragmentation）**：不同请求的 KV Cache 大小不一，连续分配导致显存空间被切割成不连续碎片，虽有空闲但无法利用。

vLLM 团队的实测表明，传统方式下 **60%~80% 的显存被碎片浪费**，真正用于 KV Cache 的有效显存仅占 20%~40%。这意味着 GPU 显存利用率极低，并发请求数受限，吞吐量上不去。

### 1.2 核心思想

**PagedAttention** 借鉴操作系统的**虚拟内存分页（Paging）**机制：

> 将 KV Cache 划分为固定大小的**物理块（Physical Blocks）**，每个块存放 `block_size` 个 token 的 KV。逻辑上连续的序列，物理上由不连续的块组成，通过**块表（Block Table）**建立映射。

- **按需分配**：每生成一个 token 才申请一个块的 KV 空间（或填满当前块后申请新块），不预分配最大长度。
- **零碎片**：固定块大小消除外部碎片；按需分配消除内部碎片（仅最后一个块可能有少量浪费，平均浪费 < block_size 个 token）。
- **物理共享**：不同序列的公共前缀（如 system prompt）可指向同一物理块，实现显存级共享（Copy-on-Write）。

### 1.3 在 Transformer 发展史中的位置

PagedAttention 属于**推理系统基础设施**层面的创新，不改模型结构，只改显存管理：

```
连续分配（浪费大） ──► PagedAttention（分页管理） ──► 前缀缓存/共享
   早期框架              vLLM (2023)              进阶优化
```

它是 vLLM 成为最流行推理框架的核心技术，使 LLM 服务的吞吐量提升 2~4 倍。后续 SGLang、TensorRT-LLM 等框架也采纳了类似设计。

## 2. 所需数学知识

| 数学知识 | 用途 |
| --- | --- |
| 虚拟/物理地址映射 | 在逻辑 token 索引与不连续物理显存块间建立查找表 |
| 整除与取模 | 由逻辑 token 索引计算所属块号和块内偏移 |
| 分块矩阵乘法 | 理解注意力计算如何跨不连续物理块进行 |
| 显存利用率分析 | 量化碎片浪费与分页后的有效利用率 |
| Copy-on-Write (COW) | 理解前缀共享时的写时复制机制 |

### 2.1 虚拟/物理地址映射

类比 OS 虚拟内存：进程看到连续虚拟地址，实际映射到不连续物理页帧。PagedAttention 中：
- **逻辑地址** = token 在序列中的位置索引 $i$（0, 1, 2, ...）。
- **物理地址** = KV 向量在 GPU 显存中的实际存储位置。
- **块表** = 逻辑块号 → 物理块号的映射数组，类比页表。

### 2.2 整除与取模

给定逻辑 token 索引 $i$ 和块大小 $B$：
$$\text{逻辑块号} = \left\lfloor \frac{i}{B} \right\rfloor, \quad \text{块内偏移} = i \bmod B$$

通过块表查得逻辑块号对应的物理块号 $p$，则物理地址：
$$\text{物理地址} = \text{BlockPoolBase}[p] + \text{offset} \times \text{stride}$$

其中 stride 是单个 token KV 向量的字节跨度。

### 2.3 显存利用率分析

传统连续分配（按最大长度 $L_{\max}$ 预分配）的有效利用率：
$$\eta_{\text{traditional}} = \frac{\sum_j L_j}{N \times L_{\max}}$$
其中 $L_j$ 为第 $j$ 个请求的实际长度，$N$ 为请求数。当 $L_j \ll L_{\max}$ 时 $\eta$ 很低。

PagedAttention 的有效利用率：
$$\eta_{\text{paged}} = \frac{\sum_j L_j}{\sum_j \lceil L_j / B \rceil \times B} \approx 1 - \frac{N \times (B-1)/2}{\sum_j L_j}$$

仅最后一个块可能有未用空间，平均浪费约 $B/2$ 个 token 每请求。当 $L_j \gg B$ 时 $\eta \approx 1$。

## 3. 核心公式

### 3.1 块表与地址映射

设块大小为 $B$（如 16），序列的第 $i$ 个 token（$0 \le i < S$）：

$$\text{logical\_block}(i) = \left\lfloor \frac{i}{B} \right\rfloor$$

$$\text{block\_offset}(i) = i \bmod B$$

$$\text{physical\_block} = \text{BlockTable}\left[\text{logical\_block}(i)\right]$$

$$\mathbf{K}_{\text{addr}}(i) = \text{BlockPool}\left[\text{physical\_block}\right]\left[\text{block\_offset}(i)\right]$$

同理可得 $\mathbf{V}_{\text{addr}}(i)$。

### 3.2 分页注意力计算

标准注意力的 Key、Value 来自连续内存：
$$\text{Attn}(Q_i) = \text{softmax}\left(\frac{Q_i \cdot K_{0:S}^T}{\sqrt{d_k}}\right) V_{0:S}$$

PagedAttention 中 $K_{0:S}$ 和 $V_{0:S}$ 散布在多个不连续物理块中。计算时需遍历块表，逐块加载 KV：

$$\text{Attn}(Q_i) = \text{softmax}\left(\frac{Q_i \cdot \left[\bigcup_{b} K_{\text{BlockTable}[b]}\right]^T}{\sqrt{d_k}}\right) \left[\bigcup_{b} V_{\text{BlockTable}[b]}\right]$$

其中 $b$ 遍历 $0$ 到 $\lceil S/B \rceil - 1$ 的所有逻辑块号，$K_{\text{BlockTable}[b]}$ 是物理块 $\text{BlockTable}[b]$ 中的 $B$ 个 Key 向量。

### 3.3 块的按需分配

序列生成过程中，当前块已满时才申请新块：
$$\text{num\_blocks}(S) = \left\lceil \frac{S}{B} \right\rceil$$

每生成一个 token：
- 若 $S \bmod B \ne 0$：写入当前块的下一个 slot，无需新块。
- 若 $S \bmod B = 0$：当前块已满，从空闲块池申请新块，更新块表。

### 3.4 前缀共享与 Copy-on-Write

多个序列共享相同前缀（如相同 system prompt）时，它们的块表前几项指向**同一物理块**：

$$\text{BlockTable}_A[0:p] = \text{BlockTable}_B[0:p] = \text{shared\_blocks}$$

当某序列需要在前缀后写入不同内容时，触发 **Copy-on-Write**：复制该物理块到新块，修改块表指向新块，原块引用计数减 1。这避免了修改共享块影响其他序列。

### 3.5 显存节省量化

设 $N$ 个请求，每个共享长度 $P$ 的前缀，各自生成 $G_j$ 个独立 token。

- **无共享**：总 KV 显存 $\propto \sum_j (P + G_j)$。
- **有共享**：总 KV 显存 $\propto P + \sum_j G_j$。

当 $P \gg G_j$ 时（如长 system prompt + 短回答），节省接近 $N$ 倍。

## 4. 小例子

### 4.1 基本分页映射

设 `block_size = 4`，某序列已生成 10 个 token。

逻辑块划分：
- token 0~3 → 逻辑块 0
- token 4~7 → 逻辑块 1
- token 8~9 → 逻辑块 2（未满，仅 2 个 token）

块表（假设物理块池中分配到的块号为 `[7, 3, 12]`）：

| 逻辑块号 | 物理块号 |
| --- | --- |
| 0 | 7 |
| 1 | 3 |
| 2 | 12 |

查 token 5 的 KV：
- $\text{logical\_block} = \lfloor 5/4 \rfloor = 1$
- $\text{offset} = 5 \bmod 4 = 1$
- $\text{physical\_block} = \text{BlockTable}[1] = 3$
- $\mathbf{K}(5) = \text{BlockPool}[3][1]$

查 token 9：
- $\text{logical\_block} = \lfloor 9/4 \rfloor = 2$
- $\text{offset} = 9 \bmod 4 = 1$
- $\text{physical\_block} = 12$
- $\mathbf{K}(9) = \text{BlockPool}[12][1]$

### 4.2 注意力计算跨块

计算 token 9 对 token 0~9 的注意力，需加载：
- 物理块 7 的 4 个 Key（token 0~3）
- 物理块 3 的 4 个 Key（token 4~7）
- 物理块 12 的 2 个 Key（token 8~9）

这 10 个 Key 物理上分散在 3 个块中，注意力 kernel 需按块表逐块加载并拼接（逻辑上）后做点积。

### 4.3 前缀共享示例

两个请求 A 和 B 共享 8 个 token 的 system prompt（`block_size=4`，占 2 个块）。

| 请求 | 块表 |
| --- | --- |
| A | [5, 8, 10, ...] |
| B | [5, 8, 15, ...] |

块 5 和 8 被共享（物理块 5、8 各存 4 个 token 的 KV）。A 的第 3 个逻辑块指向物理块 10，B 指向 15——各自独立。物理块 5、8 只存一份，节省 1 倍前缀显存。

### 4.4 显存利用率对比

设 10 个请求，最大长度 2048，实际平均生成 200 token，`block_size = 16`。

- **传统**：预分配 $10 \times 2048 = 20480$ token 的 KV 空间，实际用 $10 \times 200 = 2000$，利用率 $2000/20480 \approx 9.8\%$。
- **PagedAttention**：分配 $\lceil 200/16 \rceil = 13$ 块/请求，$10 \times 13 \times 16 = 2080$ token 空间，利用率 $2000/2080 \approx 96\%$。

利用率提升约 10 倍，可支持约 10 倍并发请求。

## 5. PyTorch 实现要点

PagedAttention 的核心是**自定义 CUDA/Triton kernel** 实现非连续内存的注意力计算。以下用 Python 模拟逻辑结构：

```python
import torch
import torch.nn as nn
import math

class BlockTableManager:
    """管理逻辑块到物理块的映射（模拟 vLLM 的 block table）。"""
    def __init__(self, block_size: int, num_blocks: int, head_dim: int, num_kv_heads: int):
        self.block_size = block_size
        self.num_blocks = num_blocks
        # 物理块池：预分配所有块的显存 [num_blocks, block_size, num_kv_heads, head_dim]
        self.block_pool_k = torch.zeros(
            num_blocks, block_size, num_kv_heads, head_dim
        )
        self.block_pool_v = torch.zeros(
            num_blocks, block_size, num_kv_heads, head_dim
        )
        self.free_blocks = list(range(num_blocks))  # 空闲块栈
        self.block_tables = {}  # seq_id -> [physical_block_numbers]
        self.block_refcounts = {}  # physical_block -> 引用计数（用于共享）

    def allocate_sequence(self, seq_id: int):
        """为新序列分配第一个块。"""
        phys = self.free_blocks.pop()
        self.block_tables[seq_id] = [phys]
        self.block_refcounts[phys] = 1

    def append_token(self, seq_id: int, token_idx: int, k_vec, v_vec):
        """向序列追加一个 token 的 KV，按需申请新块。"""
        logical_block = token_idx // self.block_size
        offset = token_idx % self.block_size
        table = self.block_tables[seq_id]

        # 当前块已满，申请新块
        if logical_block >= len(table):
            phys = self.free_blocks.pop()
            table.append(phys)
            self.block_refcounts[phys] = 1

        phys_block = table[logical_block]
        self.block_pool_k[phys_block, offset] = k_vec
        self.block_pool_v[phys_block, offset] = v_vec

    def get_kv(self, seq_id: int, token_idx: int):
        """根据逻辑 token 索引取出 KV 向量。"""
        logical_block = token_idx // self.block_size
        offset = token_idx % self.block_size
        phys_block = self.block_tables[seq_id][logical_block]
        k = self.block_pool_k[phys_block, offset]
        v = self.block_pool_v[phys_block, offset]
        return k, v

    def get_all_kv(self, seq_id: int, seq_len: int):
        """取出序列所有 token 的 KV（逻辑拼接不连续物理块）。"""
        num_logical_blocks = (seq_len + self.block_size - 1) // self.block_size
        table = self.block_tables[seq_id]
        k_list, v_list = [], []
        for b in range(num_logical_blocks):
            phys = table[b]
            # 该块有效 token 数（最后一块可能未满）
            valid = min(self.block_size, seq_len - b * self.block_size)
            k_list.append(self.block_pool_k[phys, :valid])
            v_list.append(self.block_pool_v[phys, :valid])
        return torch.cat(k_list, dim=0), torch.cat(v_list, dim=0)


def paged_attention(q_vec, block_manager: BlockTableManager, seq_id: int, seq_len: int, num_kv_heads: int, head_dim: int):
    """
    简化版 PagedAttention：从非连续块中加载 KV 计算注意力。
    实际实现用 Triton/CUDA kernel 在 GPU 上高效完成。
    q_vec: [num_kv_heads, head_dim]（单 token 的 Query，已 repeat 为 kv_heads 数）
    """
    k_all, v_all = block_manager.get_all_kv(seq_id, seq_len)
    # k_all, v_all: [seq_len, num_kv_heads, head_dim]

    # 转置便于批矩阵乘
    k_all = k_all.transpose(0, 1)  # [num_kv_heads, seq_len, head_dim]
    v_all = v_all.transpose(0, 1)
    # q_vec: [num_kv_heads, head_dim] -> [num_kv_heads, 1, head_dim]
    q_vec = q_vec.unsqueeze(1)

    # 注意力分数
    scores = torch.bmm(q_vec, k_all.transpose(1, 2)) / math.sqrt(head_dim)
    # scores: [num_kv_heads, 1, seq_len]
    weights = torch.softmax(scores, dim=-1)
    output = torch.bmm(weights, v_all)  # [num_kv_heads, 1, head_dim]
    return output.squeeze(1)
```

### 逐行解释要点

1. **`block_pool_k/v`**：预分配的物理块池，形状 `[num_blocks, block_size, num_kv_heads, head_dim]`。所有序列的 KV 都存在这个池中，通过块表索引。
2. **`free_blocks`**：空闲块栈，模拟 OS 的空闲页帧管理。分配时 pop，释放时 push。
3. **`append_token`**：每追加一个 token，检查当前块是否已满，满了才申请新块——这是按需分配的核心。
4. **`get_all_kv`**：遍历块表，逐块取出有效 KV 并逻辑拼接。实际 GPU 实现中这一步在 kernel 内完成，避免显式拼接。
5. **`paged_attention`**：用拼接后的 KV 做标准注意力。真实实现中，Triton kernel 直接按块表间接寻址，无需拼接。

## 6. 看代码时重点关注什么

### 6.1 块表的数据结构

vLLM 中块表存储为 GPU 上的张量 `[num_seqs, max_num_blocks]`，每个序列一行。注意力 kernel 通过 `block_table[seq_id][logical_block]` 间接寻址物理块。

### 6.2 block_size 的选择

- **太小**（如 1）：块表很大，间接寻址开销高，kernel 效率低。
- **太大**（如 256）：内部碎片回升（最后一块浪费多），且块内并行度高但灵活性下降。
- **vLLM 默认**：`block_size = 16`（GPU）或 `8`（CPU），是经验最优值。

### 6.3 CUDA/Triton kernel 的间接寻址

PagedAttention 的 kernel 与标准 FlashAttention 的关键区别：标准 FlashAttention 假设 KV 在连续内存中，可以用指针偏移顺序访问；PagedAttention 需要在 kernel 内部根据块表做**间接寻址（indirect addressing）**——每次加载一个块前先查块表得到物理地址。这增加了少量地址计算开销，但换来显存利用率的巨大提升。

### 6.4 Copy-on-Write 的触发

当 Beam Search 或并行采样产生分支时，共享前缀的块被多个序列引用。一旦某序列需要修改共享块中的 KV（实际上 KV 是只写一次的，不会修改已生成的 token），才触发复制。实际上 KV Cache 是追加式的，已有 token 的 KV 不变，因此 COW 主要用于"逻辑分支"时复制块表引用而非物理块。

### 6.5 Prefix Caching

vLLM 的进阶功能：识别不同请求的公共前缀，直接复用已计算的 KV 块，跳过这些 token 的 prefill 计算。这对多轮对话（共享历史）或相同 system prompt 的批量请求有巨大加速。

## 7. 论文背景与动机

- **论文**：Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C.H., Gonzalez, J., Zhang, H., & Stoica, I. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention*. SOSP 2023.（UC Berkeley, vLLM 团队）
- **时代背景**：2023 年初，LLM 服务成本高昂。早期推理框架显存利用率极低（<40%），并发能力差。Berkeley 的 SkyPilot 团队在部署 LLM 时发现显存碎片是瓶颈，灵感来自 OS 虚拟内存。
- **核心动机**：把 OS 成熟的虚拟内存分页机制应用到 KV Cache 管理，消除碎片，提升显存利用率，从而提高并发吞吐。
- **影响**：PagedAttention 使 vLLM 的吞吐量比 HuggingFace Transformers 高 2~24 倍（视场景），vLLM 迅速成为最流行的开源 LLM 推理框架。SOSP 2023 收录，标志 AI 系统研究的主流化。

## 8. 工程实践与调参直觉

### 8.1 block_size 的调优

- GPU 上 16 通常是最佳，兼顾碎片率和 kernel 效率。
- 某些场景（极短序列）可用 8；极长序列可试 32。
- vLLM 支持配置 `--block-size`，但一般无需修改默认值。

### 8.2 显存分配比例

vLLM 将 GPU 显存分为三部分：
- 模型权重（固定）
- 激活值（临时，约 10%~20%）
- KV Cache 块池（剩余，越大并发越多）

通过 `--gpu-memory-utilization`（默认 0.9）控制 KV Cache 池大小。设太高可能 OOM，太低浪费并发能力。

### 8.3 与 Continuous Batching 的配合

PagedAttention 与 **Continuous Batching（动态批处理）** 天然适配：新请求随时加入（分配新块表），完成的请求随时释放块。这比传统 static batching（等一批齐再处理）灵活得多，GPU 利用率高。

### 8.4 Prefix Caching 的使用

对于多轮对话或 RAG 场景（大量请求共享相同前缀），开启 prefix caching 可显著减少 prefill 计算量。vLLM 通过 `--enable-prefix-caching` 开启。

## 9. 常见误区与陷阱

### 9.1 "PagedAttention 改变了注意力计算"

**错误**。PagedAttention 只改变 KV Cache 的**存储和管理方式**，注意力数学公式完全不变。它是一个"存储层"优化，对模型语义透明。

### 9.2 "块越小越好，因为碎片更少"

**不完全**。块越小，块表越大，kernel 的间接寻址开销越高，且块内并行度降低。存在一个 sweet spot（通常 16），过小反而降低性能。

### 9.3 "PagedAttention 对单请求也加速"

**有限**。单请求时，PagedAttention 的主要收益是"按需分配"而非"预分配最大长度"，节省显存可支持更长序列。但单请求的注意力计算速度变化不大（间接寻址有少量开销）。其核心收益在**多请求并发**场景。

### 9.4 忽略块表的 GPU 存储

块表必须存在 GPU 上（作为张量），否则每次注意力计算都要 CPU→GPU 传块表，成为瓶颈。初学者易把块表存在 CPU dict 中，导致性能崩溃。

### 9.5 "物理块共享就是直接共享内存指针"

需注意引用计数和 COW。若简单共享指针而不管理引用，一个序列释放块时可能影响其他仍在使用该块的序列。vLLM 用引用计数管理共享块的生命周期。

## 10. 与其他方法对比

| 方法 | 原理 | 碎片 | 共享前缀 | 实现复杂度 |
| --- | --- | --- | --- | --- |
| 连续预分配 | 按最大长度分配 | 严重 | 不支持 | 低 |
| 动态连续分配 | 按需 realloc | 外部碎片严重 | 不支持 | 中 |
| PagedAttention | 固定块分页 | 几乎为零 | 支持（COW） | 高 |
| RingAttention | 跨 GPU 分片 KV | 取决于实现 | 不支持 | 高 |

### PagedAttention vs FlashAttention

两者正交且互补：FlashAttention 优化**单次注意力的计算效率**（减少 HBM 读写），PagedAttention 优化**KV Cache 的显存管理**（消除碎片）。vLLM 的 PagedAttention kernel 本身就融合了 FlashAttention 的分块计算思想，在非连续内存上实现高效注意力。

### PagedAttention vs KV Cache 量化

KV Cache 量化（如 INT8）压缩每个 KV 向量的字节，PagedAttention 优化分配策略。两者可叠加：分页管理 + 量化存储，进一步压缩显存。

## 11. 扩展阅读

- **原论文**：Kwon et al. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention*. SOSP 2023. arXiv:2309.06180.
- **vLLM 项目**：https://github.com/vllm-project/vllm
- **vLLM 文档**：PagedAttention 设计文档和 blog 讲解。
- **FlashAttention**：Dao et al. (2022). arXiv:2205.14135.（PagedAttention kernel 的计算基础）
- **Continuous Batching**：OSDI 2022, Orca: *A Distributed Serving System for Transformer-Based Generative Applications*.
- **SGLang**：https://github.com/sgl-project/sglang（受 vLLM 启发的进阶推理框架，支持 RadixAttention 前缀树缓存）
- **Triton kernel**：vLLM 的 PagedAttention kernel 用 Triton 编写，可读性高，推荐阅读源码 `vllm/attention/ops/paged_attn.py`。
- **Prefix Caching**：vLLM 0.4+ 的 `--enable-prefix-caching` 功能，对 RAG 和多轮对话场景有显著加速。
