# 26 RAG (Retrieval-Augmented Generation)

## 1. 这个模块在做什么

RAG（Retrieval-Augmented Generation，检索增强生成）是解决大语言模型"知识幻觉"和"知识时效性"问题的核心方案。它的思路直观而有效：**在生成回答之前，先从外部知识库中检索相关文档，将检索到的内容作为上下文拼接到 Prompt 中，再让 LLM 基于这些参考资料生成回答**。

### 1.1 要解决的核心问题

| 问题 | 表现 | RAG 的解决方式 |
| --- | --- | --- |
| 知识幻觉 | LLM 编造看似合理但错误的事实 | 提供检索到的真实文档作为参考 |
| 知识过时 | 训练截止后的事件模型不知道 | 外部数据库可实时更新 |
| 私有数据 | LLM 未见过企业内部文档 | 检索企业私有知识库 |
| 不可追溯 | 无法知道答案来自哪里 | 可以引用检索到的源文档 |
| 参数效率 | 把所有知识塞进参数不现实 | 知识存储在外部，模型只做推理 |

### 1.2 RAG 的完整流程

1. **文档预处理**：将知识库中的文档切分为小的文本块（Chunk）
2. **向量化**：用 Embedding 模型将每个文本块编码为向量
3. **存储**：将向量存入向量数据库（如 FAISS、Milvus、Pinecone）
4. **检索**：用户提问时，将问题向量化，在数据库中检索最相似的 Top-K 文档块
5. **生成**：将检索到的文档块和用户问题拼接为 Prompt，送入 LLM 生成回答

### 1.3 RAG vs 微调

| 特性 | RAG | 微调 |
| --- | --- | --- |
| 知识更新 | 实时（更新数据库即可） | 需要重新训练 |
| 计算成本 | 推理时多一次检索 | 推理时无额外开销 |
| 可追溯性 | 可引用来源 | 无法追溯 |
| 适合场景 | 事实性知识、动态数据 | 技能学习、风格适配 |
| 结合使用 | 可以与微调结合（先微调能力，再 RAG 知识） | — |

## 2. 所需数学知识

| 数学知识 | 在本文中的作用 |
| --- | --- |
| 余弦相似度 | 计算查询向量与文档向量之间的方向相似性 |
| 向量归一化 | 将向量投影到单位球面，使内积等价于余弦相似度 |
| Top-K 选择 | 从 N 个候选中选择相似度最高的 K 个 |
| 近似最近邻搜索 (ANN) | 理解为什么大规模检索需要近似算法 |
| Chunk 分块策略 | 理解文档切分对检索质量的影响 |

### 2.1 余弦相似度 vs 点积

余弦相似度只关注向量方向，忽略模长：

$$\cos(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{q} \cdot \mathbf{d}}{\|\mathbf{q}\| \|\mathbf{d}\|}$$

如果向量已经归一化（$\|\mathbf{q}\| = \|\mathbf{d}\| = 1$），则余弦相似度等价于点积：

$$\cos(\mathbf{q}, \mathbf{d}) = \mathbf{q} \cdot \mathbf{d}$$

这正是实际实现中先归一化再用矩阵乘法计算相似度的原因——矩阵乘法在 GPU 上高度优化。

### 2.2 近似最近邻搜索 (ANN)

对于 $N$ 个文档向量，精确检索需要 $O(N \times d)$ 的计算量。当 $N = 10^7$ 时，这在实时推理中不可接受。

ANN 算法（如 HNSW、IVF）通过构建索引结构，将检索复杂度降到 $O(\log N \times d)$，代价是可能遗漏少量真实最近邻（召回率 < 100% 但通常 > 95%）。

## 3. 核心公式

### 3.1 余弦相似度

设用户问题经过向量模型得到的向量为 $\mathbf{q} \in \mathbb{R}^d$，数据库中第 $i$ 个文档块的向量为 $\mathbf{d}_i \in \mathbb{R}^d$：

$$\text{Similarity}(\mathbf{q}, \mathbf{d}_i) = \cos(\theta) = \frac{\mathbf{q} \cdot \mathbf{d}_i}{\|\mathbf{q}\| \|\mathbf{d}_i\|}$$

### 3.2 Top-K 检索

$$\mathbf{D}^* = \text{TopK}_{i} \left( \text{Similarity}(\mathbf{q}, \mathbf{d}_i) \right)$$

即从 $N$ 个文档块中选择相似度最高的 $K$ 个（通常 $K = 3 \sim 10$）。

### 3.3 Prompt 构造

$$\text{Prompt} = \text{Concat}(\text{Context}(\mathbf{D}^*), \, \mathbf{q})$$

具体模板：

```
基于以下参考信息回答用户问题。如果参考信息中没有相关内容，请说"我不知道"。

参考信息：
[文档1] {retrieved_doc_1}
[文档2] {retrieved_doc_2}
[文档3] {retrieved_doc_3}

用户问题：{query}
回答：
```

### 3.4 批量相似度计算

将所有文档向量堆叠为矩阵 $D \in \mathbb{R}^{N \times d}$，查询向量 $\mathbf{q} \in \mathbb{R}^{1 \times d}$：

$$\text{scores} = \mathbf{q}_{\text{norm}} \cdot D_{\text{norm}}^T \in \mathbb{R}^{1 \times N}$$

其中 $\mathbf{q}_{\text{norm}} = \mathbf{q} / \|\mathbf{q}\|$, $D_{\text{norm}} = D / \|D\|$（按行归一化）。

## 4. 小例子

### 4.1 余弦相似度手算

设查询向量 $\mathbf{q} = [0.7, 0.2, 0.0, 0.6]$，两个文档向量：

- $\mathbf{d}_0 = [0.1, 0.9, 0.2, 0.0]$（关于音乐）
- $\mathbf{d}_1 = [0.8, 0.1, 0.1, 0.5]$（关于AI）

计算：
1. $\|\mathbf{q}\| = \sqrt{0.49 + 0.04 + 0 + 0.36} = \sqrt{0.89} \approx 0.943$
2. $\|\mathbf{d}_0\| = \sqrt{0.01 + 0.81 + 0.04 + 0} = \sqrt{0.86} \approx 0.927$
3. $\|\mathbf{d}_1\| = \sqrt{0.64 + 0.01 + 0.01 + 0.25} = \sqrt{0.91} \approx 0.954$
4. $\mathbf{q} \cdot \mathbf{d}_0 = 0.07 + 0.18 + 0 + 0 = 0.25$
5. $\mathbf{q} \cdot \mathbf{d}_1 = 0.56 + 0.02 + 0 + 0.30 = 0.88$
6. $\cos(\mathbf{q}, \mathbf{d}_0) = 0.25 / (0.943 \times 0.927) \approx 0.286$
7. $\cos(\mathbf{q}, \mathbf{d}_1) = 0.88 / (0.943 \times 0.954) \approx 0.978$

文档 1（关于AI）与查询"AI 的发展"相似度远高于文档 0（关于音乐），检索正确。

### 4.2 完整 RAG 流程示例

用户提问：`我的手机昨晚充不上电`

1. **Embedding**：`Embedding("我的手机昨晚充不上电") → [0.7, 0.2, 0.0, 0.6]`
2. **检索**：从售后文档库中找到最相似的文档块：
   - 文档 2（相似度 0.89）：`如果是昨晚刚升级了版本，请长按电源键重置充电IC...`
   - 文档 7（相似度 0.72）：`电池老化可能导致充电缓慢...`
3. **构造 Prompt**：
   ```
   参考信息：[文档2] 如果是昨晚刚升级了版本，请长按电源键重置充电IC...
   用户问题：我的手机昨晚充不上电
   ```
4. **LLM 生成**：`根据参考信息，您昨晚升级了系统版本，建议长按电源键重置充电IC...`

## 5. PyTorch 实现要点

```python
import torch

class SimpleRAG:
    def __init__(self, embed_dim=384):
        self.embed_dim = embed_dim
        self.doc_vectors = None  # [N, d]
        self.doc_texts = []
    
    def add_documents(self, texts, embeddings):
        """添加文档到知识库"""
        if self.doc_vectors is None:
            self.doc_vectors = embeddings
        else:
            self.doc_vectors = torch.cat([self.doc_vectors, embeddings], dim=0)
        self.doc_texts.extend(texts)
    
    def retrieve(self, query_vec, top_k=3):
        """检索最相关的 top_k 文档"""
        # 归一化
        query_norm = query_vec / query_vec.norm(dim=-1, keepdim=True)
        doc_norm = self.doc_vectors / self.doc_vectors.norm(dim=-1, keepdim=True)
        
        # 计算余弦相似度（归一化后等价于点积）
        scores = torch.mm(query_norm, doc_norm.t())  # [1, N]
        
        # Top-K
        top_scores, top_indices = torch.topk(scores.squeeze(0), top_k)
        
        results = []
        for score, idx in zip(top_scores, top_indices):
            results.append({
                'text': self.doc_texts[idx],
                'score': score.item()
            })
        return results
    
    def generate_prompt(self, query, retrieved_docs):
        """构造 RAG Prompt"""
        context = "\n".join([
            f"[文档{i+1}] {doc['text']}" 
            for i, doc in enumerate(retrieved_docs)
        ])
        prompt = f"""基于以下参考信息回答用户问题。如果参考信息中没有相关内容，请说"我不知道"。

参考信息：
{context}

用户问题：{query}
回答："""
        return prompt

# 使用示例
rag = SimpleRAG(embed_dim=4)
docs = ["手机充电需要使用原装充电器", "系统升级后建议重启设备", "AI 是人工智能的缩写"]
embeddings = torch.tensor([
    [0.1, 0.9, 0.2, 0.0],
    [0.8, 0.1, 0.1, 0.5],
    [0.3, 0.3, 0.8, 0.1]
])
rag.add_documents(docs, embeddings)

query_vec = torch.tensor([[0.7, 0.2, 0.0, 0.6]])
results = rag.retrieve(query_vec, top_k=2)
prompt = rag.generate_prompt("手机充不上电怎么办", results)
```

## 6. 看代码时重点关注什么

- **向量化检索的核心**：在于高效的最近邻搜索（ANN）。对于百万级文档库，暴力检索太慢，需要使用 HNSW、IVF 等索引算法（如 FAISS、Milvus）。
- **Chunk 分块策略**：文档切分的大小直接影响检索质量。太大则检索不精确，太小则上下文不完整。通常 256-512 tokens 是较好的折中。
- **Embedding 模型的选择**：检索质量高度依赖 Embedding 模型。常用模型包括 BGE、E5、text-embedding-ada-002 等。
- **重排序（Reranking）**：先用向量检索召回 Top-50，再用更精确的 Cross-Encoder 模型重排序选出 Top-3，可以显著提升精度。
- **混合检索**：结合向量检索（语义匹配）和 BM25（关键词匹配），取两者的并集或加权融合，效果通常优于单一方法。
- **Prompt 工程**：好的 RAG Prompt 应该明确指示模型"基于参考信息回答"，并包含"如果参考信息不相关则承认不知道"的兜底指令。
