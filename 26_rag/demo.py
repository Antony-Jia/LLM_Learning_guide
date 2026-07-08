import torch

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
