import torch
import math

# 用 PyTorch 验证分块 Softmax 合并的数学等价性
torch.manual_seed(0)
q = torch.tensor([[1.0, 2.0]]) # seq=1, dim=2
k1 = torch.tensor([[1.0, 1.5]])
k2 = torch.tensor([[2.0, 1.0]])

# 1. 经典全量 Softmax
scores1 = torch.matmul(q, k1.t())
scores2 = torch.matmul(q, k2.t())
scores = torch.cat([scores1, scores2], dim=-1)
weights_classic = torch.softmax(scores, dim=-1)
print("Classic Softmax Weights:", weights_classic.numpy())

# 2. 分块在线 Softmax 模拟
m1 = scores1.max()
d1 = torch.exp(scores1 - m1).sum()
out1 = torch.exp(scores1 - m1) / d1  # 局部输出

m2 = scores2.max()
d2 = torch.exp(scores2 - m2).sum()
out2 = torch.exp(scores2 - m2) / d2

# 在线合并
m_new = torch.maximum(m1, m2)
d_new = torch.exp(m1 - m_new) * d1 + torch.exp(m2 - m_new) * d2

# 合并后的权重还原
w1_merged = (torch.exp(m1 - m_new) * d1 * out1) / d_new
w2_merged = (torch.exp(m2 - m_new) * d2 * out2) / d_new
weights_merged = torch.cat([w1_merged, w2_merged], dim=-1)

print("Online Merged Weights: ", weights_merged.numpy())
print("Mathematically equivalent?", torch.allclose(weights_classic, weights_merged))
