import torch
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
print("\nCausal Mask M:")
print(mask.numpy())

# 3. 加上 Mask 并做 Softmax
masked_scores = scores + mask
weights = F.softmax(masked_scores, dim=-1)

print("\nAttention Weights A (Softmax output):")
print(weights[0].detach().numpy())
# 右上角（未来位置）的权重应全部为 0.00
