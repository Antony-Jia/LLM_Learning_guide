import torch
import torch.nn.functional as F

seq_len = 3
num_heads = 2
d_k = 2

# 模拟点积分数 [num_heads, seq_len, seq_len]
raw_scores = torch.ones(num_heads, seq_len, seq_len) * 2.0

# 1. 计算 ALiBi 头斜率 m
slopes = torch.tensor([2**(-8.0 * h / num_heads) for h in range(1, num_heads + 1)])
print("Head slopes m:", slopes.tolist())

# 2. 计算相对距离矩阵
pos_i = torch.arange(seq_len).unsqueeze(1)
pos_j = torch.arange(seq_len).unsqueeze(0)
dist = torch.abs(pos_i - pos_j) # 对角线为 0
print("\nDistance matrix:\n", dist.numpy())

# 3. 计算 ALiBi 偏置
bias = -slopes.unsqueeze(1).unsqueeze(2) * dist.unsqueeze(0)
print("\nALiBi Bias for each head:")
print(bias.numpy())

# 4. 叠加偏置后做 Softmax
final_scores = raw_scores + bias
weights = F.softmax(final_scores, dim=-1)
print("\nFinal Attention Weights (with ALiBi bias):")
print(weights.numpy())
