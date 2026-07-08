import torch
import torch.nn as nn

batch_size = 1
seq_len = 3
d_model = 8
num_heads = 4
head_dim = d_model // num_heads

# 模拟输入
x = torch.randn(batch_size, seq_len, d_model)

# 1. 投影层
q_proj = nn.Linear(d_model, d_model)
k_proj = nn.Linear(d_model, head_dim) # 输出只有 1 个头特征
v_proj = nn.Linear(d_model, head_dim)

Q = q_proj(x).view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
K = k_proj(x).view(batch_size, seq_len, 1, head_dim).transpose(1, 2) # [B, 1, L, d_k]
V = v_proj(x).view(batch_size, seq_len, 1, head_dim).transpose(1, 2)

print("Q shape (Multi-Head):   ", Q.shape)
print("K shape (Single-Head):  ", K.shape)

# 2. 计算时进行广播矩阵乘法
# K.transpose(-2, -1) 形状是 [B, 1, d_k, L]
# Q [B, H, L, d_k] @ K [B, 1, d_k, L] -> 广播 Head 轴得到 [B, H, L, L]
scores = torch.matmul(Q, K.transpose(-2, -1)) / (head_dim ** 0.5)
print("Scores shape (Broadcasted):", scores.shape)
