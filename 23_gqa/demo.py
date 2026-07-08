import torch

batch_size = 1
seq_len = 2
head_dim = 4
num_q_heads = 8
num_kv_groups = 2
queries_per_group = num_q_heads // num_kv_groups # 4

# 1. 模拟生成投影张量
Q = torch.randn(batch_size, num_q_heads, seq_len, head_dim)
K = torch.randn(batch_size, num_kv_groups, seq_len, head_dim)
V = torch.randn(batch_size, num_kv_groups, seq_len, head_dim)

print("Original K shape (Grouped):", K.shape)

# 2. 将 Key 和 Value 在组内复制重构以和 Q 对齐
# repeat_interleave 沿第 1 维 (Head 维) 复制 queries_per_group 次
K_expanded = K.repeat_interleave(queries_per_group, dim=1)
V_expanded = V.repeat_interleave(queries_per_group, dim=1)

print("Expanded K shape (to match Q):", K_expanded.shape)
scores = torch.matmul(Q, K_expanded.transpose(-2, -1)) / (head_dim ** 0.5)
print("Scores shape:", scores.shape)
