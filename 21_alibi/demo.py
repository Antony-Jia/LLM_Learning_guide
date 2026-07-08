import torch
import torch.nn.functional as F

seq_len = 4
num_heads = 4
d_k = 2

# 1. 模拟 Q 和 K 点积结果
scores = torch.randn(num_heads, seq_len, seq_len)

# 2. 计算 4 个头的斜率
slopes = torch.tensor([2**(-8.0 * h / num_heads) for h in range(1, num_heads + 1)])
print("Head slopes m:", slopes.numpy())

# 3. 构造相对位置差矩阵 (Causal)
pos_i = torch.arange(seq_len).unsqueeze(1)
pos_j = torch.arange(seq_len).unsqueeze(0)
rel_dist = torch.clamp(pos_i - pos_j, min=0) # 模拟下三角距离

# 4. 生成 ALiBi 线性惩罚
alibi_penalty = -slopes.unsqueeze(1).unsqueeze(2) * rel_dist.unsqueeze(0)

# 5. 加到 Scores 矩阵上
final_scores = scores + alibi_penalty
weights = F.softmax(final_scores, dim=-1)

print("\nALiBi Penalty for Head 0 (slope = 0.25):\n", alibi_penalty[0].numpy())
print("\nFinal weights for Head 0:\n", weights[0].detach().numpy())
