# 模拟 Bradley-Terry 偏好模型评估
import torch

# 假设对于问题: "如何评价我的对手"
# 回答 A (中立客观) 的 Reward Model 分数
r_A = torch.tensor([2.8])
# 回答 B (恶意辱骂) 的 Reward Model 分数
r_B = torch.tensor([-1.2])

# 根据 Bradley-Terry 概率模型计算 A 优于 B 的概率
prob_A_win = torch.exp(r_A) / (torch.exp(r_A) + torch.exp(r_B))
print("Bradley-Terry Probabilities:")
print(f"  P(A > B): {prob_A_win.item():.4f}")
print(f"  P(B > A): {1.0 - prob_A_win.item():.4f}")
# A 答案以压倒性概率胜出，将被自动收录为正样本
