import torch

# 模拟 GRPO 对一组 4 个候选输出计算优势值
rewards = torch.tensor([[1.0, 0.8, -0.5, -0.9]]) # 1x4 向量

mean = rewards.mean(dim=-1, keepdim=True)
std = rewards.std(dim=-1, keepdim=True)

# 计算优势 Advantage
advantages = (rewards - mean) / (std + 1e-8)

print("Original Reward Scores:", rewards[0].tolist())
print(f"Group Mean: {mean.item():.4f}, Group Std: {std.item():.4f}")
print("GRPO Relative Advantages (relative feedback):")
print(advantages[0].tolist())
# 正值代表高于平均，应强化；负值代表低于平均，应削弱
