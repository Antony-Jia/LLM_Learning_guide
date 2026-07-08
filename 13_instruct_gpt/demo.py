import torch

# 模拟 PPO Policy 裁剪过程
# prob_ratio: 新策略动作概率 / 旧策略动作概率
prob_ratio = torch.tensor([0.9, 1.1, 1.3, 1.5, 0.7])
# 假设当前动作的优势优势优势函数 A (Advantage)
advantage = torch.tensor([0.5, 0.8, -0.4, 0.6, -0.8])
eps = 0.2

# 1. 优势值加权乘积
surr1 = prob_ratio * advantage
# 2. 限制比率后的优势值
clipped_ratio = torch.clamp(prob_ratio, 1 - eps, 1 + eps)
surr2 = clipped_ratio * advantage

# 3. 悲观估计取最小值
ppo_loss = -torch.min(surr1, surr2)

print("Original Ratios:", prob_ratio.numpy())
print("Clipped Ratios: ", clipped_ratio.numpy())
print("PPO Penalty Losses (negative means reward):")
print(ppo_loss.numpy())
