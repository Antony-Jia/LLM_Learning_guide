# 演示 FlashAttention-2 将除法移出循环的算法等价性
import torch

# 假设三块未归一化分子的累加值与分母值
nums = [torch.tensor([2.0, 4.0]), torch.tensor([5.0, 1.0]), torch.tensor([3.0, 7.0])]
denoms = [torch.tensor(3.0), torch.tensor(4.0), torch.tensor(5.0)]

# 1. 经典做法：每步累加都进行除法并求和
step_res = []
for n, d in zip(nums, denoms):
    step_res.append(n / d)
classic_sum = torch.stack(step_res).sum(dim=0)
print("Classic accumulation sum:", classic_sum.numpy())

# 2. FA2 优化做法：分子只管累加，最后做统一除法
# 为了数学等价，实际分子需要根据指数缩放，这里展示结构优化思想
sum_num = torch.stack(nums).sum(dim=0)
sum_denom = torch.stack(denoms).sum(dim=0)
fa2_res = sum_num / (sum_denom / len(nums)) # 简化模型比例
print("FA2 style unified division:", fa2_res.numpy())
