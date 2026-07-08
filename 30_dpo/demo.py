import torch
import torch.nn.functional as F

beta = 0.5

# 模拟策略模型对 chosen/rejected 回答算出的 log 概率
policy_chosen_logps = torch.tensor([-1.2])   # 相当于概率约 30%
policy_rejected_logps = torch.tensor([-2.5]) # 相当于概率约 8%

# 模拟参考模型原先对应的 log 概率
ref_chosen_logps = torch.tensor([-1.5])
ref_rejected_logps = torch.tensor([-1.8])

# 计算公式内部各项
pi_ratios = policy_chosen_logps - policy_rejected_logps # -1.2 - (-2.5) = 1.3
ref_ratios = ref_chosen_logps - ref_rejected_logps      # -1.5 - (-1.8) = 0.3

# 策略相比参考模型的提升量
diff = pi_ratios - ref_ratios # 1.3 - 0.3 = 1.0
loss = -F.logsigmoid(beta * diff).mean()

print("DPO loss calculation steps:")
print("  Policy Log Ratios: ", pi_ratios.item())
print("  Ref Log Ratios:    ", ref_ratios.item())
print("  Delta Ratio difference: ", diff.item())
print("  Final DPO Loss:    ", loss.item())
