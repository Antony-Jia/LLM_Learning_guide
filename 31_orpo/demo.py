import torch
import torch.nn.functional as F

alpha = 0.1

# 模拟当前 Policy 模型对 chosen/rejected 回答的平均 log 概率
log_p_w = torch.tensor([-0.22])  # 对应概率约 80%
log_p_l = torch.tensor([-1.60])  # 对应概率约 20%
sft_loss = torch.tensor([0.25])  # 模拟交叉熵损失

# 1. 转化为概率
p_w = torch.exp(log_p_w)
p_l = torch.exp(log_p_l)

# 2. 计算 odds
odds_w = p_w / (1.0 - p_w + 1e-7)
odds_l = p_l / (1.0 - p_l + 1e-7)

# 3. 计算几率比 Odds Ratio
odds_ratio = odds_w / (odds_l + 1e-7)
log_or = torch.log(odds_ratio + 1e-7)

# 4. 计算惩罚项
or_penalty = -F.logsigmoid(log_or)
total_loss = sft_loss + alpha * or_penalty

print("ORPO Loss Steps:")
print("  Odds Chosen:  ", odds_w.item())
print("  Odds Rejected:", odds_l.item())
print("  Log Odds Ratio:", log_or.item())
print("  OR Penalty:   ", or_penalty.item())
print("  Total Loss:   ", total_loss.item())
