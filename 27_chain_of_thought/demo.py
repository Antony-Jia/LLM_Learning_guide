# 模拟思维链条件概率偏移增益
import torch
import torch.nn.functional as F

# 假设直接输出 "答案: 6" 和 错猜值 "答案: 5" 的先验 Logits
logits_direct = torch.tensor([1.5, 1.8]) # [答案 6, 答案 5]
probs_direct = F.softmax(logits_direct, dim=-1)

# 模拟输入 "5-2=3, 3+3=6" 这一步步中间思维逻辑后的条件偏移量
cot_attention_shift = torch.tensor([2.5, -1.0])
logits_cot = logits_direct + cot_attention_shift
probs_cot = F.softmax(logits_cot, dim=-1)

print("Prior Prob (Direct Answer):")
print(f"  Correct (6): {probs_direct[0].item():.4f}, Wrong (5): {probs_direct[1].item():.4f}")
print("\nPosterior Prob (With Chain of Thought):")
print(f"  Correct (6): {probs_cot[0].item():.4f}, Wrong (5): {probs_cot[1].item():.4f}")
