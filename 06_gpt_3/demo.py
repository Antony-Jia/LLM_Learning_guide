# 模拟 In-Context Learning (上下文学习) 时的条件概率偏移
import torch
import torch.nn.functional as F

# 假设模型对 "绿色" 和 "红色" 在没有 context 时的先验分数
# 我们模拟 Query 是 "西瓜"
raw_logits = torch.tensor([1.2, 1.1]) # [红色, 绿色]

# 假设加上 3 个样例后的注意力加权投影偏移 (增加对绿色的相似度得分)
context_attention_bias = torch.tensor([-0.2, 1.8])

# 计算加权后的最终得分
final_logits = raw_logits + context_attention_bias
probs_before = F.softmax(raw_logits, dim=-1)
probs_after = F.softmax(final_logits, dim=-1)

print("Prior Probabilities (without In-Context Examples):")
print(f"  红色: {probs_before[0]:.4f}, 绿色: {probs_before[1]:.4f}")
print("\nPosterior Probabilities (with In-Context Examples):")
print(f"  红色: {probs_after[0]:.4f}, 绿色: {probs_after[1]:.4f}")
