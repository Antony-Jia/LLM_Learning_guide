import torch
import torch.nn.functional as F

torch.manual_seed(42)

dim = 4
num_experts = 4
k = 2

# 输入 Token 表示
x = torch.tensor([[0.5, 1.2, -0.4, 0.8]]) # 1 x 4
# 路由器网络参数
W_g = torch.randn(dim, num_experts)

# 1. 路由得分
logits = torch.matmul(x, W_g)
probs = F.softmax(logits, dim=-1)
print("Router original probabilities:")
print(probs[0].detach().numpy())

# 2. 过滤提取 Top-2 专家
topk_probs, topk_indices = torch.topk(probs, k, dim=-1)
print(f"\nTop-{k} Expert indices chosen:", topk_indices[0].tolist())
print(f"Top-{k} Expert weights:       ", topk_probs[0].tolist())

# 3. 归一化权重使之和为 1
topk_probs_normalized = topk_probs / topk_probs.sum(dim=-1, keepdim=True)
print("Normalized weights for blending:", topk_probs_normalized[0].tolist())
