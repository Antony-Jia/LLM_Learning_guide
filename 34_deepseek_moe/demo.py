import torch
import torch.nn as nn

# 模拟 DeepSeekMoE 共享专家与细粒度专家融合
torch.manual_seed(10)

dim = 4
num_shared = 2
num_routed = 4
r_dim = 4

# 输入
x = torch.randn(1, dim)

# 1. 共享专家输出（始终激活）
shared_w = torch.randn(num_shared, dim, r_dim)
shared_out = torch.zeros(1, r_dim)
for i in range(num_shared):
    shared_out += torch.matmul(x, shared_w[i])

# 2. 细粒度路由专家（只激活 Top-1）
routed_w = torch.randn(num_routed, dim, r_dim)
router_logits = torch.randn(num_routed) # 模拟得分

# 选出 Top-1 细粒度专家索引
top1_idx = torch.argmax(router_logits).item()
routed_out = torch.matmul(x, routed_w[top1_idx])

# 3. 最终融合
output = shared_out + routed_out
print("Shared Expert Output:", shared_out.detach().numpy())
print(f"Routed Expert Chosen: Index {top1_idx}")
print("Final Combined Output:", output.detach().numpy())
