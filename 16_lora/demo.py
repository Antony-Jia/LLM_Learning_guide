import torch
import torch.nn as nn

class MiniLoRALayer(nn.Module):
    def __init__(self, dim, r=4, alpha=8):
        super().__init__()
        self.scaling = alpha / r
        # 冻结的权重
        self.weight_W0 = nn.Parameter(torch.randn(dim, dim), requires_grad=False)
        
        # 训练权重
        self.lora_A = nn.Parameter(torch.randn(r, dim))
        self.lora_B = nn.Parameter(torch.zeros(dim, r)) # 初始化为 0
        
    def forward(self, x):
        # 基础输出
        h_base = x @ self.weight_W0.t()
        # LoRA 输出: (x * A^T * B^T) * scaling
        h_lora = (x @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return h_base + h_lora

x = torch.randn(1, 4) # 1 x 4
lora_layer = MiniLoRALayer(dim=4, r=2, alpha=4)

# 初始输出应该和基础输出完全等价，因为 lora_B 为 0
out_init = lora_layer(x)
base_only = x @ lora_layer.weight_W0.t()

print("Initial step check:")
print("  Matches base output?", torch.allclose(out_init, base_only))

# 模拟一步梯度更新后，lora_B 变得不为零
with torch.no_grad():
    lora_layer.lora_B.fill_(0.5)

out_after = lora_layer(x)
print("\nAfter training update step (lora_B != 0):")
print("  Output changed?", not torch.allclose(out_after, base_only))
