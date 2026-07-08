import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        # 仅有缩放参数 gamma
        self.weight = nn.Parameter(torch.ones(dim))
        
    def forward(self, x):
        # 1. 沿最后一个特征轴求 pow(2).mean
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        # 2. 归一化并乘以 gamma
        return x * rms * self.weight

x = torch.tensor([[2.0, 4.0, 6.0]])
rmsnorm = RMSNorm(dim=3)
out = rmsnorm(x)

print("Input vector:", x.numpy())
print("RMSNorm output:", out.detach().numpy())
print("Output RMS:", torch.sqrt(out.pow(2).mean(-1)).item())
