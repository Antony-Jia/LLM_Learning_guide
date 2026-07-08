import torch
import torch.nn as nn
import torch.nn.functional as F

# SiLU 在 PyTorch 中就是 Swish (beta=1)
# SwiGLU(x) = (SiLU(xW) * xV) * W2

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        # 门控分支 W 和 投影分支 V
        self.W = nn.Linear(d_model, d_ff)
        self.V = nn.Linear(d_model, d_ff)
        self.W2 = nn.Linear(d_ff, d_model)
        
    def forward(self, x):
        gate = F.silu(self.W(x)) # Swish(xW)
        proj = self.V(x)          # xV
        return self.W2(gate * proj)

x = torch.randn(2, 3, 8) # batch=2, seq=3, d_model=8
swiglu = SwiGLU(d_model=8, d_ff=16)
out = swiglu(x)
print("Input shape:", x.shape)
print("Output shape:", out.shape)
