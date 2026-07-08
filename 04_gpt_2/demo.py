import torch
import torch.nn as nn

n_layers = 12
d_model = 16

class MiniGPT2Block(nn.Module):
    def __init__(self, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.linear1 = nn.Linear(d_model, d_model)
        self.linear2 = nn.Linear(d_model, d_model)
        
        # 初始化权重
        with torch.no_grad():
            # 标准初始化
            self.linear1.weight.normal_(mean=0.0, std=0.02)
            # 针对残差输出的特殊初始化缩放 1 / sqrt(2 * n_layers)
            self.linear2.weight.normal_(mean=0.0, std=0.02 / ((2 * n_layers) ** 0.5))

block = MiniGPT2Block(layer_idx=11)
print("Standard linear weight std deviation:", block.linear1.weight.std().item())
print("Scaled residual linear weight std deviation:")
print(block.linear2.weight.std().item())
print("Theoretical target std:", 0.02 / (24 ** 0.5))
