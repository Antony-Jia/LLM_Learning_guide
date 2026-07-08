import torch
import torch.nn as nn

torch.manual_seed(0)

x = torch.tensor([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])

mean = x.mean(dim=-1, keepdim=True)
var = x.var(dim=-1, unbiased=False, keepdim=True)
x_hat = (x - mean) / torch.sqrt(var + 1e-5)

layer_norm = nn.LayerNorm(3)
official = layer_norm(x)

print("manual normalized:")
print(x_hat)
print("nn.LayerNorm output:")
print(official)
