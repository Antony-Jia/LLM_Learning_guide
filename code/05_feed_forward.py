import torch
import torch.nn as nn

torch.manual_seed(0)

seq_len = 3
d_model = 4
d_ff = 8

ffn = nn.Sequential(
    nn.Linear(d_model, d_ff),
    nn.GELU(),
    nn.Linear(d_ff, d_model),
)

X = torch.randn(seq_len, d_model)
output = ffn(X)

print("input shape:", X.shape)
print("output shape:", output.shape)
print(output)
