import math

import torch

torch.manual_seed(0)

batch_size = 1
seq_len = 3
d_model = 8
num_heads = 2
head_dim = d_model // num_heads

X = torch.randn(batch_size, seq_len, d_model)
W_q = torch.randn(d_model, d_model)
W_k = torch.randn(d_model, d_model)
W_v = torch.randn(d_model, d_model)
W_o = torch.randn(d_model, d_model)

Q = X @ W_q
K = X @ W_k
V = X @ W_v

Q = Q.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
K = K.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
V = V.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)

scores = Q @ K.transpose(-2, -1) / math.sqrt(head_dim)
weights = torch.softmax(scores, dim=-1)
heads = weights @ V

concat = heads.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
output = concat @ W_o

print("weights shape:", weights.shape)
print("concat shape:", concat.shape)
print("output shape:", output.shape)
