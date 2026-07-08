import math

import torch

torch.manual_seed(0)

seq_len = 3
d_model = 4
d_k = 4

X = torch.randn(seq_len, d_model)
W_q = torch.randn(d_model, d_k)
W_k = torch.randn(d_model, d_k)
W_v = torch.randn(d_model, d_k)

Q = X @ W_q
K = X @ W_k
V = X @ W_v

scores = Q @ K.T / math.sqrt(d_k)
weights = torch.softmax(scores, dim=-1)
output = weights @ V

print("scores:")
print(scores)
print("attention weights:")
print(weights)
print("output:")
print(output)
