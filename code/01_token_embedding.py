import torch
import torch.nn as nn

torch.manual_seed(0)

vocab_size = 6
embed_dim = 4
embedding = nn.Embedding(vocab_size, embed_dim)

token_ids = torch.tensor([1, 3, 2])
embedded = embedding(token_ids)

print("token_ids shape:", token_ids.shape)
print("embedded shape:", embedded.shape)
print("embedded:")
print(embedded)
