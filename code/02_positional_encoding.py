import torch


def positional_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    position = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32)
        * (-torch.log(torch.tensor(10000.0)) / d_model)
    )
    pe = torch.zeros(seq_len, d_model)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


seq_len = 4
d_model = 6
token_embeddings = torch.randn(seq_len, d_model)
pe = positional_encoding(seq_len, d_model)
output = token_embeddings + pe

print("positional encoding:")
print(pe)
print("output shape:", output.shape)
