import torch
import torch.nn as nn

torch.manual_seed(0)


class SmallSublayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.linear(x))


dim = 4
x = torch.randn(3, dim)
sublayer = SmallSublayer(dim)
fx = sublayer(x)
y = x + fx

print("x:")
print(x)
print("F(x):")
print(fx)
print("y = x + F(x):")
print(y)
