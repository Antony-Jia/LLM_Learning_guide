import torch

# 验证 Newton-Schulz 快速正交投影算法
dim = 3
torch.manual_seed(10)

# 生成一个非正交的梯度随机矩阵
G = torch.randn(dim, dim)
print("Original G matrix:")
print(G.numpy())

# Newton-Schulz 迭代
X = G / G.norm()
I = torch.eye(dim)

for _ in range(10):
    XTX = torch.mm(X.t(), X)
    X = 0.5 * torch.mm(X, 3.0 * I - XTX)

print("\nOrthogonalized Matrix X:")
print(X.numpy())

# 验证正交性: X^T * X 应极其接近单位矩阵 I
verification = torch.mm(X.t(), X)
print("\nX^T * X verification (should be close to Identity):")
print(verification.detach().numpy())
print("Is Orthogonal?", torch.allclose(verification, I, atol=1e-3))
