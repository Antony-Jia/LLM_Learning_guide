import torch
import torch.nn as nn

# 创建一个简单的权重参数
w = torch.tensor([10.0], requires_grad=True)

# 模拟大 Loss 突然带来的极端梯度
grad_extreme = torch.tensor([25.0])
w.grad = grad_extreme

print("Gradient before clipping:", w.grad.item())

# 执行梯度裁剪，设定阈值 max_norm = 2.0
# 计算范数并裁剪
grad_norm = torch.norm(w.grad)
max_norm = 2.0

if grad_norm > max_norm:
    # w.grad = w.grad * (max_norm / grad_norm)
    # 这里我们直接调用 PyTorch 内部计算方式
    clip_coef = max_norm / (grad_norm + 1e-6)
    w.grad.detach().mul_(clip_coef)

print("Gradient after clipping: ", w.grad.item())
