# 06 Residual Connection

## 1. 这个模块在做什么

`Residual Connection` 的核心思想是：子层处理完之后，不要把原输入丢掉，而是加回来。

这有两个主要作用：

- 保留原始信息
- 让深层网络更容易训练

## 2. 所需数学知识

| 数学知识 | 用途 |
| --- | --- |
| 向量加法 | 直接把输入和子层输出相加 |
| 恒等映射 | 让信息可以直接穿过网络 |

## 3. 核心公式

`y = x + F(x)`

其中：

- `x` 是输入
- `F(x)` 是某个子层，例如 attention 或 FFN

## 4. 小例子

如果：

```text
x = [1.0, 2.0, 3.0]
F(x) = [0.1, -0.2, 0.3]
```

那么：

```text
y = [1.1, 1.8, 3.3]
```

这说明输出里同时保留了原输入和新增修正量。

## 5. PyTorch 实现

```python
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
```

对应独立代码文件：`../code/06_residual_connection.py`

## 6. 看代码时重点关注什么

- 相加前后维度必须一致。
- 残差不是替代子层，而是给子层增加一条直接通路。
