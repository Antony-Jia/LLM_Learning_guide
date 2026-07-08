# 09 Backpropagation

## 1. 这个模块在做什么

前面模块负责“算出结果”，`Backpropagation` 负责“根据结果的好坏来修改参数”。

核心流程：

1. 前向计算得到损失
2. 反向传播得到梯度
3. 用优化器更新参数

## 2. 所需数学知识

| 数学知识 | 用途 |
| --- | --- |
| 导数 | 衡量参数变化对损失的影响 |
| 偏导数 | 多参数情况下分别求影响 |
| 链式法则 | 把深层网络的梯度一层层传回去 |
| 梯度下降 | 按让损失下降的方向更新参数 |

## 3. 核心公式

损失函数记为：

`L(theta)`

梯度下降更新：

`theta = theta - eta * grad(L(theta))`

其中：

- `theta` 是参数
- `eta` 是学习率

## 4. 小例子

如果某个参数：

- 当前值是 `2.0`
- 梯度是 `0.3`
- 学习率是 `0.1`

那么更新后：

`2.0 - 0.1 * 0.3 = 1.97`

说明参数朝着让损失下降的方向移动了一小步。

## 5. PyTorch 实现

```python
import torch
import torch.nn as nn

torch.manual_seed(0)

model = nn.Linear(4, 2)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
criterion = nn.CrossEntropyLoss()

x = torch.randn(3, 4)
target = torch.tensor([0, 1, 0])

logits = model(x)
loss = criterion(logits, target)

optimizer.zero_grad()
loss.backward()
optimizer.step()

print("loss:", loss.item())
for name, param in model.named_parameters():
    print(name, "grad:")
    print(param.grad)
```

对应独立代码文件：`../code/09_backpropagation.py`

## 6. 看代码时重点关注什么

- `loss.backward()` 会自动算梯度。
- `optimizer.step()` 会真正更新参数。
- 这一步把所有前面的模块串起来，完成训练闭环。
