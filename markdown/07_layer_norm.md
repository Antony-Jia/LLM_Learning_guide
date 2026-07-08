# 07 LayerNorm

## 1. 这个模块在做什么

`LayerNorm` 会对单个样本内部的特征维度做标准化，让数值分布更稳定。

## 2. 所需数学知识

| 数学知识 | 用途 |
| --- | --- |
| 均值 | 计算当前向量的中心 |
| 方差 | 计算当前向量的离散程度 |
| 标准差 | 做归一化缩放 |
| 仿射变换 | 再乘可学习参数并加偏置 |

## 3. 核心公式

先求均值和方差：

`mu = (1 / d) * sum(x_i)`

`sigma^2 = (1 / d) * sum((x_i - mu)^2)`

归一化：

`x_hat = (x - mu) / sqrt(sigma^2 + eps)`

再缩放平移：

`y = gamma * x_hat + beta`

## 4. 小例子

设：

```text
x = [1.0, 2.0, 3.0]
```

均值是 `2.0`。归一化后：

- 小于均值的变成负数
- 大于均值的变成正数

这能让不同层的数值范围更稳定。

## 5. PyTorch 实现

```python
import torch
import torch.nn as nn

torch.manual_seed(0)

x = torch.tensor([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])

mean = x.mean(dim=-1, keepdim=True)
var = x.var(dim=-1, unbiased=False, keepdim=True)
x_hat = (x - mean) / torch.sqrt(var + 1e-5)

layer_norm = nn.LayerNorm(3)
official = layer_norm(x)

print("manual normalized:")
print(x_hat)
print("nn.LayerNorm output:")
print(official)
```

对应独立代码文件：`../code/07_layer_norm.py`

## 6. 看代码时重点关注什么

- `dim=-1` 表示沿最后一个维度做归一化。
- `LayerNorm` 是对每个样本内部做，不是对整个 batch 一起做。
