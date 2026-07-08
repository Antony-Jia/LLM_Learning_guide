# 08 Softmax + Cross Entropy

## 1. 这个模块在做什么

模型输出一组分数，但这些分数不是概率。`Softmax` 先把分数变成概率分布，`Cross Entropy` 再衡量预测和真实答案之间差多少。

## 2. 所需数学知识

| 数学知识 | 用途 |
| --- | --- |
| 指数函数 | 把分数转成正数并拉开差距 |
| 概率分布 | softmax 后所有类别概率和为 1 |
| 对数 | 交叉熵里用 `log` 惩罚错误预测 |
| 期望思想 | 从整体上衡量分布差异 |

## 3. 核心公式

softmax：

`p_i = exp(z_i) / sum_j exp(z_j)`

单样本交叉熵：

`L = -sum_i y_i log(p_i)`

如果真实标签是 one-hot，那么就变成：

`L = -log(p_target)`

## 4. 小例子

假设 logits 为：

```text
[2.0, 1.0, 0.1]
```

softmax 后大约是：

```text
[0.659, 0.242, 0.099]
```

如果真实类别是第 1 类，那么损失就是：

`-log(0.659)`

预测越接近真实类别，损失越小。

## 5. PyTorch 实现

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([[2.0, 1.0, 0.1]])
target = torch.tensor([0])

probs = torch.softmax(logits, dim=-1)
loss = F.cross_entropy(logits, target)

print("probabilities:")
print(probs)
print("cross entropy loss:", loss.item())
```

对应独立代码文件：`../code/08_softmax_cross_entropy.py`

## 6. 看代码时重点关注什么

- 实际训练时通常直接把 `logits` 传给 `cross_entropy`。
- 不需要手动先做 softmax 再算交叉熵，因为 PyTorch 内部已经做了更稳定的实现。
