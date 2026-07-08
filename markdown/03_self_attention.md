# 03 Self-Attention

## 1. 这个模块在做什么

`Self-Attention` 让每个 token 去看序列里的其他 token，然后决定“我该关注谁、关注多少”。

## 2. 所需数学知识

| 数学知识 | 用途 |
| --- | --- |
| 点积 | 衡量两个向量的相似程度 |
| 矩阵乘法 | 一次性算出所有 token 两两之间的关系 |
| Softmax | 把分数变成权重 |
| 缩放 | 防止点积过大导致梯度不稳定 |

## 3. 核心公式

先线性映射得到：

`Q = XW_Q`

`K = XW_K`

`V = XW_V`

注意力分数：

`Score = QK^T / sqrt(d_k)`

注意力权重：

`A = softmax(Score)`

输出：

`Output = AV`

## 4. 小例子

假设某个 token 对另外两个 token 的打分是：

```text
[2.0, 1.0]
```

经过 softmax 后大约变成：

```text
[0.73, 0.27]
```

意思是它更关注第一个 token。

## 5. PyTorch 实现

```python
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
```

对应独立代码文件：`../code/03_self_attention.py`

## 6. 看代码时重点关注什么

- `Q @ K.T` 是“谁和谁相关”。
- `softmax` 把每一行变成权重分布。
- `weights @ V` 是按权重对信息做加权汇总。
