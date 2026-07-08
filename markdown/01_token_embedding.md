# 01 Token Embedding

## 1. 这个模块在做什么

`Token Embedding` 的任务是把离散的 token id 映射成连续向量。

例如：

- `你好 -> 15`
- `世界 -> 29`

模型不能直接理解 `15` 和 `29` 这样的整数，它需要把它们变成向量，例如：

- `15 -> [0.2, -0.1, 0.8, 0.5]`
- `29 -> [0.7, 0.3, -0.4, 0.1]`

## 2. 所需数学知识

| 数学知识 | 用途 |
| --- | --- |
| 向量 | 一个 token 最终会变成一个向量 |
| 矩阵 | 全部 token 的 embedding 可以看成一个大矩阵 |
| 查表思想 | token id 本质上是在 embedding 矩阵中“取一行” |

## 3. 核心公式

设：

- 词表大小为 `V`
- 向量维度为 `d`
- embedding 矩阵为 `E ∈ R^(V x d)`

当输入 token id 为 `i` 时：

`embedding(i) = E[i]`

这不是复杂的乘法，本质上就是取矩阵的第 `i` 行。

## 4. 小例子

假设：

```text
E =
[
  [0.1, 0.2, 0.3],
  [0.4, 0.5, 0.6],
  [0.7, 0.8, 0.9]
]
```

如果 token id 是 `2`，那么输出就是：

```text
[0.7, 0.8, 0.9]
```

## 5. PyTorch 实现

```python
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
```

对应独立代码文件：`../code/01_token_embedding.py`

## 6. 看代码时重点关注什么

- `nn.Embedding(vocab_size, embed_dim)` 就是在创建一个 `V x d` 的参数矩阵。
- 输入是一串整数 id。
- 输出是一个二维张量：`序列长度 x 向量维度`。
