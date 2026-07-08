# 04 Multi-Head Attention

## 1. 这个模块在做什么

单头注意力只是在一个表示空间里看关系。`Multi-Head Attention` 会把向量拆成多个头，让每个头从不同角度理解序列关系。

## 2. 所需数学知识

| 数学知识 | 用途 |
| --- | --- |
| 张量 reshape | 把一个大向量拆成多个 head |
| 分块矩阵思想 | 每个 head 使用一组独立投影 |
| 矩阵乘法 | 每个 head 单独做 attention |
| 拼接 | 最后把多个 head 的输出合并 |

## 3. 核心公式

第 `h` 个头：

`head_h = Attention(Q_h, K_h, V_h)`

拼接多个头：

`MultiHead(Q, K, V) = Concat(head_1, ..., head_H)W_O`

## 4. 小例子

如果：

- `d_model = 8`
- `num_heads = 2`

那么每个头的维度就是：

`head_dim = 8 / 2 = 4`

可以理解成：

- 第一个头看语法关系
- 第二个头看语义关系

这里只是直觉，不是硬规则。

## 5. PyTorch 实现

```python
import math
import torch

torch.manual_seed(0)

batch_size = 1
seq_len = 3
d_model = 8
num_heads = 2
head_dim = d_model // num_heads

X = torch.randn(batch_size, seq_len, d_model)
W_q = torch.randn(d_model, d_model)
W_k = torch.randn(d_model, d_model)
W_v = torch.randn(d_model, d_model)
W_o = torch.randn(d_model, d_model)

Q = X @ W_q
K = X @ W_k
V = X @ W_v

Q = Q.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
K = K.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
V = V.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)

scores = Q @ K.transpose(-2, -1) / math.sqrt(head_dim)
weights = torch.softmax(scores, dim=-1)
heads = weights @ V

concat = heads.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
output = concat @ W_o

print("weights shape:", weights.shape)
print("concat shape:", concat.shape)
print("output shape:", output.shape)
```

对应独立代码文件：`../code/04_multi_head_attention.py`

## 6. 看代码时重点关注什么

- `view(...).transpose(...)` 是拆头的关键。
- 每个 head 单独做一次 attention。
- 最后再把多个 head 拼回来。
