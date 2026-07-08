# 02 Positional Encoding

## 1. 这个模块在做什么

Attention 本身不关心顺序，所以需要显式告诉模型“第几个 token 在哪里”。`Positional Encoding` 就是给每个位置加一个位置向量。

## 2. 所需数学知识

| 数学知识 | 用途 |
| --- | --- |
| 三角函数 | 用 `sin` 和 `cos` 编码位置 |
| 向量加法 | 把位置向量加到 token embedding 上 |
| 幂和比例缩放 | 控制不同维度的变化频率 |

## 3. 核心公式

对位置 `pos` 和维度 `i`：

`PE(pos, 2i) = sin(pos / 10000^(2i / d_model))`

`PE(pos, 2i + 1) = cos(pos / 10000^(2i / d_model))`

最终输入：

`x_with_pos = x + PE`

## 4. 小例子

设 `d_model = 4`，位置 `pos = 0`：

- `sin(0) = 0`
- `cos(0) = 1`

所以第 0 个位置的编码一定以 `[0, 1, 0, 1, ...]` 这种结构开头。

这意味着：

- 不同位置会得到不同向量
- 相近位置的编码也会保留一定连续性

## 5. PyTorch 实现

```python
import torch

def positional_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    position = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32)
        * (-torch.log(torch.tensor(10000.0)) / d_model)
    )
    pe = torch.zeros(seq_len, d_model)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe

seq_len = 4
d_model = 6
token_embeddings = torch.randn(seq_len, d_model)
pe = positional_encoding(seq_len, d_model)
output = token_embeddings + pe

print("positional encoding:")
print(pe)
print("output shape:", output.shape)
```

对应独立代码文件：`../code/02_positional_encoding.py`

## 6. 看代码时重点关注什么

- `position` 表示每个 token 的位置编号。
- `div_term` 控制不同维度的频率。
- 最终不是替换 embedding，而是直接相加。
