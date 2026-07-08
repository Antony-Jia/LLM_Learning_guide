# 05 Feed Forward Network

## 1. 这个模块在做什么

Attention 负责“看别人”，`Feed Forward Network` 负责“自己再加工一下”。它对每个位置单独做同样的两层线性变换和非线性激活。

## 2. 所需数学知识

| 数学知识 | 用途 |
| --- | --- |
| 线性变换 | `xW + b` |
| 激活函数 | 提供非线性表达能力 |
| 矩阵乘法 | 批量处理多个 token |

## 3. 核心公式

`FFN(x) = W_2 * GELU(W_1x + b_1) + b_2`

也常写成：

`FFN(x) = Linear_2(Activation(Linear_1(x)))`

## 4. 小例子

如果输入向量维度是 `4`，中间隐层维度是 `8`：

- 第一层把 `4 -> 8`
- 激活后再把 `8 -> 4`

这样做的目的是让模型先“展开思考”，再“压回去”。

## 5. PyTorch 实现

```python
import torch
import torch.nn as nn

torch.manual_seed(0)

seq_len = 3
d_model = 4
d_ff = 8

ffn = nn.Sequential(
    nn.Linear(d_model, d_ff),
    nn.GELU(),
    nn.Linear(d_ff, d_model),
)

X = torch.randn(seq_len, d_model)
output = ffn(X)

print("input shape:", X.shape)
print("output shape:", output.shape)
print(output)
```

对应独立代码文件：`../code/05_feed_forward.py`

## 6. 看代码时重点关注什么

- 每个 token 独立经过同一个前馈网络。
- `GELU` 是常见激活函数。
- 输入输出维度通常一样，方便和残差连接配合。
