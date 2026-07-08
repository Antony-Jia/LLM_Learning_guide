import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# 词表：[PAD, MASK, 我, 喜欢, 学习, 音乐, 编程]
vocab = ["PAD", "MASK", "我", "喜欢", "学习", "音乐", "编程"]
vocab_size = len(vocab)
d_model = 8

# 输入句子: "我 [MASK] 学习 编程" -> ID: [2, 1, 4, 6]
x_ids = torch.tensor([[2, 1, 4, 6]])
# 真实被 Mask 的词是 "喜欢" (ID: 3)
target = torch.tensor([3])

# 简单 Embedding 层
embed = nn.Embedding(vocab_size, d_model)
# 模拟单层双向 Transformer Encoder Layer
encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=2, dim_feedforward=16, batch_first=True)
mlm_head = nn.Linear(d_model, vocab_size)

# Forward pass
x_embed = embed(x_ids)
# 没有任何 mask，双向注意力
h = encoder_layer(x_embed)

# 提取被 MASK 位置（索引 1）的表征计算 Logits
mask_logits = mlm_head(h[0, 1]) 
probs = F.softmax(mask_logits, dim=-1)

print("Mask logits:", mask_logits.detach().numpy())
print("Predict Probabilities:")
for word, prob in zip(vocab, probs.detach().numpy()):
    print(f"  {word}: {prob:.4f}")
