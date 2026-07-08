import torch

# 模拟 QLoRA NF4 查表反量化
# NF4 在 [-1.0, 1.0] 的非均匀量化格点（针对标准正态分布优化）
nf4_map = torch.tensor([
    -1.0, -0.6961, -0.5255, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
    0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7229, 1.0
])

def dequantize_nf4(quant_indices, scale):
    """
    quant_indices: 4-bit 整数索引 (0-15)
    scale: 缩放因子 (FP16/FP32 浮点)
    """
    # 映射回浮点数并缩放
    return nf4_map[quant_indices] * scale

# 模拟加载了 4-bit 权重索引，以及它的块缩放系数 scale = 2.5
quant_weights = torch.tensor([1, 7, 15, 12], dtype=torch.long)
scale = 2.5

dequant_weights = dequantize_nf4(quant_weights, scale)
print("Quantized Indices (4-bit representation):", quant_weights.tolist())
print("Dequantized Values (FP32 precision approximation):")
print(dequant_weights.numpy())
