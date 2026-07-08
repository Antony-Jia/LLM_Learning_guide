import torch
import math

# 演示二维向量的 RoPE 旋转
x_2d = torch.tensor([1.0, 0.0]) # 二维特征向量
pos = 2                          # 位置为 2
theta = math.pi / 6              # 基础角度 30 度 (pi/6)

# 1. 计算总旋转角度
angle = pos * theta              # 60 度 (pi/3)
cos_val = math.cos(angle)
sin_val = math.sin(angle)

# 2. 构造旋转矩阵进行运算
# [cos, -sin]
# [sin,  cos]
x_rot_0 = x_2d[0] * cos_val - x_2d[1] * sin_val
x_rot_1 = x_2d[0] * sin_val + x_2d[1] * cos_val

print("Original 2D Vector: ", x_2d.numpy())
print("Rotated (RoPE) Vector:", [round(x_rot_0.item(), 4), round(x_rot_1.item(), 4)])
print("Expected Theoretical:", [round(math.cos(math.pi/3), 4), round(math.sin(math.pi/3), 4)])
