import numpy as np

# 预设 Kaplan 公式常数
N_c = 8.8e13
alpha_N = 0.076

def compute_kaplan_loss(N):
    """
    N: 模型非嵌入参数量 (number of non-embedding parameters)
    """
    return (N_c / N) ** alpha_N

# 测试不同参数量下的预测 Loss
sizes = [1e6, 1e7, 1e8, 1e9, 1e10] # 1M 到 10B
print("Kaplan et al. Scaling Law Predictions:")
for s in sizes:
    loss = compute_kaplan_loss(s)
    print(f"  Model Size: {s/1e6:7.1f}M params -> Predicted Test Loss: {loss:.4f}")
