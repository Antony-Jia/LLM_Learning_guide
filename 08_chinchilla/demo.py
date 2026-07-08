# 根据 Chinchilla 扩展定律求解最优分配
# 核心常数来源于 Hoffmann 等人的论文

A = 406.4
B = 410.7
alpha = 0.34
beta = 0.37

def get_optimal_N_D(C):
    """
    给定计算量 C (FLOPs)
    返回最优参数量 N (单位: 1) 和最优 Token 数 D (单位: 1)
    """
    # 计算指数
    a = beta / (alpha + beta)
    b = alpha / (alpha + beta)
    
    # 比例系数求解
    coeff_N = ((beta * A) / (alpha * B)) ** (1 / (alpha + beta))
    
    N_opt = coeff_N * ((C / 6) ** a)
    D_opt = (1 / coeff_N) * ((C / 6) ** b)
    
    return N_opt, D_opt

# 测试 GPT-3 模型计算预算下，Chinchilla 指导的最佳配置
# GPT-3 175B 计算量约 3.14e23 FLOPs
C_gpt3 = 3.14e23
N_opt, D_opt = get_optimal_N_D(C_gpt3)

print(f"For Compute Budget C = {C_gpt3:.2e} FLOPs:")
print(f"  GPT-3 Actual config:  N = 175.0B,  D = 300B Tokens")
print(f"  Chinchilla Optimal:  N = {N_opt/1e9:5.1f}B,  D = {D_opt/1e9:5.1f}B Tokens")
# 可以看出 GPT-3 显著低估了所需训练的数据量，属于 "Under-trained" 模型
