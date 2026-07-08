import torch

# 模拟投机解码接受校验步骤
torch.manual_seed(10)

# 小模型概率
p_x = torch.tensor([0.7])
# 大模型概率
q_x = torch.tensor([0.5])

def check_acceptance(p, q):
    ratio = q / p
    r = torch.rand(1)
    accept = r.item() <= min(1.0, ratio.item())
    return accept, r.item()

accepted, r_val = check_acceptance(p_x, q_x)
print(f"Draft Prob p(x) = {p_x.item():.2f}")
print(f"Target Prob q(x) = {q_x.item():.2f}")
print(f"Uniform Random r = {r_val:.4f}")
print(f"Ratio q(x)/p(x)  = {q_x.item()/p_x.item():.4f}")
print(f"Result -> Accepted? {accepted}")
