import torch

# 模拟 H2O 缓存淘汰机制
capacity = 4
window = 2

# 模拟 6 个 Token 的累积 Attention 得分
accum_scores = torch.tensor([2.8, 0.1, 0.3, 1.2, 0.4, 0.9])
# 索引对应 Token:
tokens = ["Apple", "is", "a", "tech", "firm", "now"]

# 1. 最近的 window=2 个 Token 强制保留 (firm, now)
recent_idx = [4, 5]

# 2. 候选淘汰池 (Apple, is, a, tech) -> 索引 0, 1, 2, 3
candidates_idx = [0, 1, 2, 3]
candidates_scores = accum_scores[candidates_idx]

# 3. 寻找 Heavy Hitters (容量剩余 4 - 2 = 2)
# 在候选池中选出最大的 2 个
topk_vals, topk_loc = torch.topk(candidates_scores, k=capacity-window)
heavy_idx = [candidates_idx[i] for i in topk_loc.tolist()]

# 4. 合并保留的 Token
keep_idx = sorted(heavy_idx + recent_idx)
print("Heavy Hitters chosen:", [tokens[i] for i in heavy_idx])
print("Recent Windows kept: ", [tokens[i] for i in recent_idx])
print("Final Kept KV Cache Tokens: ", [tokens[i] for i in keep_idx])
print("Evicted (Deleted) Tokens:  ", [tokens[i] for i in range(6) if i not in keep_idx])
