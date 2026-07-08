# 模拟推理扩展中的多数投票 (Majority Vote) 验证机制
import collections

# 模拟 5 个独立采样出的推理思维链路及最终预测值
# Verifier 给出可信度打分
sampled_predictions = [
    {"ans": "12", "score": 0.95}, # Path 1
    {"ans": "12", "score": 0.88}, # Path 2
    {"ans": "14", "score": 0.92}, # Path 3
    {"ans": "12", "score": 0.90}, # Path 4
    {"ans": "15", "score": 0.10}  # Path 5 (低可信度)
]

# 按得分加权进行投票统计
votes = collections.defaultdict(float)
for path in sampled_predictions:
    votes[path["ans"]] += path["score"]

# 选出最高票
best_ans = max(votes, key=votes.get)
print("Weighted Vote results:")
for ans, weight in votes.items():
    print(f"  Answer: {ans} -> Cumulative confidence weight: {weight:.2f}")
print(f"\nChosen Answer: {best_ans}")
