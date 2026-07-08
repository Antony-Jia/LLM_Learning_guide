# ROUGE-L LCS 相似度过滤机制演示
def calc_lcs(x, y):
    m, n = len(x), len(y)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if x[i-1] == y[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    return dp[m][n]

def check_duplicate(new_inst, pool, threshold=0.7):
    for old_inst in pool:
        lcs_len = calc_lcs(new_inst, old_inst)
        precision = lcs_len / len(new_inst)
        recall = lcs_len / len(old_inst)
        if precision + recall == 0: continue
        # F1 style ROUGE-L
        rouge_l = (2 * precision * recall) / (precision + recall)
        if rouge_l > threshold:
            return True, rouge_l
    return False, 0.0

pool = ["写一封感谢信", "帮我修改一下代码错误", "提供一个减肥的计划"]
new_1 = "给领导写一封感谢信"
new_2 = "写一篇关于量子力学的作文"

dup_1, score_1 = check_duplicate(new_1, pool)
dup_2, score_2 = check_duplicate(new_2, pool)

print(f"Candidate: '{new_1}' -> Duplicate? {dup_1} (Score: {score_1:.3f})")
print(f"Candidate: '{new_2}' -> Duplicate? {dup_2} (Score: {score_2:.3f})")
