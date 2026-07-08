# 模拟思维树搜索中的 DFS 剪枝回溯过程
class ThoughtNode:
    def __init__(self, thought, score_level):
        self.thought = thought
        self.score_level = score_level  # "Sure", "Maybe", "Impossible"
        self.children = []

def search_thought_tree(node, path=[]):
    current_path = path + [node.thought]
    print(f"Checking Path: {' -> '.join(current_path)} (Score: {node.score_level})")
    
    if node.score_level == "Impossible":
        print("  [X] Impossible! Pruning this branch and backtracking.")
        return None
        
    if node.score_level == "Sure":
        print("  [*] Sure! Solution Found!")
        return current_path
        
    # Maybe 状态，继续搜索子节点
    for child in node.children:
        res = search_thought_tree(child, current_path)
        if res: return res
    return None

# 构建一棵 24 点游戏的推演树 (数字 4, 9, 10, 13)
root = ThoughtNode("Start", "Maybe")
b1 = ThoughtNode("13 * 9 = 117", "Impossible") # 分支 1
b2 = ThoughtNode("13 - 9 = 4", "Maybe")      # 分支 2
b2_1 = ThoughtNode("4 + 10 = 14", "Maybe")
b2_1_1 = ThoughtNode("14 + 10 = 24", "Sure")   # 找到答案

root.children = [b1, b2]
b2.children = [b2_1]
b2_1.children = [b2_1_1]

# 执行深度优先搜索
solution = search_thought_tree(root)
print("\nFinal Solution:", solution)
