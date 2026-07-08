# 模拟 PagedAttention 虚拟地址块映射查找逻辑
import numpy as np

block_size = 4  # 每个 Block 存储 4 个 Token 的 KV Cache
# 模拟物理显存库 (2D Matrix: block_num x block_size x dim)
physical_memory_K = np.random.randn(8, block_size, 2) 

# 块表配置：逻辑块 -> 物理块号
block_table = {
    0: 5,  # 逻辑第 0 个块存在物理第 5 号块中
    1: 2   # 逻辑第 1 个块存在物理第 2 号块中
}

def retrieve_paged_key(token_idx):
    # 1. 换算逻辑块及偏移
    logical_block = token_idx // block_size
    offset = token_idx % block_size
    
    # 2. 查表物理块号
    physical_block_num = block_table[logical_block]
    
    # 3. 提取特征
    key_vector = physical_memory_K[physical_block_num, offset]
    return physical_block_num, offset, key_vector

# 读取序列中第 6 个 Token 的 Key 向量 (逻辑块 1, 偏移 2)
p_num, offset, val = retrieve_paged_key(5)
print(f"Token 5 -> mapped to Physical Block {p_num}, Offset {offset}")
print("Extracted Key vector:", val)
