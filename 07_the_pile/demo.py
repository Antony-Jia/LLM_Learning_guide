# 模拟 Pile 里的加权随机数据流采样
import torch
from torch.utils.data import Sampler

class WeightedDatasetSampler(Sampler):
    def __init__(self, data_sources, weights, num_samples):
        self.data_sources = data_sources
        self.weights = torch.DoubleTensor(weights)
        self.num_samples = num_samples
        
    def __iter__(self):
        # 按照权重概率生成采样数据源索引
        sampled_indices = torch.multinomial(self.weights, self.num_samples, replacement=True)
        return iter(sampled_indices.tolist())

# 三个数据源：0: Wikipedia, 1: GitHub, 2: Academic Papers
sources = ["Wikipedia", "GitHub", "Academic Papers"]
weights = [0.2, 0.6, 0.2] # 提高 GitHub 的采样概率

sampler = WeightedDatasetSampler(sources, weights, num_samples=10)
print("Sampled Stream of Data Sources:")
for idx, source_idx in enumerate(sampler):
    print(f"  Step {idx+1}: Loading batch from -> {sources[source_idx]}")
