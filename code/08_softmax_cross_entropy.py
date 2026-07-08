import torch
import torch.nn.functional as F

logits = torch.tensor([[2.0, 1.0, 0.1]])
target = torch.tensor([0])

probs = torch.softmax(logits, dim=-1)
loss = F.cross_entropy(logits, target)

print("probabilities:")
print(probs)
print("cross entropy loss:", loss.item())
