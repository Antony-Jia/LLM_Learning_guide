import torch
import torch.nn as nn

torch.manual_seed(0)

model = nn.Linear(4, 2)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
criterion = nn.CrossEntropyLoss()

x = torch.randn(3, 4)
target = torch.tensor([0, 1, 0])

logits = model(x)
loss = criterion(logits, target)

optimizer.zero_grad()
loss.backward()
optimizer.step()

print("loss:", loss.item())
for name, param in model.named_parameters():
    print(name, "grad:")
    print(param.grad)
