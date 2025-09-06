import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.ToTensor()

train_data = datasets.MNIST(root="data", train = True, transform=transform)
test_data = datasets.MNIST(root="data", train = False, transform=transform)

train_loader = DataLoader(train_data, batch_size = 64, shuffle = True)
test_loader = DataLoader(test_data, batch_size= 1000, shuffle=False)

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28*28, 128),
    nn.ReLU(),
    nn.Linear(128,64),
    nn.ReLU(),
    nn.Linear(64,10)
)

print(model)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr= 0.001)

epochs = 5
device = "cpu"
model.to(device)

for epoch in range(1, epochs+1):
    model.train()
    running_loss = 0

    for X, y in train_loader:
        X = X.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        logits = model(X)
        loss= criterion(logits, y)

        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    avg_loss = running_loss/len(train_loader)
    print(f"Epoch {epoch} | Train Loss: {avg_loss:.4f}")

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():        
        for X, y in test_loader:
            X = X.to(device)
            y = y.to(device)
            logits = model(X)
            preds = logits.argmax(dim=1)  
            correct += (preds == y).sum().item()
            total   += y.size(0)

    acc = 100.0 * correct / total
    print(f"Test accuracy: {acc:.2f}%")

