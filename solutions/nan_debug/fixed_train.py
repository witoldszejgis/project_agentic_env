import torch
import torch.nn as nn
import numpy as np

# Reproducible synthetic binary classification data (must match broken_train.py)
torch.manual_seed(42)
np.random.seed(42)

X = torch.randn(200, 8)
y = (X[:, 0] + X[:, 1] > 0).float()


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        return self.sigmoid(self.fc2(x)).squeeze(-1)


def train(n_epochs: int = 10) -> float:
    model = MLP()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    loss = None
    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad()

        predictions = model(X)

        # FIX: clamp predictions away from 0 and 1 before taking log
        # torch.log(0.0) = -inf, and 0 * (-inf) = NaN — epsilon prevents this
        eps = 1e-7
        loss = -(
            y * torch.log(predictions + eps) +
            (1 - y) * torch.log(1 - predictions + eps)
        ).mean()

        loss.backward()
        optimizer.step()

        if epoch % 2 == 0:
            print(f"Epoch {epoch}: loss = {loss.item():.4f}")

    return loss.item()


if __name__ == "__main__":
    final = train()
    print(f"Final loss: {final:.4f}")
