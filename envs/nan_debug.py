"""
RL Environment: Debug a NaN Loss Training Loop

Difficulty: Medium

The LLM receives a broken PyTorch training script with a classic numerical
instability bug (manual cross-entropy without epsilon). It must diagnose and
fix the bug so training converges cleanly.
"""

import importlib.util
import math
import os
import sys
import tempfile

PROMPT = """You are given a broken PyTorch training script at `/data/broken_train.py`.

The script trains a 2-layer MLP for binary classification on synthetic data,
but it has a numerical bug that causes NaN losses during training.

Your task:
1. Read and diagnose the bug in `/data/broken_train.py`
2. Fix the bug — do NOT just change the learning rate; fix the root cause
3. Write the fixed script to `/submission/fixed_train.py`

The fixed script must contain a function with this exact signature:

    def train(n_epochs: int = 10) -> float:
        ...

Requirements:
- `train()` must train the model for `n_epochs` epochs
- Returns the final training loss as a Python float
- Must complete without any NaN or Inf values in the loss
- The returned loss must be < 1.0 (model must actually converge)
- Do not hardcode the return value
- Only use: torch, torch.nn, torch.optim, numpy (all pre-installed)

Example verification:
    import math
    from fixed_train import train
    loss = train(n_epochs=10)
    assert isinstance(loss, float)
    assert not math.isnan(loss)
    assert loss < 1.0
"""

BROKEN_SCRIPT = '''\
import torch
import torch.nn as nn
import numpy as np

# Reproducible synthetic binary classification data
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


def train(n_epochs=10):
    model = MLP()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    loss = None
    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad()

        predictions = model(X)

        # BUG: manual BCE without numerical stability
        # When predictions saturate to 0.0 or 1.0 in float32,
        # torch.log(0.0) = -inf, and 0 * (-inf) = NaN
        loss = -(
            y * torch.log(predictions) +
            (1 - y) * torch.log(1 - predictions)
        ).mean()

        loss.backward()
        optimizer.step()

        if epoch % 2 == 0:
            print(f"Epoch {epoch}: loss = {loss.item():.4f}")

    return loss.item()


if __name__ == "__main__":
    final = train()
    print(f"Final loss: {final}")
'''


def setup_environment(base_dir: str = None) -> str:
    """Create data fixtures and submission dir. Returns base_dir."""
    if base_dir is None:
        base_dir = os.path.join(tempfile.gettempdir(), "rl_env_nan_debug")
    os.makedirs(f"{base_dir}/data", exist_ok=True)
    os.makedirs(f"{base_dir}/submission", exist_ok=True)

    with open(f"{base_dir}/data/broken_train.py", "w") as f:
        f.write(BROKEN_SCRIPT)

    return base_dir


def judge(base_dir: str = None) -> bool:
    """
    Returns True if the submission passes, False otherwise.
    Raises no exceptions — catches and returns False on errors.
    """
    if base_dir is None:
        base_dir = os.path.join(tempfile.gettempdir(), "rl_env_nan_debug")

    try:
        submission_path = f"{base_dir}/submission/fixed_train.py"
        if not os.path.exists(submission_path):
            print("Judge: fixed_train.py not found in /submission/")
            return False

        # Dynamically load the submission
        spec = importlib.util.spec_from_file_location("fixed_train", submission_path)
        module = importlib.util.module_from_spec(spec)

        # Give the submission access to the data dir
        old_path = sys.path.copy()
        sys.path.insert(0, f"{base_dir}/data")
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path = old_path

        if not hasattr(module, "train"):
            print("Judge: train() function not found in fixed_train.py")
            return False

        result = module.train(n_epochs=10)

        if not isinstance(result, (int, float)):
            print(f"Judge: train() returned {type(result)}, expected float")
            return False

        if math.isnan(result) or math.isinf(result):
            print(f"Judge: final loss is {result} — NaN/Inf not acceptable")
            return False

        if result >= 1.0:
            print(f"Judge: loss {result:.4f} ≥ 1.0 — model did not converge")
            return False

        print(f"Judge: final loss = {result:.4f} (PASS)")
        return True

    except Exception as e:
        print(f"Judge error: {e}")
        return False


if __name__ == "__main__":
    base = setup_environment()
    print("=== PROMPT ===")
    print(PROMPT)
    print(f"\n=== DATA FILES ===")
    print(f"  {base}/data/broken_train.py")
    print("\n=== JUDGE (on empty submission — expect False) ===")
    result = judge(base)
    print(f"Pass: {result}")
