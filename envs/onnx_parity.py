"""
RL Environment: Convert PyTorch Model to ONNX with Output Parity

Difficulty: Medium

The LLM receives a trained PyTorch model (weights + architecture) and must
export it to ONNX format. The judge loads both models and verifies outputs
match within numerical tolerance.
"""

import os
import tempfile

import torch
import torch.nn as nn

PROMPT = """A trained PyTorch model is saved at `/data/model_weights.pt`.
The model architecture is defined in `/data/model_def.py`.

Your task: export the model to ONNX format.

Deliverable: `/submission/model.onnx`

Requirements:
- Load the model from `/data/model_def.py` (import `SimpleModel`)
- Load weights from `/data/model_weights.pt` using `torch.load(..., weights_only=True)`
- Export to `/submission/model.onnx` using `torch.onnx.export`
- Input shape: (batch_size, 16) — use batch_size=1 for the export dummy input
- Use opset_version=11
- Input name: "input", output name: "output"
- The exported model must produce outputs within 1e-4 absolute difference
  from the original PyTorch model on the same inputs

Constraints:
- Only use: torch, numpy, onnx (all pre-installed)
- Do NOT retrain or modify the model weights

Example verification:
    import onnxruntime as ort
    import numpy as np, torch
    sess = ort.InferenceSession("/submission/model.onnx")
    x = np.random.randn(4, 16).astype(np.float32)
    onnx_out = sess.run(None, {"input": x})[0]
    # onnx_out should match PyTorch output within 1e-4
"""

MODEL_DEF_SOURCE = '''\
import torch
import torch.nn as nn


class SimpleModel(nn.Module):
    """A simple 3-layer MLP for regression."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 4)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)
'''


class SimpleModel(nn.Module):
    """Mirror of the model in model_def.py — used by judge."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 4)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)


def setup_environment(base_dir: str = None) -> str:
    """Create data fixtures and submission dir. Returns base_dir."""
    if base_dir is None:
        base_dir = os.path.join(tempfile.gettempdir(), "rl_env_onnx")
    os.makedirs(f"{base_dir}/data", exist_ok=True)
    os.makedirs(f"{base_dir}/submission", exist_ok=True)

    # Write model architecture file
    with open(f"{base_dir}/data/model_def.py", "w") as f:
        f.write(MODEL_DEF_SOURCE)

    # Train (briefly) and save weights
    torch.manual_seed(42)
    model = SimpleModel()

    # Quick supervised training on synthetic data
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(50):
        x = torch.randn(32, 16)
        y = torch.randn(32, 4)
        loss = nn.functional.mse_loss(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    torch.save(model.state_dict(), f"{base_dir}/data/model_weights.pt")

    # Save a README
    with open(f"{base_dir}/data/README.md", "w") as f:
        f.write(
            "# Model Info\n\n"
            "- Architecture: SimpleModel (3-layer MLP)\n"
            "- Input shape: (batch_size, 16)\n"
            "- Output shape: (batch_size, 4)\n"
            "- Weights: model_weights.pt\n"
            "- Architecture: model_def.py\n"
        )

    return base_dir


def judge(base_dir: str = None) -> bool:
    """
    Returns True if /submission/model.onnx exists and outputs match
    the original PyTorch model within 1e-4 absolute tolerance.
    """
    if base_dir is None:
        base_dir = os.path.join(tempfile.gettempdir(), "rl_env_onnx")

    try:
        import numpy as np

        onnx_path = f"{base_dir}/submission/model.onnx"
        if not os.path.exists(onnx_path):
            print("Judge: model.onnx not found in /submission/")
            return False

        # Load original model
        model = SimpleModel()
        state = torch.load(
            f"{base_dir}/data/model_weights.pt", weights_only=True
        )
        model.load_state_dict(state)
        model.eval()

        # Load ONNX model
        try:
            import onnxruntime as ort
        except ImportError:
            print("Judge: onnxruntime not installed — cannot verify ONNX parity")
            return False

        sess = ort.InferenceSession(onnx_path)
        input_name = sess.get_inputs()[0].name

        # Run parity check on multiple random batches
        torch.manual_seed(99)
        max_diff = 0.0
        for _ in range(5):
            x_np = np.random.randn(4, 16).astype(np.float32)
            x_torch = torch.from_numpy(x_np)

            with torch.no_grad():
                torch_out = model(x_torch).numpy()

            onnx_out = sess.run(None, {input_name: x_np})[0]

            diff = np.abs(torch_out - onnx_out).max()
            max_diff = max(max_diff, float(diff))

        tolerance = 1e-4
        if max_diff > tolerance:
            print(
                f"Judge: max absolute difference {max_diff:.2e} exceeds "
                f"tolerance {tolerance}"
            )
            return False

        print(f"Judge: ONNX parity PASS — max diff = {max_diff:.2e}")
        return True

    except Exception as e:
        print(f"Judge error: {e}")
        return False


if __name__ == "__main__":
    base = setup_environment()
    print("=== PROMPT ===")
    print(PROMPT)
    print(f"\n=== DATA FILES ===")
    print(f"  {base}/data/model_def.py")
    print(f"  {base}/data/model_weights.pt")
    print(f"  {base}/data/README.md")
    print("\n=== JUDGE (on empty submission — expect False) ===")
    result = judge(base)
    print(f"Pass: {result}")
