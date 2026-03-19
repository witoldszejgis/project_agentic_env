"""
RL Environment: Class-Imbalance Data Loader with Weighted Sampling

Difficulty: Medium

The LLM receives a highly imbalanced CSV dataset (9:1 class ratio) and must
write a PyTorch DataLoader that produces approximately balanced batches via
weighted random sampling.
"""

import os
import tempfile

import numpy as np
import pandas as pd

PROMPT = """You have an imbalanced binary classification dataset at `/data/train.csv`.

The dataset has ~900 class-0 samples and ~100 class-1 samples (9:1 ratio).
Without correction, a naive DataLoader would produce highly imbalanced batches.

Your task: write a DataLoader that produces **approximately balanced batches**.

Deliverable: `/submission/dataloader.py`

The file must contain a function with this exact signature:

    def get_dataloader(csv_path: str, batch_size: int = 32) -> torch.utils.data.DataLoader:
        ...

Requirements:
- Reads the CSV at `csv_path` (columns: feature_0 … feature_9, label)
- Returns a DataLoader that:
  - Produces batches where class-1 appears 30%–70% of the time per batch
  - Uses PyTorch's DataLoader with replacement sampling (for weighted balance)
  - Each batch yields (features_tensor, labels_tensor)
    - features_tensor: shape (batch_size, 10), dtype torch.float32
    - labels_tensor: shape (batch_size,), dtype torch.long
- The approach must work for any CSV with a 'label' column (0/1)

Constraints:
- Only use: torch, pandas, numpy (all pre-installed)
- Do not hardcode class counts; compute them from the data

Example usage:
    from dataloader import get_dataloader
    loader = get_dataloader('/data/train.csv', batch_size=32)
    for features, labels in loader:
        assert features.shape == (32, 10)
        assert labels.shape == (32,)
        break
"""


def setup_environment(base_dir: str = None) -> str:
    """Create data fixtures and submission dir. Returns base_dir."""
    if base_dir is None:
        base_dir = os.path.join(tempfile.gettempdir(), "rl_env_dataloader")
    os.makedirs(f"{base_dir}/data", exist_ok=True)
    os.makedirs(f"{base_dir}/submission", exist_ok=True)

    rng = np.random.RandomState(42)

    # 900 class-0, 100 class-1
    n_majority = 900
    n_minority = 100
    n_features = 10

    X0 = rng.randn(n_majority, n_features)
    X1 = rng.randn(n_minority, n_features) + 2.0  # slight separation

    X = np.vstack([X0, X1])
    y = np.array([0] * n_majority + [1] * n_minority)

    # Shuffle
    idx = rng.permutation(len(y))
    X, y = X[idx], y[idx]

    # Build DataFrame
    cols = [f"feature_{i}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=cols)
    df["label"] = y

    df.to_csv(f"{base_dir}/data/train.csv", index=False)

    with open(f"{base_dir}/data/README.md", "w") as f:
        f.write(
            "# Dataset Info\n\n"
            f"- Samples: {len(df)}\n"
            f"- Class 0: {n_majority} ({n_majority/len(df)*100:.0f}%)\n"
            f"- Class 1: {n_minority} ({n_minority/len(df)*100:.0f}%)\n"
            f"- Features: {n_features} numeric columns (feature_0 … feature_9)\n"
            "- Label column: 'label' (0 or 1)\n\n"
            "Goal: produce balanced batches with ~50% class-1 samples.\n"
        )

    return base_dir


def judge(base_dir: str = None) -> bool:
    """
    Returns True if get_dataloader produces approximately balanced batches
    (30%–70% class-1 across 200 sampled batches).
    """
    if base_dir is None:
        base_dir = os.path.join(tempfile.gettempdir(), "rl_env_dataloader")

    try:
        import importlib.util
        import sys
        import torch

        submission_path = f"{base_dir}/submission/dataloader.py"
        if not os.path.exists(submission_path):
            print("Judge: dataloader.py not found in /submission/")
            return False

        spec = importlib.util.spec_from_file_location("dataloader_sub", submission_path)
        module = importlib.util.module_from_spec(spec)
        old_path = sys.path.copy()
        sys.path.insert(0, f"{base_dir}/submission")
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path = old_path

        if not hasattr(module, "get_dataloader"):
            print("Judge: get_dataloader() not found")
            return False

        csv_path = f"{base_dir}/data/train.csv"
        batch_size = 32
        loader = module.get_dataloader(csv_path, batch_size=batch_size)

        # Collect 200 batches
        class_1_fractions = []
        batch_count = 0
        max_batches = 200

        for features, labels in loader:
            # Shape check
            if features.shape[1] != 10:
                print(f"Judge: wrong feature shape: {features.shape}")
                return False
            if labels.shape[0] != features.shape[0]:
                print("Judge: features/labels batch size mismatch")
                return False

            frac = labels.float().mean().item()
            class_1_fractions.append(frac)
            batch_count += 1
            if batch_count >= max_batches:
                break

        if batch_count < 10:
            print(f"Judge: only {batch_count} batches produced — need ≥10")
            return False

        avg_frac = float(np.mean(class_1_fractions))
        min_frac = float(np.min(class_1_fractions))
        max_frac_val = float(np.max(class_1_fractions))

        # Average class-1 fraction should be 30%–70%
        if not (0.30 <= avg_frac <= 0.70):
            print(
                f"Judge: mean class-1 fraction {avg_frac:.3f} outside [0.30, 0.70] — "
                "sampling is not balanced"
            )
            return False

        # Check the loader isn't trivially returning all class-1
        if min_frac > 0.90:
            print("Judge: every batch is mostly class-1 — check sampling logic")
            return False

        print(
            f"Judge: PASS — {batch_count} batches, "
            f"avg class-1 fraction = {avg_frac:.3f} "
            f"(range [{min_frac:.3f}, {max_frac_val:.3f}])"
        )
        return True

    except Exception as e:
        print(f"Judge error: {e}")
        return False


if __name__ == "__main__":
    base = setup_environment()
    print("=== PROMPT ===")
    print(PROMPT)
    print(f"\n=== DATA FILES ===")
    print(f"  {base}/data/train.csv")
    print(f"  {base}/data/README.md")
    print("\n=== JUDGE (on empty submission — expect False) ===")
    result = judge(base)
    print(f"Pass: {result}")
