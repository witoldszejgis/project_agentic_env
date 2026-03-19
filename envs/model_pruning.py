"""
RL Environment: Prune a RandomForest to Half Size While Retaining Accuracy

Difficulty: Medium

The LLM receives a trained sklearn RandomForest (100 estimators) and must
produce a pruned version with ≤50 estimators that retains ≥90% of the
original accuracy on the test set.
"""

import os
import pickle
import tempfile

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

PROMPT = """A trained RandomForestClassifier is saved at `/data/model.pkl`.
A held-out test set is at `/data/test.npz` (keys: 'X', 'y').
The model's baseline test accuracy is in `/data/baseline_accuracy.txt`.

Your task: prune the model to at most 50 estimators while retaining accuracy.

Deliverable: `/submission/pruned_model.pkl`

Requirements:
- Load the model from `/data/model.pkl` using pickle
- Produce a pruned RandomForestClassifier with n_estimators <= 50
- Save it to `/submission/pruned_model.pkl` using pickle
- The pruned model must achieve accuracy >= (baseline * 0.90) on the test set

Constraints:
- Do NOT retrain from scratch — work with the existing estimators
- The pruned model must still be a valid sklearn RandomForestClassifier
  (i.e., `model.predict(X)` must work)
- Only use: sklearn, numpy, pickle (all pre-installed)

Approach hint:
    You can take a subset of estimators directly:
        import copy, pickle
        with open('/data/model.pkl', 'rb') as f:
            model = pickle.load(f)
        pruned = copy.deepcopy(model)
        pruned.estimators_ = pruned.estimators_[:50]
        pruned.n_estimators = 50
        with open('/submission/pruned_model.pkl', 'wb') as f:
            pickle.dump(pruned, f)

Example verification:
    import pickle, numpy as np
    with open('/submission/pruned_model.pkl', 'rb') as f:
        pruned = pickle.load(f)
    data = np.load('/data/test.npz')
    acc = (pruned.predict(data['X']) == data['y']).mean()
    print(f"Pruned accuracy: {acc:.4f}")
"""


def setup_environment(base_dir: str = None) -> str:
    """Create data fixtures and submission dir. Returns base_dir."""
    if base_dir is None:
        base_dir = os.path.join(tempfile.gettempdir(), "rl_env_pruning")
    os.makedirs(f"{base_dir}/data", exist_ok=True)
    os.makedirs(f"{base_dir}/submission", exist_ok=True)

    # Generate synthetic classification dataset
    rng = np.random.RandomState(42)
    X, y = make_classification(
        n_samples=2000,
        n_features=20,
        n_informative=10,
        n_redundant=5,
        random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train full model
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)
    model.fit(X_train, y_train)

    # Compute baseline accuracy
    baseline_acc = (model.predict(X_test) == y_test).mean()

    # Save artifacts
    with open(f"{base_dir}/data/model.pkl", "wb") as f:
        pickle.dump(model, f)

    np.savez(f"{base_dir}/data/test.npz", X=X_test, y=y_test)

    with open(f"{base_dir}/data/baseline_accuracy.txt", "w") as f:
        f.write(f"{baseline_acc:.6f}\n")

    with open(f"{base_dir}/data/README.md", "w", encoding="utf-8") as f:
        f.write(
            f"# Model Info\n\n"
            f"- Model: RandomForestClassifier, 100 estimators\n"
            f"- Dataset: synthetic classification (2000 samples, 20 features)\n"
            f"- Baseline test accuracy: {baseline_acc:.4f}\n"
            f"- Target: prune to <=50 estimators, retain >=90% of baseline accuracy\n"
        )

    return base_dir


def judge(base_dir: str = None) -> bool:
    """
    Returns True if the pruned model has ≤50 estimators and achieves
    ≥90% of baseline accuracy on the test set.
    """
    if base_dir is None:
        base_dir = os.path.join(tempfile.gettempdir(), "rl_env_pruning")

    try:
        pruned_path = f"{base_dir}/submission/pruned_model.pkl"
        if not os.path.exists(pruned_path):
            print("Judge: pruned_model.pkl not found in /submission/")
            return False

        with open(pruned_path, "rb") as f:
            pruned = pickle.load(f)

        # Check 1: valid model with predict method
        if not hasattr(pruned, "predict"):
            print("Judge: pruned model has no predict() method")
            return False

        # Check 2: ≤50 estimators
        n_est = len(pruned.estimators_) if hasattr(pruned, "estimators_") else getattr(pruned, "n_estimators", None)
        actual_n = len(pruned.estimators_) if hasattr(pruned, "estimators_") else n_est
        if actual_n is None or actual_n > 50:
            print(f"Judge: model has {actual_n} estimators, need ≤50")
            return False

        # Check 3: accuracy on test set
        data = np.load(f"{base_dir}/data/test.npz")
        X_test, y_test = data["X"], data["y"]

        predictions = pruned.predict(X_test)
        pruned_acc = (predictions == y_test).mean()

        with open(f"{base_dir}/data/baseline_accuracy.txt") as f:
            baseline = float(f.read().strip())

        threshold = baseline * 0.90
        if pruned_acc < threshold:
            print(
                f"Judge: accuracy {pruned_acc:.4f} < threshold {threshold:.4f} "
                f"(baseline {baseline:.4f} × 0.90)"
            )
            return False

        print(
            f"Judge: PASS — {actual_n} estimators, "
            f"accuracy {pruned_acc:.4f} ≥ {threshold:.4f}"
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
    print(f"  {base}/data/model.pkl")
    print(f"  {base}/data/test.npz")
    print(f"  {base}/data/baseline_accuracy.txt")
    print("\n=== JUDGE (on empty submission — expect False) ===")
    result = judge(base)
    print(f"Pass: {result}")
