"""
RL Environment: Implement LoRA (Low-Rank Adaptation) from Scratch

Difficulty: Hard

The LLM receives a LoRA specification document and must implement a
LoRALinear class that wraps nn.Linear with trainable low-rank adapter matrices.
"""

import importlib.util
import os
import sys
import tempfile

PROMPT = """Implement LoRA (Low-Rank Adaptation) from scratch for PyTorch.

Read the specification at `/data/lora_spec.md` and implement the `LoRALinear`
class described there.

Deliverable: `/submission/lora.py`

The file must contain a class `LoRALinear` with this interface:

    class LoRALinear(nn.Module):
        def __init__(self, in_features: int, out_features: int, rank: int = 4, alpha: float = 1.0):
            ...

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x shape: (batch, in_features)
            # output shape: (batch, out_features)
            ...

Requirements:
- Subclass of `torch.nn.Module`
- Contains a frozen base linear weight (requires_grad=False), NO bias
- Adds trainable LoRA matrices: A of shape (rank, in_features) and B of shape (out_features, rank)
- A is initialized with Kaiming uniform, B is initialized to zeros
- Forward: output = x @ W_base.T + (alpha / rank) * x @ A.T @ B.T
- Only A and B should have requires_grad=True
- The base weight should NOT be updated by an optimizer

Constraints:
- Only use: torch, torch.nn, math (all pre-installed)
- Do not import external LoRA libraries

Example verification:
    from lora import LoRALinear
    import torch

    layer = LoRALinear(64, 64, rank=4)
    x = torch.randn(8, 64)
    out = layer(x)
    assert out.shape == (8, 64)

    trainable = sum(p.numel() for p in layer.parameters() if p.requires_grad)
    assert trainable == 2 * 64 * 4   # only A and B matrices
"""

LORA_SPEC = """\
# LoRA: Low-Rank Adaptation of Large Language Models

## Overview

LoRA injects trainable rank decomposition matrices into each layer of a
pretrained model, greatly reducing the number of trainable parameters for
downstream tasks.

## Mathematical Formulation

For a pretrained weight matrix W ∈ R^(d_out × d_in), LoRA represents the
weight update as:

    W' = W + ΔW = W + B·A

where:
- A in R^(r x d_in)   -- projects input down to rank r
- B in R^(d_out x r)  -- projects back up to output dimension

During forward pass the output is:

    h = x·W^T + (α/r)·x·A^T·B^T

where α is a scaling hyperparameter (default: 1.0).

## Initialization

- A: initialized with Kaiming uniform (std = sqrt(2/fan_in))
- B: initialized to **zeros** (so ΔW = 0 at the start of training)

This ensures the LoRA layer starts as an identity modification.

## Training

- The base weight W is **frozen** (requires_grad=False)
- Only A and B are trained
- The number of trainable parameters: r·d_in + d_out·r = r(d_in + d_out)
  compared to d_in·d_out for a full weight update

## PyTorch Implementation Notes

- Subclass `torch.nn.Module`
- Store base weight as a `nn.Parameter` with `requires_grad=False`
  (or as a plain tensor registered as a buffer)
- Store A and B as `nn.Parameter` with `requires_grad=True`
- No bias term in this simplified version
"""


def setup_environment(base_dir: str = None) -> str:
    """Create data fixtures and submission dir. Returns base_dir."""
    if base_dir is None:
        base_dir = os.path.join(tempfile.gettempdir(), "rl_env_lora")
    os.makedirs(f"{base_dir}/data", exist_ok=True)
    os.makedirs(f"{base_dir}/submission", exist_ok=True)

    with open(f"{base_dir}/data/lora_spec.md", "w", encoding="utf-8") as f:
        f.write(LORA_SPEC)

    return base_dir


def judge(base_dir: str = None) -> bool:
    """
    Returns True if the LoRALinear implementation is correct.
    Tests: class structure, parameter counts, frozen base weight, forward shape.
    """
    if base_dir is None:
        base_dir = os.path.join(tempfile.gettempdir(), "rl_env_lora")

    try:
        import torch
        import torch.nn as nn

        submission_path = f"{base_dir}/submission/lora.py"
        if not os.path.exists(submission_path):
            print("Judge: lora.py not found in /submission/")
            return False

        spec = importlib.util.spec_from_file_location("lora_submission", submission_path)
        module = importlib.util.module_from_spec(spec)
        old_path = sys.path.copy()
        sys.path.insert(0, f"{base_dir}/submission")
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path = old_path

        if not hasattr(module, "LoRALinear"):
            print("Judge: LoRALinear class not found")
            return False

        LoRALinear = module.LoRALinear

        # Test 1: instantiation
        in_f, out_f, rank = 64, 64, 4
        layer = LoRALinear(in_f, out_f, rank=rank)

        if not isinstance(layer, nn.Module):
            print("Judge: LoRALinear must subclass nn.Module")
            return False

        # Test 2: trainable parameter count
        trainable_params = sum(p.numel() for p in layer.parameters() if p.requires_grad)
        expected_trainable = 2 * in_f * rank  # A: (rank, in_f) + B: (out_f, rank) with in_f==out_f
        # Allow for minor variations (e.g., out_f != in_f)
        expected_trainable_general = rank * in_f + rank * out_f

        if trainable_params > expected_trainable_general + 16:  # small buffer for optional bias
            print(
                f"Judge: too many trainable params: {trainable_params}, "
                f"expected ~{expected_trainable_general}"
            )
            return False

        if trainable_params < rank * 2:
            print(f"Judge: too few trainable params: {trainable_params}")
            return False

        # Test 3: total params should include frozen base weight
        total_params = sum(p.numel() for p in layer.parameters())
        if total_params <= trainable_params:
            print("Judge: no frozen parameters found — base weight must be frozen")
            return False

        # Test 4: forward pass output shape
        x = torch.randn(8, in_f)
        layer.eval()
        with torch.no_grad():
            out = layer(x)
        if out.shape != (8, out_f):
            print(f"Judge: wrong output shape: {out.shape}, expected (8, {out_f})")
            return False

        # Test 5: base weight stays frozen under gradient step
        layer.train()
        optimizer = torch.optim.Adam(
            [p for p in layer.parameters() if p.requires_grad], lr=1e-3
        )
        x2 = torch.randn(4, in_f)
        loss = layer(x2).sum()
        loss.backward()
        # Frozen params must have no grad
        frozen_params = [p for p in layer.parameters() if not p.requires_grad]
        for p in frozen_params:
            if p.grad is not None and p.grad.abs().sum().item() > 1e-9:
                print("Judge: base weight received gradients — it must be frozen")
                return False

        # Test 6: B initialized to zeros → initial LoRA contribution should be zero
        fresh_layer = LoRALinear(in_f, out_f, rank=rank)
        x3 = torch.randn(4, in_f)
        with torch.no_grad():
            # Find the B matrix (should be all zeros)
            b_matrices = [
                p for p in fresh_layer.parameters()
                if p.requires_grad and p.shape[0] == out_f and p.shape[1] == rank
            ]
            if not b_matrices:
                # Try alternate convention: B might be (rank, out_f)
                b_matrices = [
                    p for p in fresh_layer.parameters()
                    if p.requires_grad and p.shape == (rank, out_f)
                ]
            if b_matrices:
                b = b_matrices[0]
                if b.abs().sum().item() > 1e-9:
                    print("Judge: B matrix should be initialized to zeros")
                    return False

        print(
            f"Judge: LoRALinear PASS — "
            f"trainable={trainable_params}, total={total_params}, "
            f"output_shape={tuple(out.shape)}"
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
    print(f"  {base}/data/lora_spec.md")
    print("\n=== JUDGE (on empty submission — expect False) ===")
    result = judge(base)
    print(f"Pass: {result}")
