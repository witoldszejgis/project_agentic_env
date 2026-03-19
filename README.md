# RL Training Environment Designer

A framework for building **RL fine-tuning environments** for AI/ML tasks. Each environment presents an LLM with a coding challenge, provides data fixtures, and grades the submission with a deterministic judge.

---

## What's in the box

| File | Purpose |
|---|---|
| `gen_env.py` | Generate a new env from a topic using Claude |
| `runner.py` | Run any env against a submission folder |
| `skill.py` | Python API: `design_environment(topic)` |
| `lint_env.py` | Static analysis — detect reward hacking risks |
| `envs/` | 5 ready-made ML environments |
| `tests/` | 16 passing judge tests |

---

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
```

---

## Using the built-in environments

### 1. Dry-run (see the prompt + test the harness)

```bash
python runner.py envs/nan_debug.py --dry-run
python runner.py envs/lora.py --dry-run
python runner.py envs/onnx_parity.py --dry-run
python runner.py envs/model_pruning.py --dry-run
python runner.py envs/dataloader_imbalance.py --dry-run
```

This prints the **prompt** the LLM would see and runs the judge on an empty submission (always returns FAIL — expected).

### 2. Submit a solution

Write your solution files in a folder, then point the runner at it:

```bash
# Example: solving nan_debug
mkdir my_submission
# write my_submission/fixed_train.py ...

python runner.py envs/nan_debug.py --submission my_submission
# → PASS ✓  or  FAIL ✗
```

---

## The 5 built-in environments

### `nan_debug` — Fix NaN losses
The LLM is given a broken PyTorch training script where manual cross-entropy loss produces `NaN` due to missing epsilon clamping.

**Deliverable:** `submission/fixed_train.py` with a `train(n_epochs) -> float` function.
**Pass condition:** loss is a valid float, not NaN/Inf, and `< 1.0`.

---

### `lora` — Implement LoRA from scratch
The LLM implements a LoRA adapter that wraps `nn.Linear` with low-rank matrices A and B.

**Deliverable:** `submission/lora.py` with a `LoRALinear(in, out, rank)` class.
**Pass condition:** correct parameter count, frozen base weight, working forward pass.

---

### `onnx_parity` — Export PyTorch model to ONNX
The LLM loads a pretrained PyTorch model and exports it to ONNX, verifying output parity.

**Deliverable:** `submission/model.onnx`
**Pass condition:** max absolute difference between PyTorch and ONNX outputs `< 1e-4`.

---

### `model_pruning` — Prune a Random Forest
The LLM reduces a 100-estimator Random Forest to ≤50 estimators while retaining ≥90% of original accuracy.

**Deliverable:** `submission/pruned_model.pkl`
**Pass condition:** `len(estimators) <= 50` and `accuracy >= baseline * 0.9`.

---

### `dataloader_imbalance` — Balanced sampling
The LLM writes a PyTorch DataLoader with `WeightedRandomSampler` for a 9:1 imbalanced dataset.

**Deliverable:** `submission/dataloader.py` with `get_dataloader(csv_path, batch_size) -> DataLoader`.
**Pass condition:** across 100 sampled batches, class-1 proportion stays between 30%–70%.

---

## Generate a new environment with Claude

```bash
# Print to stdout
python gen_env.py "implement gradient checkpointing in PyTorch"

# Save to a file
python gen_env.py "write a custom CUDA kernel for softmax" -o envs/custom_cuda.py

# Show Claude's full reasoning
python gen_env.py "debug a memory leak in a PyTorch training loop" -v
```

Requires `ANTHROPIC_API_KEY`. Uses `claude-opus-4-6` with adaptive thinking.

---

## Python API

```python
from skill import design_environment

result = design_environment("implement mixed precision training with torch.cuda.amp")

print(result["prompt"])     # what the LLM sees
print(result["judge"])      # judge logic description
print(result["env_py"])     # complete env.py code
print(result["tools"])      # recommended tools
print(result["fixtures"])   # data fixtures description
```

---

## Lint an environment for reward hacking

```bash
python lint_env.py envs/nan_debug.py
python lint_env.py envs/lora.py
python lint_env.py my_new_env.py
```

Flags:
- Judge checks file existence but never executes submission code
- Hardcoded expected output values (easy to game)
- Missing error handling

---

## Run the test suite

```bash
python -m pytest tests/test_judges.py -v
```

Expected: **16 passed** (2 per environment: empty submission → FAIL, correct submission → PASS).

---

## Project structure

```
project_agentic_env/
├── envs/
│   ├── nan_debug.py           # NaN loss debug challenge
│   ├── lora.py                # LoRA implementation challenge
│   ├── onnx_parity.py         # ONNX export challenge
│   ├── model_pruning.py       # Model pruning challenge
│   └── dataloader_imbalance.py  # Balanced dataloader challenge
├── tests/
│   └── test_judges.py         # 16 judge tests
├── gen_env.py                 # Claude-powered env generator
├── runner.py                  # Harness runner
├── skill.py                   # Python API
├── lint_env.py                # Reward hacking detector
├── skill.md                   # Env designer skill definition
└── requirements.txt
```

---

## How each environment works

```
setup_environment(base_dir)
    └── creates /data/ fixtures (broken scripts, saved models, datasets)
    └── creates empty /submission/ folder

PROMPT
    └── shown to the LLM — describes the task and deliverables

judge(base_dir) -> bool
    └── loads files from /submission/
    └── runs/imports the submission
    └── checks correctness
    └── returns True (PASS) or False (FAIL)
```
