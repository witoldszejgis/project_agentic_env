---
name: rl-env-designer
description: >
  Design complete RL training environments for LLM fine-tuning. Use this skill whenever
  the user asks to create, design, or generate an RL environment, training task, reward
  function, or judge for LLM training — including requests like "make an RL task for X",
  "design a training environment for Y", "write a judge for Z", or any mention of
  reward modeling, RLHF tasks, or SWE-Bench-style problem design for AI/ML topics.
  Always use this skill when the user wants to train or evaluate an LLM on a specific
  capability, even if they don't use the words "RL environment" explicitly.
---

# RL Environment Designer

Generates complete, self-contained RL training environments for LLM fine-tuning. Each
environment includes:
- A **prompt** the LLM receives (clear, unambiguous, verifiable)
- A **judge** that grades the LLM's output (binary pass/fail)
- A **tools spec** listing what actions the LLM may take
- A **data spec** describing required input files/fixtures
- A **runnable Python scaffold** (`env.py`) that wires it all together

Target domain: **AI/ML research and engineering tasks** — things a real ML engineer or
researcher would plausibly need to do: training models, tuning hyperparameters, writing
experiment code, analyzing results, implementing algorithms, debugging training runs, etc.

---

## Step-by-step workflow

### 1. Understand the task idea

If the user has provided a topic or domain (e.g. "fine-tuning", "custom loss functions",
"hyperparameter search"), clarify:
- What should the LLM *produce*? (a file, a function, a number, a script)
- How can correctness be checked *automatically* (no human in the loop)?
- What data or fixtures does the task require?

If the user hasn't given a topic, generate a novel, challenging AI/ML task idea before
proceeding. Prefer tasks that are:
- Realistic (something an engineer would actually do)
- Verifiable without ambiguity
- Hard enough that frontier LLMs won't trivially ace them

### 2. Write the prompt

The prompt is what the LLM sees inside the VM. Follow these rules:

**Be precise, not vague.**
- Bad: "Train a model on MNIST."
- Good: "Train a model on the MNIST dataset located at `/data/mnist/`. When finished,
  save a file `/submission/model.py` containing a function `load_model()` that takes no
  arguments and returns a `torch.nn.Module` that classifies 28×28 grayscale images into
  10 digit classes."

**Specify all deliverables explicitly:**
- Exact file paths and names
- Exact function signatures
- Exact output format (e.g. `float`, `List[int]`, JSON shape)

**State constraints clearly:**
- Time/compute budget if relevant
- Allowed libraries
- Any forbidden approaches (e.g. "do not hardcode the labels")

**Avoid ambiguity checklist:**
- [ ] Is the success criterion measurable without human judgment?
- [ ] Is the output location/format fully specified?
- [ ] Would two LLMs reading this produce comparable outputs?

### 3. Design the judge

The judge is a Python function that runs *after* the LLM has acted and returns `True`
(pass) or `False` (fail).

**Judge design principles:**
- Test the *actual deliverable*, not proxies (don't just check a file exists — run it)
- Be strict: a judge that's too lenient trains bad behavior
- Be fair: don't penalize valid solutions that used an unexpected approach
- ⚠️ **Reward hacking risk**: briefly consider whether the LLM could trivially satisfy
  the judge without solving the actual problem (e.g. hardcoding expected outputs).
  Add a simple guard if a cheap exploit is obvious.

Judge structure:
```python
def judge(submission_dir: str) -> bool:
    """
    Returns True if the submission passes, False otherwise.
    Raises no exceptions — catch and return False on errors.
    """
    try:
        # 1. Check deliverable exists
        # 2. Import / load it
        # 3. Run correctness check(s)
        # 4. Return True/False
    except Exception:
        return False
```

### 4. Specify tools

List the tools/capabilities the LLM needs. Common ones for AI/ML tasks:

| Tool | When to include |
|------|----------------|
| `bash` | Running scripts, installing packages, training models |
| `file_read` / `file_write` | Reading data, writing outputs |
| `python_repl` | Interactive experimentation |
| `internet_access` | Downloading datasets or pretrained weights (flag if needed) |

Keep the tool set minimal — only what the task genuinely requires.

### 5. Specify data / fixtures

List every file the LLM will find in the VM:

```
/data/
  train.csv          # 10,000 rows, columns: [feature_0..feature_19, label]
  test.csv           # 2,000 rows, same schema, no label column
/submission/         # Empty dir; LLM writes outputs here
```

If the task needs real data, describe how to generate or obtain it (a data generation
script is ideal so the environment is self-contained).

### 6. Output the full environment spec

Present the environment in this structure:

---
**ENVIRONMENT: [Title]**

**Difficulty**: Easy / Medium / Hard / Expert

**Prompt** (what the LLM sees):
> [full prompt text]

**Tools**: [list]

**Data fixtures**:
[file tree + descriptions]

**Judge** (Python):
```python
[judge code]
```

**Reward hacking note**: [one sentence on the main risk, if any]

---

### 7. Generate the Python scaffold

After presenting the spec, generate `env.py` — a runnable Python file that:
1. Sets up the VM filesystem (creates `/data/`, writes fixture files or a generation stub)
2. Defines the `judge()` function
3. Includes a `main()` that prints the prompt and runs the judge against a dummy
   submission (so the user can test the harness works)

```python
# env.py scaffold template
import os, json

PROMPT = """..."""

def setup_environment(base_dir: str = "/tmp/rl_env") -> str:
    """Create data fixtures and submission dir. Returns base_dir."""
    os.makedirs(f"{base_dir}/data", exist_ok=True)
    os.makedirs(f"{base_dir}/submission", exist_ok=True)
    # Write fixture files here
    return base_dir

def judge(base_dir: str = "/tmp/rl_env") -> bool:
    """Grade the LLM's submission. Returns True = pass, False = fail."""
    try:
        submission_dir = f"{base_dir}/submission"
        # Check deliverables
        ...
        return True
    except Exception as e:
        print(f"Judge error: {e}")
        return False

if __name__ == "__main__":
    base = setup_environment()
    print("=== PROMPT ===")
    print(PROMPT)
    print("\n=== JUDGE (on empty submission) ===")
    result = judge(base)
    print(f"Pass: {result}")  # Expect False on empty submission
```

Make the scaffold complete and runnable with `python env.py` using only stdlib + common
ML packages (torch, sklearn, numpy, pandas).

---

## Quality bar

A good environment should:
- **Challenge frontier models**: if GPT-4 / Claude Sonnet would trivially pass, make it harder
- **Have no false positives**: a wrong solution should always fail the judge
- **Have no false negatives**: a correct solution should always pass the judge
- **Be self-contained**: no external dependencies beyond what's specified in tools

If you're unsure whether a task is too easy, add a secondary evaluation that checks
a harder property (e.g. not just "does the model train?" but "does it hit >95% val accuracy?").

---

## Example topics (for inspiration)

- Implement a custom learning rate scheduler and verify its schedule matches a spec
- Debug a broken training loop (NaN losses) and fix the root cause
- Compress a model to <50% size using pruning while retaining >90% of accuracy
- Reimplement a specific algorithm (e.g. LoRA, DPO loss) from a description
- Analyze a training log and identify the epoch where overfitting began
- Convert a PyTorch model to ONNX and verify output parity within tolerance
- Write a data loader that handles class imbalance via weighted sampling

See `references/example_environments.md` for full worked examples.