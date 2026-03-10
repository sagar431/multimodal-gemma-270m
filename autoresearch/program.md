# autoresearch — Multimodal Gemma Edition

Autonomous AI research framework adapted from [Karpathy's autoresearch](https://github.com/karpathy/autoresearch)
for the Multimodal Gemma-270M vision-language model.

The idea: you (the AI agent) autonomously experiment with the multimodal training setup —
modifying hyperparameters, model architecture choices, LoRA configs, projector design, data
processing — then run a short training experiment, evaluate, and keep or discard the change.

## Setup

To set up a new experiment run, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar10`). The branch `autoresearch/<tag>` must not already exist.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current branch.
3. **Read the in-scope files** for full context:
   - `autoresearch/program.md` — this file (instructions for the agent).
   - `autoresearch/experiment_train.py` — the time-budgeted experiment runner. **This is the file you primarily modify.**
   - `configs/training_config.yaml` — training hyperparameters (you can also modify this).
   - `configs/model_config.yaml` — model architecture config (you can modify this).
   - `configs/data_config.yaml` — data pipeline config (you can modify this).
   - `src/models/lightning_module.py` — Lightning training module.
   - `src/models/multimodal_gemma.py` — core multimodal model.
   - `src/data/dataset.py` — dataset implementation.
4. **Verify setup**: Ensure the experiment runner works: `python autoresearch/experiment_train.py --dry-run`
5. **Initialize results.tsv**: Create `autoresearch/results.tsv` with just the header row.
6. **Confirm and go**: Confirm setup looks good with the user.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs on a single GPU. The experiment runner trains for a **fixed time budget
(default: 10 minutes)** and evaluates on the validation set. Launch it as:

```bash
python autoresearch/experiment_train.py > autoresearch/run.log 2>&1
```

**What you CAN modify:**
- `autoresearch/experiment_train.py` — the experiment training script. Everything is fair game:
  - LoRA rank, alpha, dropout, target modules
  - Learning rates (projector LR, LoRA LR)
  - Batch size, gradient accumulation
  - Vision projector architecture (layers, hidden dim, activation)
  - Data processing (max length, image size, augmentation)
  - Training tricks (warmup, weight decay, gradient clipping)
  - Optimizer choice and parameters
- `configs/*.yaml` — any configuration files

**What you CANNOT modify:**
- `src/models/multimodal_gemma.py` — the core model (treat as read-only for experiments)
- `src/data/dataset.py` — the dataset loader (treat as read-only)
- The evaluation logic in `experiment_train.py` (the `evaluate()` function)
- Do not install new packages or add dependencies

**The goal: get the lowest val_loss.** Since the time budget is fixed, you don't need to
worry about training time. Everything else is fair game.

**VRAM** is a soft constraint. Some increase is acceptable for meaningful val_loss gains,
but it should not blow up dramatically.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that
adds ugly complexity is not worth it. Removing something and getting equal or better results
is a great outcome. When evaluating whether to keep a change, weigh the complexity cost
against the improvement magnitude.

**The first run**: Your very first run should always establish the baseline — run the
experiment script as-is without modifications.

## Output format

The experiment script prints a summary like:

```
---
val_loss:         1.430000
train_loss:       1.333000
training_seconds: 600.1
total_seconds:    625.9
peak_vram_mb:     12345.6
total_steps:      150
learning_rate:    0.0002
```

Extract the key metric: `grep "^val_loss:" autoresearch/run.log`

## Logging results

When an experiment is done, log it to `autoresearch/results.tsv` (tab-separated).

The TSV has a header row and 5 columns:

```
commit	val_loss	memory_gb	status	description
```

1. git commit hash (short, 7 chars)
2. val_loss achieved (e.g. 1.430000) — use 0.000000 for crashes
3. peak memory in GB, round to .1f (divide peak_vram_mb by 1024) — use 0.0 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:

```
commit	val_loss	memory_gb	status	description
a1b2c3d	1.430000	12.1	keep	baseline
b2c3d4e	1.410000	12.3	keep	increase LoRA rank to 128
c3d4e5f	1.445000	12.1	discard	switch projector to single layer
d4e5f6g	0.000000	0.0	crash	double batch size (OOM)
```

## The experiment loop

LOOP FOREVER:

1. Look at the git state: current branch/commit
2. Modify `autoresearch/experiment_train.py` (or configs) with an experimental idea
3. git commit
4. Run the experiment: `python autoresearch/experiment_train.py > autoresearch/run.log 2>&1`
5. Read the results: `grep "^val_loss:\|^peak_vram_mb:" autoresearch/run.log`
6. If grep output is empty, the run crashed. Run `tail -n 50 autoresearch/run.log` for the traceback
7. Record results in the TSV (do NOT commit results.tsv — leave it untracked)
8. If val_loss improved (lower), keep the commit ("advance" the branch)
9. If val_loss is equal or worse, `git reset --hard HEAD~1` to discard

**Timeout**: Each experiment should take ~10 minutes total (+ startup overhead). If a run
exceeds 20 minutes, kill it and treat it as a failure.

**Crashes**: If it's a typo or easy fix, fix and re-run. If the idea is fundamentally
broken, skip it, log "crash", and move on.

**NEVER STOP**: Once the loop begins, do NOT pause to ask the human. The human might be
asleep. You are autonomous. If you run out of ideas, think harder — try combining previous
near-misses, try more radical changes, re-read the model code for optimization angles.

## Experiment ideas to try

Here are some directions to explore (in rough priority order):

1. **LoRA configuration**: rank (32, 64, 128, 256), alpha scaling, dropout, target modules
2. **Learning rates**: projector LR vs LoRA LR ratio, warmup schedule, cosine annealing
3. **Vision projector**: number of layers, hidden dimension, activation function (GELU, SiLU, ReLU)
4. **Batch size / gradient accumulation**: effective batch size trade-offs
5. **Data processing**: max text length, image augmentation, conversation formatting
6. **Optimizer**: AdamW vs Adam, beta values, epsilon, weight decay
7. **Gradient clipping**: clip value, gradient norm scaling
8. **Precision**: bf16 vs fp16, mixed precision strategies
9. **Regularization**: dropout, weight decay scheduling
10. **Architecture**: number of image tokens used, projector skip connections
