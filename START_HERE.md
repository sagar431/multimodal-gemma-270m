# Start Here — Multimodal Training Studio Handoff

Last updated: 2026-07-16

This is the entry point for the next coding-agent session. Read this file, then
`CONTEXT.md`, then every file in `docs/adr/` before planning or editing. Treat
accepted ADRs as binding. If implementation evidence conflicts with one, stop
and ask the user rather than silently changing the decision.

## Current pause

Work is intentionally paused because the user is managing coding-agent limits
and is paying for the currently running Lambda Labs instance. Do not start a
training run, large download, dependency installation, remote Job, or GPU task
without a fresh user request. No Codex `/goal` is currently active.

The working tree is dirty and contains valuable, uncommitted work. Inspect
`git status --short` and `git diff` first. Never reset, discard, or overwrite
these changes. In particular, there are in-progress Training Kernel fixes and
tests in `src/`, `hf_space/`, and `tests/`, plus product documents and a retired
prototype. Their correctness has not been verified in this handoff session.

## Critical product correction

Training compute is **not Hugging Face Jobs**.

- Current development executes locally on the user's existing Lambda instance.
- Lambda Labs is the first compute-provider direction.
- RunPod may be supported later through a separately tested Compute Adapter.
- Hugging Face is optional and may be used only as an Artifact Store for
  datasets, models, checkpoints, reports, or Bundles.
- Hugging Face prepaid compute credit is not required for training.
- Do not continue the browser-to-Hugging-Face-Jobs experiment or ask the user to
  purchase Hugging Face credit.

ADR 0053 is the current provider decision. It supersedes ADR 0009 and the
Hugging-Face-compute portions of older ADRs. The old prototype remains only as
historical evidence under `prototypes/adr0009_browser_jobs/`.

## Product in one paragraph

The Studio will let a non-technical user create a domain-adapted vision-language
model without writing training code or owning a local GPU. The user still
provides funded access to a supported compute provider, a compliant and
rights-authorized 500–50,000-example dataset, and explicit approval of cost.
The first Supported Base Model is `google/gemma-3-270m`. The product validates
data, performs a fixed adaptation recipe, certifies that the result actually
uses its image input, and produces a private, declarative, safetensors-only VLM
Bundle. It does not promise free training or arbitrary-model conversion.

## Authoritative documents

1. [`CONTEXT.md`](CONTEXT.md) — canonical product vocabulary and current model.
2. [`docs/adr/`](docs/adr/) — 53 recorded product and architecture decisions.
3. [`docs/adr/0053-separate-compute-from-hugging-face-artifacts.md`](docs/adr/0053-separate-compute-from-hugging-face-artifacts.md)
   — current compute-provider correction.
4. [`prototypes/adr0009_browser_jobs/EVIDENCE.md`](prototypes/adr0009_browser_jobs/EVIDENCE.md)
   — retired HF Jobs experiment; historical evidence only.
5. This file — current status, safety constraints, and next milestone.

## Agreed product invariants

- User-owned, user-funded compute; Studio does not subsidize GPU use.
- Compute Provider and Artifact Store are separate concerns.
- One certified model family and one certified hardware/recipe profile at first.
- Dataset validation happens before GPU validation or full training.
- Dataset errors, duplicates, conflicts, and rejected rows are never silently
  removed or repaired.
- Training labels cover assistant tokens only.
- Published Bundles must pass the image-conditioning Functional Gate.
- `PASS` is the only result that creates a VLM Bundle.
- Contracts are versioned, append-only, canonical-JSON, and SHA-256 identified.
- Training Manifest and Run Authorization are separate artifacts.
- Paid execution is explicitly authorized, idempotent, cancellable, and bounded
  by user-approved cost/time ceilings.
- Recovery Checkpoints are private and retained until the user deletes them.
- Bundles contain declarative configuration and safetensors only; deployable
  Bundles never contain pickle or Lightning checkpoints.
- No Studio analytics, session replay, automatic telemetry, or secret storage.
- Public publication is separate from training and requires its own gate.

The ADRs contain the full definitions and edge-case policies; this list is only
a navigation aid.

## Known Training Kernel defects

Earlier diagnosis found these high-impact issues:

1. Generation call sites mishandle output produced with `inputs_embeds`.
   Transformers versions can return only new tokens, so blindly slicing by the
   expanded prompt length is also incorrect. Normalize generation once behind
   the model interface and test observable returned assistant text.
2. The collator trains on human/prompt text instead of masking labels to
   assistant tokens only.
3. Image-bearing fallback samples can omit the `<image>` token.
4. Image-feature merging assumes exactly one image token and is unsafe when the
   attention mask is absent.
5. Projector tests use an obsolete constructor interface.
6. Dataset-load failure can silently fall back to dummy data during real
   training.

The dirty working tree appears to contain attempted fixes and a new
`tests/test_training_kernel.py`. The next agent must review the diff and tests;
do not assume those changes are complete or correct, and do not reimplement them
without inspection.

## Next milestone

The next milestone is **Local Training Kernel Reliability on the current Lambda
instance**. It is deliberately not UI work and not a remote provider adapter.

Recommended skills:

- `$tdd` for regression tests and implementation.
- `$codebase-design` for centralizing behavior behind the Training Kernel's
  small interface.
- `$diagnosing-bugs` only when observed behavior remains unexplained.

### Prompt for the next `/goal`

```text
/goal Read START_HERE.md, CONTEXT.md, and every ADR in docs/adr before changing code. ADR 0053 is the current compute-provider decision. Preserve and review all existing uncommitted changes; do not reset or overwrite the dirty working tree.

Using $tdd and $codebase-design, complete the Local Training Kernel Reliability milestone on the current Lambda instance.

Do not use Hugging Face Jobs or require Hugging Face compute credit. Do not build remote Lambda or RunPod submission yet. Do not start full training, download a large dataset, install large dependencies, or run a task expected to exceed five minutes without first showing the expected time/cost and receiving approval.

First inspect the existing diff and determine which attempted fixes are correct. Establish an honest test baseline, add or repair regression tests for generation output normalization, assistant-only labels, image-bearing fallbacks, image-feature merge invariants, the projector interface, and fail-closed production dataset loading. Implement the smallest coherent fixes behind centralized interfaces. Run CPU tests first and only a minimal approved GPU smoke test if needed.

Finish with files changed, tests and exact results, unresolved risks, and a recommendation for the next milestone. If code evidence conflicts with an accepted ADR, stop and ask rather than changing it silently.
```

## Planned milestone order

1. Repair and verify the local Training Kernel.
2. Establish the monorepo modules, v1 contracts, and local Compute Adapter.
3. Build local Dataset Validation and its reports.
4. Prove a local dataset-to-training-to-certification-to-Bundle vertical slice.
5. Prototype remote Lambda submission, secrets, price/state reconciliation,
   polling, cancellation, recovery, and run reconstruction.
6. Turn the successful Lambda prototype into a certified production adapter.
7. Build the seven-stage Studio wizard and Run Dashboard against that adapter.
8. Add RunPod only through a separate prototype, tests, cost profile, and
   certification evidence.
9. Complete publication, registry, security, clean-account E2E, cost calibration,
   and external Launch Gate evidence.

## Preservation warning

This handoff and the other new documents currently exist only in the working
tree unless the user commits and pushes them. A Lambda instance or local disk can
be deleted independently of this conversation. Before terminating the instance,
the user should review the diff and preserve it in a private remote repository or
another durable backup. Do not publish, commit, or push on the user's behalf
without an explicit request.
