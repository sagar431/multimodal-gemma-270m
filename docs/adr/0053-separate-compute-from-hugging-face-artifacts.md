---
status: accepted
supersedes:
  - 0009-browser-authorized-public-space.md
  - compute-specific assumptions in 0001, 0003, 0008, 0034, and 0051
---

# Separate compute providers from optional Hugging Face artifacts

Training compute will run through a versioned Compute Adapter and will not require Hugging Face Jobs or a Hugging Face compute balance. Initial development uses a local executor on the user's existing Lambda Labs instance; a production Lambda adapter is the first remote provider target, and RunPod may be added only as a separately tested and certified adapter. Hugging Face is an optional Artifact Store for datasets, model artifacts, Recovery Checkpoints, and VLM Bundles, with separately scoped authority and no role in compute billing.

The Studio retains the provider-independent requirements learned from ADR 0009: secrets remain session-only where remote credentials are required, submission is idempotent, users can poll and cancel, terminal state is reconciled with the compute provider, and return visits reconstruct runs where provider and artifact records make that reliable. The MVP will not claim database-free reconstruction until the Lambda adapter proves that those records are sufficient; if they are not, a minimal Studio run ledger requires a separate decision. The retired Hugging Face Jobs prototype remains historical evidence and does not gate the Lambda training path.
