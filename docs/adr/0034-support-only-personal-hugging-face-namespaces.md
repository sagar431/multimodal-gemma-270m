# Support only personal Hugging Face namespaces in the MVP

> Superseded by ADR 0053. Compute ownership follows the active Compute Adapter; a personal Hugging Face namespace is relevant only when Hugging Face is selected for artifacts.

MVP Jobs, Recovery Checkpoints, and VLM Bundles will live only in the initiating user's personal namespace, while organization targets are rejected. Contracts retain an owner-namespace field for future expansion, but shared membership, billing authority, cancellation, publication, repository ownership, and audit semantics must be designed before organization support is enabled.
