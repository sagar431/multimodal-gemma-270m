# Make Recovery Checkpoint retention user-controlled

> Amended by ADR 0053: retention applies to the user-controlled Artifact Store selected for the run, not specifically Hugging Face storage.

The MVP will not expire or silently purge Recovery Checkpoints because Hugging Face storage and run history belong to the user. PASS marks a checkpoint redundant only after Bundle integrity verification, all non-PASS outcomes retain the latest valid state, and irreversible deletion requires explicit confirmation and is blocked during an active Job or resume creation.
