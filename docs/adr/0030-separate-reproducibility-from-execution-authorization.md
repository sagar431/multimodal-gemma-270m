# Separate reproducibility identity from execution authorization

The Training Manifest will contain only reproducibility and checkpoint-compatibility inputs, while a Run Authorization records the user's one-time approval of Job kind, price, estimate, cost/time ceilings, confirmation, and attestation references. Resume preserves the Manifest but creates a new authorization; Manifest digest governs experiment compatibility, while authorization identity governs billing idempotency, preventing spending changes from invalidating scientific lineage.
