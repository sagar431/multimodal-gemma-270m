# Retrain Foundation VLM v1 instead of promoting the legacy checkpoint

The existing trained checkpoint will remain a Legacy Baseline because it predates corrected assistant-only labels, image-token invariants, fallback and loading behavior, generation normalization, reproducible packaging, and the Image-Conditioning Gate. Foundation VLM v1 will be retrained from scratch with the repaired pinned kernel and certified only after all Functional Gates pass, accepting renewed compute cost so every user Bundle has a trustworthy parent.
