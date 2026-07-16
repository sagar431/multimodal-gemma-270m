# Require a strict single-image, two-turn dataset

The MVP will train from a pinned public or authorized private Hugging Face dataset revision whose `train` examples each contain exactly one image, one user question, and one assistant answer using the standard multimodal message structure. Validation will reject malformed examples rather than repair, skip, or replace them, trading broad dataset compatibility for deterministic image-token handling, assistant-only labels, reproducibility, and trustworthy cost estimates.
