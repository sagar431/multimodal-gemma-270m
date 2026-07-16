# Use user-owned training for the MVP

> Amended by ADR 0053: user-owned compute is provider-neutral and begins on Lambda Labs; it is not a Hugging Face Jobs namespace.

The MVP will submit training jobs under each user's Hugging Face namespace, so the user pays the compute provider and owns the resulting artifacts. This avoids making the Studio responsible for GPU subsidies, payments, fraud, and usage quotas; platform-funded compute can be reconsidered after the product validates demand.
