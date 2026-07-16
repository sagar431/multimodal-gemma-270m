# Treat cancellation as user intent, not model failure

Users may cancel Validation or Full Training Runs at any time, stopping further compute as quickly as the provider permits while remaining liable for usage until stop. Cancellation records `CANCELED`, creates no formal evaluation or Bundle, and only best-effort attempts a final Recovery Checkpoint for full training; resuming requires checkpoint integrity, a new cost estimate and Spending Limit, while a missing valid checkpoint requires a new Full Training Run.
