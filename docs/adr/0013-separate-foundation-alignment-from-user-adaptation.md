# Separate foundation alignment from user adaptation

The Studio team will perform the expensive general image-language alignment of raw Gemma once and publish a Foundation VLM, while user Full Training Runs will adapt that foundation to their own Training Datasets. This narrows the original per-user conversion promise, but avoids charging every user for the same foundational alignment and makes useful results from smaller domain datasets substantially more likely.
