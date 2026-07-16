# Retain the proven Gemma and CLIP multimodal kernel

The MVP will repair and standardize the repository's existing architecture: `google/gemma-3-270m`, frozen `openai/clip-vit-large-patch14`, all non-CLS patch tokens, a trainable two-layer projector into Gemma embedding space, and LoRA on Gemma attention and feed-forward projections. Keeping one proven kernel avoids combining product, framework, and model-architecture risk in the first vertical slice; selectable encoders, fusion strategies, and alternate trainers can be added behind future Supported Base Model contracts.
