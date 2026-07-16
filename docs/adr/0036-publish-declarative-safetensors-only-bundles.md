# Publish declarative, safetensors-only VLM Bundles

Deployable Bundles will store projector and LoRA weights as safetensors and all configuration, processor, template, manifest, and report data in validated declarative formats, with no pickle, arbitrary Python objects, or Lightning checkpoints. A versioned Studio loader verifies the pinned Bundle revision and Artifact Digests before loading; richer checkpoint formats remain private recovery artifacts and never become deployment inputs.
