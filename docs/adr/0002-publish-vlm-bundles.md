# Publish a private VLM Bundle rather than a raw checkpoint

A successful MVP run will publish a private VLM Bundle under the user's Hugging Face namespace, containing trained projector and LoRA weights plus everything needed to reconstruct, evaluate, understand, and demonstrate the model. Base weights will be referenced instead of duplicated by default, reducing storage and licensing risk while requiring the Bundle's loading contract to remain stable.
