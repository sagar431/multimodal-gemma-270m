# Expose one supported Bundle inference API

MVP consumers will call `load_bundle(repo_id, revision)` to receive a model and processor, then `model.generate(image=..., question=...)` to receive an answer string. Bundle metadata and generated demos pin the Studio loader version; direct reconstruction of Gemma, CLIP, projector, and LoRA is unsupported, concentrating compatibility and generation normalization in one maintained interface.
