---
status: superseded
superseded-by: 0053-separate-compute-from-hugging-face-artifacts.md
---

# Prefer a browser-authorized public Gradio Space

The preferred MVP will run as a public Gradio Space while keeping Session Authority in the user's browser and calling the Hugging Face Jobs API directly, so the shared Python backend never receives user credentials. A prototype must first prove Jobs submission, secret passing, polling, cancellation, and CORS behavior; if that boundary is not viable, the fallback is a private Space duplicated into each user's namespace.

This provider choice was superseded after confirming that the intended compute is user-funded Lambda Labs, followed later by a separately certified RunPod adapter. Hugging Face Jobs and a Hugging Face compute balance are no longer part of the training path. The credential-isolation, polling, cancellation, and reconstruction goals remain requirements for each compute adapter.
