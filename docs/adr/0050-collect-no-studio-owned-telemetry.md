# Collect no Studio-owned telemetry in the MVP

> Amended by ADR 0053: private execution records remain with the compute provider and private artifacts remain in the selected Artifact Store; neither is assumed to be Hugging Face.

The MVP will use no tracking cookies, product analytics, session replay, or automatic third-party error reporting; private Jobs, logs, metrics, and reports remain in the user's Hub namespace, and cost calibration uses operator-owned runs. Users may explicitly export a redacted Diagnostic Package for support, while any future telemetry requires a new opt-in privacy decision rather than inheriting implicit consent.
