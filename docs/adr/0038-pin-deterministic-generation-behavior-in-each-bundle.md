# Pin deterministic generation behavior in each Bundle

The MVP `model.generate(image, question)` interface will use Bundle-pinned maximum length, stopping, deterministic decoding, input validation, and output normalization, returning only newly generated assistant text. Temperature, sampling, top-p, repetition controls, streaming, batching, and multi-turn chat are excluded, preventing downstream callers from repeating prompt-length slicing bugs or producing incomparable default behavior.
