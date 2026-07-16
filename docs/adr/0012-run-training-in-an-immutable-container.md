# Run validation and training in an immutable container

Every remote Job will use a versioned Studio training image pinned by digest, with the same Python, CUDA, ML dependencies, Training Kernel revision, and lock data recorded in its Training Manifest. Validation and full training for a manifest must use that identical image, accepting container maintenance overhead to prevent dependency drift from invalidating paid-run reproducibility.
