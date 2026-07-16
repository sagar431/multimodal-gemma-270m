# Version Foundation VLMs without automatic upgrades

Every Foundation VLM release will be immutable, every Training Manifest will pin its exact revision, and existing runs, checkpoints, and Bundles will never move automatically. The MVP exposes one active Foundation; activating a replacement requires the Studio's complete gates, and using it with a previously seen dataset requires a new Validation Run, preserving append-only provenance at the cost of repeated validation.
