# Pin one Studio-generated seed per Training Manifest

The Studio will generate one non-editable seed for each Training Manifest and apply it to splitting, ordering, initialization, stochastic training behavior, and evaluation shuffling wherever supported. Replicates reuse the same seed, deterministic framework behavior is enabled where practical, and reports disclose hardware and known nondeterminism; reproducibility means equivalent metrics and clear lineage rather than byte-identical floating-point weights.
