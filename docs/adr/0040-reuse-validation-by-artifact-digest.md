# Reuse validation by immutable input digests, not age

A Dataset Validation result may be reused only when dataset revision, validation contract, tokenizer/template, split algorithm, and validation image digests match; Kernel Validation may be reused only for the exact Training Manifest digest. Qualification has no time expiry, changed inputs invalidate only the affected layer, and the UI links reused evidence to its original immutable report and Job rather than copying mutable latest results.
