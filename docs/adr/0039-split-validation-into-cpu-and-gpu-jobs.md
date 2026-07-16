# Split validation into CPU dataset and GPU kernel Jobs

The wizard's Validate stage will first run a separately authorized CPU Dataset Validation Job for full decoding, hashing, schema and Text Budget checks, duplicate/conflict detection, splitting, counts, and rights reports. Only PASS enables a separately authorized GPU Kernel Validation Job for short training, persistence, reload, generation, throughput, and full-cost estimation, avoiding GPU-priced data inspection while keeping both Jobs visible as one mandatory Validation Run.
