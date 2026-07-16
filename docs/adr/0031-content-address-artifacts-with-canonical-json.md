# Content-address Artifact Contracts with canonical JSON

MVP Artifact Contracts will use canonical JSON and SHA-256 content digests stored beside each artifact and in every downstream reference, with verification before validation, resume, certification, and publication. Hub repository and commit identify location separately from content identity; cryptographic signatures and a Studio certificate authority are deferred to avoid key-management complexity while still detecting mutation.
