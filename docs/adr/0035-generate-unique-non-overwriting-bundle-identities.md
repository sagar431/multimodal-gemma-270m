# Generate unique, non-overwriting Bundle identities

Users will choose a human-readable display name while the Studio generates the Hub repository ID from its normalized slug plus short Training Manifest and run digests. Display names may repeat, Replicates receive distinct run suffixes, repository collisions fail, and the Studio never overwrites or force-pushes an existing Bundle, preserving append-only artifact identity.
