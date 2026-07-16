# Publish only image-conditioned VLM Bundles

A model may become a VLM Bundle only when the 95% image-group-aware paired-bootstrap interval shows that correct images reduce assistant-token loss relative to a versioned deterministic shuffle. FAIL and INCONCLUSIVE runs retain their Recovery Checkpoint and Quality Report but receive no Bundle identity or provenance seal; full training also requires at least 50 distinct image groups and warns below roughly 100, making the mandatory gate fairer without weakening the invariant that every Bundle has demonstrated visual influence.
