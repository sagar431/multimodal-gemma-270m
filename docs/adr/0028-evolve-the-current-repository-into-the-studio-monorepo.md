# Evolve the current repository into the Studio monorepo

> Amended by ADR 0053: the control integration is a provider-neutral Compute Adapter, starting with a local Lambda executor, rather than Hugging Face Jobs control.

This repository will preserve its experiment history while becoming the MVP monorepo for the Studio UI, versioned contracts, Hugging Face control integration, repaired Training Kernel, remote Jobs, immutable containers, and test suites. The Gemma experiment migrates into the kernel and its checkpoint remains a Legacy Baseline; duplicate apps and scripts retire after behavioral migration, keeping all MVP compatibility surfaces versioned together instead of creating a separate product repository.
