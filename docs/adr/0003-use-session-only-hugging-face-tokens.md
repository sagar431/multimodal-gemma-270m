# Use session-only Hugging Face access tokens for the MVP

> Superseded by ADR 0053. Compute credentials belong to the selected Compute Adapter; a Hugging Face token is requested only when the user chooses Hugging Face as an Artifact Store.

The MVP will ask each user for a Hugging Face access token with the permissions required to create Jobs and private model repositories under that user's account. The Studio will keep the token only in session memory, exclude it from logs and artifacts, and pass it to Jobs only as a secret; this adds onboarding friction but avoids platform-owned credentials and persistent custody of user secrets until an OAuth flow can cover the complete Jobs and publishing workflow.
