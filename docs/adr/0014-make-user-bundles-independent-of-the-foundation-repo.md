# Make user Bundles independent of the Foundation repository

Each user run will copy and continue training the Foundation VLM's full projector and LoRA state, then publish that complete adapted state in the user's VLM Bundle. The Bundle records the Foundation revision for provenance but does not fetch it at inference time, accepting modest duplicated adapter storage so user models survive Foundation repository moves, access changes, and supersession.
