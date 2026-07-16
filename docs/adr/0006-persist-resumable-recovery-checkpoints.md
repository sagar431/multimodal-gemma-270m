# Persist resumable Recovery Checkpoints

Full Training Runs will periodically publish private Recovery Checkpoints under the user's namespace so canceled, timed-out, or recoverably failed Jobs can continue without discarding all paid work. Resume is permitted only when the base model, exact dataset revision, and Training Recipe match; any change requires a new Validation Run to avoid silently combining incompatible training states.
