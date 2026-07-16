# Separate execution errors from model failures

An infrastructure, dependency, storage, authentication, timeout, or unexpected software failure records `ERROR`, while `FAIL` is reserved for a completed attempt that definitively fails a mandatory gate. Error diagnostics and valid Recovery Checkpoints are preserved, but the Studio never automatically retries paid GPU work; users receive the cause and must approve a new estimate and Spending Limit before another attempt.
