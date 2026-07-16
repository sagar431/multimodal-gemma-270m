# Require validation before full training

The Studio will enable a Full Training Run only after a Validation Run succeeds for the same immutable base model, dataset, and Training Recipe. The extra preliminary job adds time and small cost, but prevents non-technical users from committing to hours of GPU spend before preprocessing, training, persistence, reload, inference, and cost estimation have all worked together.
