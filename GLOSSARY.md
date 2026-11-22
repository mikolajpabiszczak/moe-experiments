# MoE experiments

These experiments compare dense and mixture-of-experts Vision Transformers.
Training selects weights on validation data; evaluation measures those weights
on the official test set.

## Language

**Best**:
The training checkpoint from the earliest epoch with the highest validation
accuracy observed so far.

**Latest**:
The training checkpoint from the most recently committed epoch, whether or not
that epoch improved Best.

**Completion marker**:
Evidence that fitting finished successfully and that the recorded Best and
Latest belong to that completed training attempt. A checkpoint alone is not
proof of completion.

**Evaluation reservation**:
A training run's permanent link to its first evaluation attempt. The link stays
with that first attempt even when a later attempt retries inference.
