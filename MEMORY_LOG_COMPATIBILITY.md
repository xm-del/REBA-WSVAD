# REBA Hierarchical Memory: training-log compatibility

This branch preserves the original REBA training and evaluation record formats.
The only model-construction change in the training/evaluation entrypoints is
passing the four hierarchical-memory configuration arguments to `MoeClipVAD`.

## Losses

No standalone memory loss is introduced in this version. The local and global
memory banks are optimized end-to-end through the original REBA objectives.
Therefore the total loss remains:

```text
loss = loss1 + loss2 + align_coef * align_loss
```

No extra `memory loss` field is printed. If a separately designed memory
regularizer is added in a future experiment, it must be added explicitly to
the total objective and logged as its own field.

## XD-Violence log format

The original XD training line is retained:

```text
epoch: 1 | batch: 50/xxx | step: xxxx | loss1: 0.xxxxxx | loss2: 0.xxxxxx | align loss: 0.xxxxxx | total: 0.xxxxxx
```

The original XD evaluation output is retained, including AUC1/AP1, AUC2/AP2,
anomaly AP, mAP at each IoU threshold, and average mAP where produced by the
selected test function.

## UCF-Crime log format

The original UCF training line and its evaluation call are retained. The
original UCF evaluation metrics and checkpoint-selection behavior are also
retained.

## Source comparison

Compared with the original `main` branch, after normalizing the
`MoeClipVAD(...)` constructor call to account for the four required memory
arguments, the following files are line-for-line identical:

- `xd_train.py`
- `xd_test.py`
- `ucf_train.py`
- `ucf_test.py`

The memory model implementation and memory-specific CLI arguments are in:

- `utils/hierarchical_memory.py`
- `model.py`
- `xd_option.py`
- `ucf_option.py`

Use a fresh checkpoint for this branch; checkpoints from the original model
do not contain the hierarchical-memory parameters. This branch has not been
validated by a full GPU training run.
