# Text-Guided Task-Aware MoE for REBA

This branch adds a task-aware correction to REBA's existing three-scale residual expert router.

## Design

REBA already contains three temporal experts:

- S1: original temporal resolution (the base expert)
- S2: 2x temporal downsampling
- S3: 3x temporal downsampling

The original `moe_gate` uses visual features and the S2/S3 residuals to estimate the residual mixture weights. The new `task_aware_gate` adds CLIP text semantics to this decision.

For each temporal clip \(t\), the module computes an attention distribution over the class prompt embeddings:

\[
q_t = \operatorname{norm}(W_v f_{1,t}),\qquad
a_t = \operatorname{softmax}(q_t K^T / \tau)
\]

\[
c_t = W_c(a_t V)
\]

The task context is combined with the base feature and both expert residuals to predict a two-dimensional correction:

\[
\delta g_t = \gamma\,\operatorname{MLP}(
\operatorname{LN}(f_{1,t})\,\|\,
\operatorname{LN}(\Delta_{2,t})\,\|\,
\operatorname{LN}(\Delta_{3,t})\,\|\,
\operatorname{LN}(c_t))
\]

Only the residual expert logits are adjusted:

\[
[w_{2,t},w_{3,t}] =
\operatorname{softmax}([g_{2,t},g_{3,t}] + \delta g_t)
\]

The final residual fusion remains unchanged:

\[
F_t = f_{1,t} + \alpha(
w_{2,t}\Delta_{2,t} + w_{3,t}\Delta_{3,t})
\]

Thus S1 remains the stable base expert, while task semantics adapt the relative contributions of S2 and S3.

## Training and checkpoint compatibility

- No new labels or loss terms are introduced. The task-aware gate is trained end-to-end using REBA's existing weakly supervised classification and video-text alignment objectives.
- The final layer of the new task gate is zero-initialized. At initialization, its correction is zero, so the router starts with the original REBA behavior and learns the task-conditioned correction during training.
- The UCF-Crime and XD-Violence training scripts place the new task-gate parameters in the existing gate learning-rate group.
- The test scripts use `strict=False` when loading weights so that legacy REBA checkpoints remain loadable. Missing task-aware parameters are initialized by the model. For the new gate to improve results, fine-tune or train the model; simply loading an old checkpoint does not train the new module.

Training commands remain the same when training from scratch:

```bash
python ucf_train.py
python xd_train.py
```

To initialize from the released REBA weights and fine-tune the new task-aware gate, pass the existing checkpoint path:

```bash
python ucf_train.py --pretrained-model model/model_ucf.pth
python xd_train.py --pretrained-model model/model_xd.pth
```

The legacy weights initialize the original REBA modules; the newly added task-aware output layer starts at zero and is learned during fine-tuning.

## Recommended ablation

Evaluate with identical data splits, seeds, and training schedules:

Use the CLI switch `--disable-task-aware-gating` on both the training and corresponding test commands to run the visual-only router baseline while keeping the same code version. For example:

```bash
python ucf_train.py --disable-task-aware-gating
python ucf_test.py --disable-task-aware-gating

python xd_train.py --disable-task-aware-gating
python xd_test.py --disable-task-aware-gating
```


1. Original REBA (visual-only `moe_gate`).
2. REBA + task-aware gate (this branch).
3. Optionally, task-aware gate without the original visual gate correction.

Report video-level/frame-level AUC and AP, and XD-Violence mAP where applicable. Also inspect the average S2/S3 routing weights and task-attention distributions to verify that the new branch learns non-uniform, semantically meaningful routing. An improvement is a hypothesis to test, not guaranteed by the architectural change alone.
