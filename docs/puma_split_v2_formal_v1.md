# PUMA split-v2 formal training v1

This update trains the proposed multi-task Laguerre model from random
initialization on the locked PUMA 7:1:2 split.

- Dataset commit: `1e66208425f8fd45d0a0ade383ef072fd9e02362`
- Development data: 144 train and 21 validation ROIs
- Sealed test data: 41 ROIs, absent from the patch index
- Maximum epochs: 30
- Early stopping: validation multi-task loss, patience 6, minimum improvement
  0.001
- Primary seed: 20261106

The earlier pilot checkpoint and all pre-split checkpoints must not be used as
initialization. Resume is permitted only from a checkpoint created by this
script with the same protocol, seed and dataset commit.
