# PUMA split-v2 training evidence v1

This stage freezes the selected primary-seed checkpoint and creates paper-ready
training evidence from existing JSON summaries. It does not load any image,
label, validation ROI, or test ROI.

Expected checkpoint SHA-256:
`615bd223ce50683fbd47df2be89416ecb6cc336660a0687b074622010f128b47`.

Outputs include a checkpoint lock, epoch-level CSV, training curves, and an
epoch-1 versus selected-checkpoint comparison in PNG, PDF and CSV formats.
