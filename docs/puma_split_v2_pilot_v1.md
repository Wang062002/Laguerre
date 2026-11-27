# PUMA split-v2 one-epoch pilot

This is an integration gate, not a scientific result. It trains from random
initialization on the locked 144 training ROIs, validates on 21 ROIs, and does
not index or read the 41 sealed test ROIs.

Canonical dataset commit:
`1e66208425f8fd45d0a0ade383ef072fd9e02362`.

The script refuses to overwrite an existing pilot checkpoint or summary.
