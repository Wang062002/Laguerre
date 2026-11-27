# PUMA split-v2 post-P3 final test v1

This protocol supersedes the pre-P3 `puma_split_v2_final_protocol_lock_v1`
inference settings.  The trained checkpoints and 144/21/41 split do not
change, but the post-development proposed pipeline is now:

- full-ROI FP32 inference;
- foreground threshold `0.5`;
- centre threshold `0.2`;
- NMS radius `5`;
- capacity penalty `3`;
- dual scale `1`;
- transport stride `8`;
- transport epsilon `4`;
- five transport iterations.

The test runner has two intentionally separate modes.

## Frozen final mode

`--mode frozen-final` accepts no scientific parameter override.  It evaluates
all 41 test ROIs for all three seeds and reports all four prespecified methods:

- overlap Voronoi;
- overlap Laguerre;
- full-ROI Voronoi;
- full-ROI Laguerre.

An interrupted run can be continued with `--resume`.  Resume verifies the
configuration hash and skips only complete seed-ROI units.  A technical restart
does not change the scientific protocol.

The first run also creates a root `test_access.json` marker before opening a
test TIFF.  Once present, the pre-test protocol lock cannot be regenerated.

## Exploratory test-adaptive mode

`--mode exploratory-tuning` exposes explicit threshold and Laguerre overrides.
It requires both a unique `--run-name` and
`--acknowledge-test-adaptation`.  Every run is appended to an immutable registry
and is labelled:

`test_adaptive_exploratory_not_final`

These runs may be useful for engineering exploration, but they are not an
unbiased final-test result.  If test-adaptive tuning is used, a new untouched
external test set or a nested evaluation design is required for a new final
claim.

Run the frozen final mode first if an unbiased final result is required.  After
that result is complete, exploratory runs may be created under unique names;
they never overwrite the frozen artifacts.

## Integrity versus scientific support

`passed` means that the complete workflow and artifact integrity checks passed.
It does not mean that the hypothesis was necessarily supported.  Scientific
outcomes are reported separately as:

- `pipeline_quality_noninferior`;
- `laguerre_primary_hypothesis_supported`;
- `simultaneous_speed_boundary_quality_supported`.

This separation ensures that a negative but correctly executed test remains a
valid scientific result.
