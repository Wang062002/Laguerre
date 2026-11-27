# PUMA split-v2 inference calibration v1

This stage uses the locked epoch-30 checkpoint and the 21 validation ROIs.
Five metastatic and five primary ROIs select overlap tiling and foreground /
centre post-processing settings. The remaining 11 validation ROIs provide a
paired development comparison. The 41 test ROIs are present only as manifest
rows and no test image or label is opened.

The output remains validation-development evidence because the checkpoint was
selected using all 21 validation ROIs. Final claims require the sealed test set
after architecture, training, reconstruction and thresholds are frozen.
