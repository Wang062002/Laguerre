# PUMA split-v2 optimized Laguerre locked evaluation v1

The five-iteration solver selected on ten calibration ROIs is evaluated once
on the eleven validation ROIs not used for transport-iteration selection.

Three frozen methods are measured in the same process with rotated execution
order and five synchronized timing repeats:

1. predicted Voronoi;
2. predicted Laguerre with five relaxed-dual iterations;
3. the 200-iteration predicted Laguerre reference.

The five-iteration optimization is supported only if its minimum foreground
pixel agreement with the 200-iteration reference is at least 0.9999 and its
maximum mean metric difference is at most 0.0001. The previously established
AJI+ superiority over Voronoi must also remain supported. Failure retains the
200-iteration reference; the evaluation ROIs are not used to select another
iteration count.

All forty-one test ROIs remain sealed.
