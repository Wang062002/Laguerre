# PUMA split-v2 multiseed stability v1

Three prespecified independent training seeds (`20261106`, `20261107`, and
`20261108`) are reported without retrospective best-seed selection.  Training
stability is summarized from the selected checkpoint of each run without
reading image or label data.  The resulting table and figure are development
evidence; the 41 test ROIs remain sealed.

The locked inference and optimized Laguerre reconstruction are then applied
unchanged to the two replication checkpoints.  Individual replication seeds
are not required to reach `p < 0.05`; the prespecified joint analysis averages
the paired Laguerre-minus-Voronoi effect across seeds within each ROI before
ROI-level inference.
