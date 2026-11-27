from scripts.audit_puma import (
    annotation_key,
    cohort_from_key,
    geometry_polygons,
    image_key,
    shoelace_area,
)
from pathlib import Path


def test_pairing_keys_accept_tif_and_tiff_names():
    assert image_key(Path("training_set_primary_roi_001.tif")) == "training_set_primary_roi_001"
    assert image_key(Path("training_set_metastatic_roi_103.tiff")) == "training_set_metastatic_roi_103"
    assert annotation_key(Path("training_set_primary_roi_001_nuclei.geojson")) == "training_set_primary_roi_001"


def test_cohort_from_key():
    assert cohort_from_key("training_set_primary_roi_001") == "primary"
    assert cohort_from_key("training_set_metastatic_roi_001") == "metastatic"


def test_polygon_and_multipolygon_normalization():
    polygon = {"type": "Polygon", "coordinates": [[[0, 0], [2, 0], [2, 2], [0, 0]]]}
    multipolygon = {
        "type": "MultiPolygon",
        "coordinates": [
            [[[0, 0], [1, 0], [1, 1], [0, 0]]],
            [[[2, 2], [3, 2], [3, 3], [2, 2]]],
        ],
    }
    assert len(geometry_polygons(polygon)) == 1
    assert len(geometry_polygons(multipolygon)) == 2


def test_shoelace_area():
    assert shoelace_area([[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]) == 4.0
