import numpy as np

from scripts.convert_puma import rasterize_geometry


def test_polygon_hole_is_removed():
    geometry = {
        "type": "Polygon",
        "coordinates": [
            [[1, 1], [8, 1], [8, 8], [1, 8], [1, 1]],
            [[3, 3], [6, 3], [6, 6], [3, 6], [3, 3]],
        ],
    }
    mask = rasterize_geometry(geometry, (10, 10))
    assert mask[2, 2]
    assert not mask[4, 4]


def test_multipolygon_components_share_one_boolean_mask():
    geometry = {
        "type": "MultiPolygon",
        "coordinates": [
            [[[1, 1], [3, 1], [3, 3], [1, 3], [1, 1]]],
            [[[6, 6], [8, 6], [8, 8], [6, 8], [6, 6]]],
        ],
    }
    mask = rasterize_geometry(geometry, (10, 10))
    assert mask[2, 2]
    assert mask[7, 7]
    assert not mask[5, 5]
    assert mask.dtype == np.bool_
