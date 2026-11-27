import numpy as np

from cells_laguerre.data.puma import _parse_labels
from scripts.prepare_puma_patches import positions


def test_positions_cover_1024_without_overlap():
    assert positions(1024, 256, 256) == [0, 256, 512, 768]


def test_parse_geometry_labels():
    assert _parse_labels("1;7;12") == [1, 7, 12]
    assert _parse_labels("") == []
    assert _parse_labels(np.nan) == []
