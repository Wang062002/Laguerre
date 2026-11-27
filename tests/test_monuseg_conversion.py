import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tifffile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import convert_monuseg  # noqa: E402


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_conversion_clips_boundary_and_skips_degenerate_region(tmp_path):
    image = tmp_path / "sample.tif"
    xml = tmp_path / "sample.xml"
    output = tmp_path / "labels" / "sample.tif"
    tifffile.imwrite(image, np.zeros((10, 10, 3), dtype=np.uint8))
    xml.write_text(
        """<Annotations><Annotation><Regions>
        <Region Id="1"><Vertices>
          <Vertex X="-2" Y="2"/><Vertex X="5" Y="2"/>
          <Vertex X="5" Y="8"/><Vertex X="-2" Y="8"/>
        </Vertices></Region>
        <Region Id="2"><Vertices>
          <Vertex X="1" Y="1"/><Vertex X="2" Y="2"/>
        </Vertices></Region>
        </Regions></Annotation></Annotations>""",
        encoding="utf-8",
    )
    before = (digest(image), digest(xml))
    convert_monuseg.args_global = SimpleNamespace(overwrite=False)
    row, mapping = convert_monuseg.convert_one(
        "train", "sample", image, xml, output, clip_tolerance=4.0
    )
    mask = tifffile.imread(output)
    assert row["written_instances"] == 1
    assert row["skipped_invalid_regions"] == 1
    assert row["clipped_regions"] == 1
    assert row["labels_contiguous"] is True
    assert mapping[0]["xml_region_id"] == "1"
    assert set(np.unique(mask)) == {0, 1}
    assert before == (digest(image), digest(xml))
