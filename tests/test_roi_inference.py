import numpy as np
import torch
from torch import nn

from cells_laguerre.inference import InferenceSpec, infer_roi, positions_for


class PointwiseHeads(nn.Module):
    def forward(self, image):
        foreground = image[:, 0]
        center = image[:, 1]
        area = image[:, 2]
        embedding = torch.stack((foreground, center, area, foreground + center), dim=1)
        return {
            "foreground": foreground,
            "center": center,
            "log_area_normalized": area,
            "embedding": embedding,
        }


def test_positions_cover_nondivisible_axis():
    assert positions_for(1024, 256, 128) == [0, 128, 256, 384, 512, 640, 768]
    assert positions_for(1000, 256, 200) == [0, 200, 400, 600, 744]


def test_native_and_tiled_match_for_pointwise_model():
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, size=(32, 40, 3), dtype=np.uint8)
    model = PointwiseHeads().eval()
    native = infer_roi(
        model, image,
        InferenceSpec("native", None, None, include_embedding=True),
        torch.device("cpu"),
    )
    tiled = infer_roi(
        model, image,
        InferenceSpec("tiled", 16, 8, batch_size=7, include_embedding=True),
        torch.device("cpu"),
    )
    for key in ["foreground", "center", "log_area_normalized"]:
        assert torch.allclose(native[key], tiled[key], atol=1e-6)
    assert native["embedding"].shape == (4, 32, 40)
    assert torch.allclose(native["embedding"], tiled["embedding"], atol=1e-6)


def test_reflect_padding_preserves_pointwise_predictions():
    image = np.arange(24 * 24 * 3, dtype=np.uint16).reshape(24, 24, 3) % 256
    model = PointwiseHeads().eval()
    plain = infer_roi(
        model, image, InferenceSpec("plain", None, None), torch.device("cpu")
    )
    padded = infer_roi(
        model, image, InferenceSpec("padded", None, None, reflect_pad=4),
        torch.device("cpu"),
    )
    for key in plain:
        assert torch.equal(plain[key], padded[key])


def test_invalid_specs_are_rejected():
    for kwargs in [
        {"name": "bad", "patch_size": None, "stride": 1},
        {"name": "bad", "patch_size": 16, "stride": 17},
        {"name": "bad", "patch_size": 16, "stride": 8, "reflect_pad": 2},
    ]:
        try:
            InferenceSpec(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid spec was accepted: {kwargs}")
