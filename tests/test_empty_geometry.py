import torch

from scripts.overfit_p1_multitask import (
    area_loss,
    center_heatmap,
    discriminative_embedding_loss,
    geometry_from_mask,
    transport_loss,
)


def test_empty_geometry_targets_are_safe():
    mask = torch.zeros((32, 32), dtype=torch.long)
    centers, areas, labels = geometry_from_mask(mask)
    assert centers.shape == (0, 2)
    assert areas.shape == (0,)
    assert labels.shape == (0,)
    assert torch.count_nonzero(center_heatmap(mask)) == 0

    prediction = torch.zeros((1, 32, 32), requires_grad=True)
    batched = mask.unsqueeze(0)
    area_value, predicted, truth = area_loss(prediction, batched)
    transport_value, accuracy = transport_loss(prediction, batched)
    embedding = torch.zeros((1, 4, 32, 32), requires_grad=True)
    embedding_value = discriminative_embedding_loss(embedding, batched)
    assert float(area_value) == 0.0
    assert float(transport_value) == 0.0
    assert float(embedding_value) == 0.0
    assert predicted == [] and truth == [] and accuracy == 0.0
    (area_value + transport_value + embedding_value).backward()
    assert prediction.grad is not None
    assert embedding.grad is not None
