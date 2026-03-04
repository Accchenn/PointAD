import torch

from AnomalyCLIP_lib.AnomalyCLIP import VisionTransformer


def _run_vit_forward(model, images, pruning_config):
    model.eval()
    with torch.no_grad():
        image_features, patch_tokens, pruning_indices = model(
            images, [1], DPAM_layer=None, ffn=False, pruning_config=pruning_config
        )
    return image_features, patch_tokens, pruning_indices


def test_fastv_same_input_repeat_consistent():
    torch.manual_seed(0)
    model = VisionTransformer(
        input_resolution=224,
        patch_size=14,
        width=64,
        layers=2,
        heads=4,
        output_dim=32,
    )
    images = torch.randn(2, 3, 224, 224)
    pruning_config = {
        "method": "fastv",
        "keep_rate": 0.5,
        "trigger_layer": 1,
        "shallow_layer": 1,
        "alpha": 0.5,
        "grid_size": (16, 16),
    }
    _, patch_tokens_1, indices_1 = _run_vit_forward(model, images, pruning_config)
    _, patch_tokens_2, indices_2 = _run_vit_forward(model, images, pruning_config)
    assert torch.equal(indices_1, indices_2)
    assert len(patch_tokens_1) == len(patch_tokens_2)
    for t1, t2 in zip(patch_tokens_1, patch_tokens_2):
        assert torch.allclose(t1, t2)


def test_fastv_multiview_same_image_consistent():
    torch.manual_seed(0)
    model = VisionTransformer(
        input_resolution=224,
        patch_size=14,
        width=64,
        layers=2,
        heads=4,
        output_dim=32,
    )
    base = torch.randn(1, 3, 224, 224)
    nv = 3
    images = base.repeat(nv, 1, 1, 1)
    pruning_config = {
        "method": "fastv",
        "keep_rate": 0.5,
        "trigger_layer": 1,
        "shallow_layer": 1,
        "alpha": 0.5,
        "grid_size": (16, 16),
    }
    _, patch_tokens, indices = _run_vit_forward(model, images, pruning_config)
    assert indices.shape[0] == nv
    for i in range(1, nv):
        assert torch.equal(indices[0], indices[i])
    assert len(patch_tokens) > 0
    token = patch_tokens[0].permute(1, 0, 2)
    for i in range(1, nv):
        assert torch.allclose(token[0], token[i])

