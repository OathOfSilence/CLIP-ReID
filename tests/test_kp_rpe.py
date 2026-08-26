import torch

from model.clip.model import VisionTransformer


def _model(use_confidence=False):
    return VisionTransformer(
        h_resolution=2, w_resolution=2, patch_size=16, stride_size=16,
        width=64, layers=2, heads=1, output_dim=32, num_keypoints=30,
        use_kp_confidence=use_confidence,
    ).eval()


def test_forward_shapes_and_zero_alpha_baseline_equivalence():
    torch.manual_seed(1)
    model = _model()
    images = torch.randn(2, 3, 32, 32)
    keypoints = torch.rand(2, 30, 3)
    with torch.no_grad():
        baseline = model(images, keypoints=None)
        posed = model(images, keypoints=keypoints)
    assert [value.shape for value in posed] == [
        torch.Size([2, 5, 64]), torch.Size([2, 5, 64]), torch.Size([2, 5, 32])]
    for original, kp_rpe in zip(baseline, posed):
        torch.testing.assert_close(original, kp_rpe, rtol=2e-5, atol=2e-6)


def test_bias_shape_cls_padding_and_confidence_mode():
    model = _model(use_confidence=True)
    images = torch.randn(2, 3, 32, 32)
    keypoints = torch.rand(2, 30, 3)
    relative = model._relative_positions(keypoints, 32, 32, 2, 2,
                                         torch.float32, torch.device("cpu"))
    assert relative.shape == (2, 4, 60)
    block = model.transformer.resblocks[0]
    patch_bias = block.kp_rpe_generator(relative)
    full_bias = torch.nn.functional.pad(patch_bias, (1, 0, 1, 0))
    assert patch_bias.shape == (2, 1, 4, 4)
    assert full_bias.shape == (2, 1, 5, 5)
    assert torch.count_nonzero(full_bias[:, :, 0, :]) == 0
    assert torch.count_nonzero(full_bias[:, :, :, 0]) == 0


def test_bad_keypoint_shape_is_rejected():
    model = _model()
    try:
        model(torch.randn(2, 3, 32, 32), keypoints=torch.rand(2, 29, 3))
    except ValueError as error:
        assert "[B, 30, 3]" in str(error)
    else:
        raise AssertionError("invalid keypoint count was accepted")
