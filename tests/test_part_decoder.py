import torch

from model.part_decoder import PartAwareDecoder


def test_part_decoder_shapes_attention_and_gradients():
    torch.manual_seed(7)
    decoder = PartAwareDecoder(
        input_dim=768,
        part_dim=256,
        num_parts=3,
        num_heads=8,
        ffn_dim=1024,
        dropout=0.0,
        num_layers=1,
    )
    patch_tokens = torch.randn(2, 128, 768)

    part_features, part_attention = decoder(patch_tokens)

    assert part_features.shape == (2, 3, 256)
    assert part_attention.shape == (2, 3, 128)
    assert torch.allclose(part_attention.sum(dim=-1), torch.ones(2, 3), atol=1e-5)

    part_features.mean().backward()

    assert decoder.part_queries.grad is not None
    assert decoder.part_queries.grad.abs().sum() > 0
    assert decoder.patch_proj.weight.grad is not None
    assert decoder.patch_proj.weight.grad.abs().sum() > 0

    cross_grad = decoder.layers[0].cross_attn.in_proj_weight.grad
    ffn_grad = decoder.layers[0].ffn[0].weight.grad
    assert cross_grad is not None
    assert cross_grad.abs().sum() > 0
    assert ffn_grad is not None
    assert ffn_grad.abs().sum() > 0


def test_part_decoder_shape_contract_for_vit_b16_patches():
    decoder = PartAwareDecoder(input_dim=768, part_dim=256, num_parts=3)
    patch_tokens = torch.randn(2, 16 * 8, 768)
    part_features, part_attention = decoder(patch_tokens)
    part_concat = torch.cat([part_features[:, k, :] for k in range(3)], dim=1)

    assert patch_tokens.shape == (2, 128, 768)
    assert part_features.shape == (2, 3, 256)
    assert part_attention.shape == (2, 3, 128)
    assert part_concat.shape == (2, 768)
