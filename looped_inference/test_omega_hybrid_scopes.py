"""Exact CPU tests for hybrid VGGT-Omega token scopes."""

from __future__ import annotations

import torch

from looped_inference.omega_variants import OmegaLoopVariant
from looped_inference.test_omega_variants import damped
from looped_inference.test_wrapper import ToyOmegaAggregator


def test_hybrid_scope_masks_are_exact() -> None:
    x = torch.arange(1, 17, dtype=torch.float32).reshape(1, 2, 4, 2)
    stages = 3
    reference = ToyOmegaAggregator()
    reference.patch_token_start = 2
    prefix = reference.pure_layer(x, 0)
    operator = lambda z: reference.pure_layer(z, 1)
    anchor = operator(prefix)
    looped = damped(prefix, operator, stages)

    patch_register_model = ToyOmegaAggregator()
    patch_register_model.patch_token_start = 2
    with OmegaLoopVariant(
        patch_register_model, 1, 1, stages, token_scope="patch_register"
    ):
        actual = patch_register_model(x)
    expected = torch.cat([anchor[:, :, :1], looped[:, :, 1:]], dim=2)
    expected = reference.pure_layer(reference.pure_layer(expected, 2), 3)
    torch.testing.assert_close(actual, expected)

    patch_camera_model = ToyOmegaAggregator()
    patch_camera_model.patch_token_start = 2
    with OmegaLoopVariant(
        patch_camera_model, 1, 1, stages, token_scope="patch_camera"
    ):
        actual = patch_camera_model(x)
    expected = torch.cat(
        [looped[:, :, :1], anchor[:, :, 1:2], looped[:, :, 2:]], dim=2
    )
    expected = reference.pure_layer(reference.pure_layer(expected, 2), 3)
    torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    test_hybrid_scope_masks_are_exact()
    print("omega hybrid-scope tests passed")
