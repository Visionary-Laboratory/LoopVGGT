"""CPU tests for the VGGT-Omega loop-strategy ablations."""

from __future__ import annotations

import torch

from looped_inference.omega_variants import OmegaLoopVariant
from looped_inference.test_wrapper import ToyOmegaAggregator
from looped_inference.wrapper import OmegaAlternatingAttentionEulerLoop


def damped(x0, operator, stages: int, beta: float = 0.0):
    anchor = operator(x0)
    hidden = x0 + (anchor - x0) / stages
    for _ in range(1, stages):
        proposal = operator(hidden)
        hidden = hidden + (proposal - hidden) / stages
    return beta * anchor + (1.0 - beta) * hidden


def test_default_matches_production_wrapper() -> None:
    x = torch.arange(1, 13, dtype=torch.float32).reshape(1, 2, 3, 2)
    current = ToyOmegaAggregator()
    variant = ToyOmegaAggregator()
    with OmegaAlternatingAttentionEulerLoop(current, 1, 2, 3):
        expected = current(x)
    with OmegaLoopVariant(variant, 1, 2, 3):
        actual = variant(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_anchor_beta_one_is_exact_baseline() -> None:
    x = torch.randn(2, 3, 4, 2)
    baseline_model = ToyOmegaAggregator()
    expected = baseline_model(x)
    model = ToyOmegaAggregator()
    with OmegaLoopVariant(model, 1, 2, 4, anchor_beta=1.0):
        actual = model(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_layer_mode_integrates_each_pair_separately() -> None:
    x = torch.arange(1, 13, dtype=torch.float32).reshape(1, 2, 3, 2)
    stages = 3
    model = ToyOmegaAggregator()
    with OmegaLoopVariant(model, 1, 2, stages, mode="layer"):
        actual = model(x)

    reference = ToyOmegaAggregator()
    expected = reference.pure_layer(x, 0)
    expected = damped(expected, lambda z: reference.pure_layer(z, 1), stages)
    expected = damped(expected, lambda z: reference.pure_layer(z, 2), stages)
    expected = reference.pure_layer(expected, 3)
    torch.testing.assert_close(actual, expected)


def test_frame_and_inter_are_independent_minimal_units() -> None:
    x = torch.arange(1, 13, dtype=torch.float32).reshape(1, 2, 3, 2)
    stages = 3
    reference = ToyOmegaAggregator()
    prefix = reference.pure_layer(x, 0)

    frame_model = ToyOmegaAggregator()
    with OmegaLoopVariant(frame_model, 1, 1, stages, unit="frame"):
        actual_frame = frame_model(x)
    expected_frame = damped(prefix, lambda z: z * reference.frame_scales[1], stages)
    expected_frame = expected_frame * reference.inter_scales[1]
    expected_frame = reference.pure_layer(expected_frame, 2)
    expected_frame = reference.pure_layer(expected_frame, 3)
    torch.testing.assert_close(actual_frame, expected_frame)

    inter_model = ToyOmegaAggregator()
    with OmegaLoopVariant(inter_model, 1, 1, stages, unit="inter"):
        actual_inter = inter_model(x)
    inter_input = prefix * reference.frame_scales[1]
    expected_inter = damped(inter_input, lambda z: z * reference.inter_scales[1], stages)
    expected_inter = reference.pure_layer(expected_inter, 2)
    expected_inter = reference.pure_layer(expected_inter, 3)
    torch.testing.assert_close(actual_inter, expected_inter)


def test_patch_scope_keeps_special_tokens_on_one_step_anchor() -> None:
    x = torch.arange(1, 13, dtype=torch.float32).reshape(1, 2, 3, 2)
    stages = 3
    model = ToyOmegaAggregator()
    with OmegaLoopVariant(model, 1, 1, stages, token_scope="patch"):
        actual = model(x)

    reference = ToyOmegaAggregator()
    prefix = reference.pure_layer(x, 0)
    operator = lambda z: reference.pure_layer(z, 1)
    anchor = operator(prefix)
    looped = damped(prefix, operator, stages)
    expected = torch.cat([anchor[:, :, :1], looped[:, :, 1:]], dim=2)
    expected = reference.pure_layer(expected, 2)
    expected = reference.pure_layer(expected, 3)
    torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    test_default_matches_production_wrapper()
    test_anchor_beta_one_is_exact_baseline()
    test_layer_mode_integrates_each_pair_separately()
    test_frame_and_inter_are_independent_minimal_units()
    test_patch_scope_keeps_special_tokens_on_one_step_anchor()
    print("omega variant tests passed")
