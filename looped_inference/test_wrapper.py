"""Unit tests for VGGT's alternating-attention loop wrapper."""

import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from looped_inference import (
    AlternatingAttentionEulerLoop,
    OmegaAlternatingAttentionEulerLoop,
)


class ScaleBlock(nn.Module):
    def __init__(self, scale: float):
        super().__init__()
        self.scale = scale

    def forward(self, x: torch.Tensor, pos=None) -> torch.Tensor:
        assert pos is not None
        return x * self.scale


class ToyAggregator(nn.Module):
    def __init__(self):
        super().__init__()
        self.frame_blocks = nn.ModuleList(
            [ScaleBlock(1.0), ScaleBlock(2.0), ScaleBlock(2.0), ScaleBlock(1.0)]
        )
        self.global_blocks = nn.ModuleList(
            [ScaleBlock(1.0), ScaleBlock(3.0), ScaleBlock(3.0), ScaleBlock(1.0)]
        )
        self.cached_layer_indices = {3}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, frames, patches, channels = x.shape
        frame_pos = torch.zeros(batch * frames, patches, 2)
        global_pos = frame_pos.reshape(batch, frames * patches, 2)
        hidden = x.reshape(batch * frames, patches, channels)
        for frame, global_ in zip(self.frame_blocks, self.global_blocks):
            hidden = frame(hidden.reshape(batch * frames, patches, channels), pos=frame_pos)
            hidden = global_(hidden.reshape(batch, frames * patches, channels), pos=global_pos)
        return hidden


class OmegaScaleBlock(nn.Module):
    def __init__(self, scale: float):
        super().__init__()
        self.scale = scale

    def forward(self, x: torch.Tensor, _rope_sincos=None) -> torch.Tensor:
        return x * self.scale


class ToyOmegaAggregator(nn.Module):
    def __init__(self):
        super().__init__()
        self.frame_scales = (1.0, 2.0, 2.0, 1.0)
        self.inter_scales = (1.0, 3.0, 3.0, 1.0)
        self.frame_blocks = nn.ModuleList(
            OmegaScaleBlock(scale) for scale in self.frame_scales
        )
        self.inter_frame_blocks = nn.ModuleList(
            OmegaScaleBlock(scale) for scale in self.inter_scales
        )
        self.inter_frame_attention_types = ("global", "global", "register", "global")
        self.cached_layer_indices = {3}
        self.patch_token_start = 1

    def _run_frame_block(
        self,
        tokens,
        batch_size,
        num_frames,
        num_tokens,
        embed_dim,
        block_idx,
        rope_sincos,
    ):
        tokens = tokens.reshape(batch_size * num_frames, num_tokens, embed_dim)
        tokens = self.frame_blocks[block_idx](tokens, rope_sincos)
        return tokens, tokens.reshape(batch_size, num_frames, num_tokens, embed_dim)

    def _run_inter_frame_attention_block(
        self,
        tokens,
        batch_size,
        num_frames,
        num_tokens,
        embed_dim,
        block_idx,
        attention_type,
    ):
        tokens = tokens.reshape(batch_size, num_frames, num_tokens, embed_dim)
        if attention_type == "global":
            flat = tokens.reshape(batch_size, num_frames * num_tokens, embed_dim)
            return self.inter_frame_blocks[block_idx](flat, None).reshape_as(tokens)
        if attention_type != "register":
            raise ValueError(attention_type)
        registers = tokens[:, :, : self.patch_token_start]
        patches = tokens[:, :, self.patch_token_start :]
        registers = self.inter_frame_blocks[block_idx](
            registers.reshape(batch_size, -1, embed_dim),
            None,
        ).reshape(batch_size, num_frames, self.patch_token_start, embed_dim)
        return torch.cat([registers, patches], dim=2)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch_size, num_frames, num_tokens, embed_dim = tokens.shape
        for block_idx, attention_type in enumerate(self.inter_frame_attention_types):
            tokens, _frame_tokens = self._run_frame_block(
                tokens,
                batch_size,
                num_frames,
                num_tokens,
                embed_dim,
                block_idx,
                None,
            )
            tokens = self._run_inter_frame_attention_block(
                tokens,
                batch_size,
                num_frames,
                num_tokens,
                embed_dim,
                block_idx,
                attention_type,
            )
        return tokens

    def pure_layer(self, tokens: torch.Tensor, block_idx: int) -> torch.Tensor:
        tokens = tokens * self.frame_scales[block_idx]
        if self.inter_frame_attention_types[block_idx] == "global":
            return tokens * self.inter_scales[block_idx]
        registers = tokens[:, :, : self.patch_token_start] * self.inter_scales[block_idx]
        return torch.cat([registers, tokens[:, :, self.patch_token_start :]], dim=2)


def test_damped_euler_three_stages() -> None:
    model = ToyAggregator()
    x = torch.ones(2, 3, 4, 1)
    with AlternatingAttentionEulerLoop(model, start=1, end=2, stages=3):
        actual = model(x)

    # The two-layer window is F(x)=36x. Three damped Euler stages give:
    # x1=38/3, x2=1444/9, x3=54872/27.
    expected = torch.full_like(actual, 54872 / 27)
    torch.testing.assert_close(actual, expected)


def test_one_stage_is_exact_baseline() -> None:
    model = ToyAggregator()
    x = torch.randn(2, 3, 4, 2)
    baseline = model(x)
    with AlternatingAttentionEulerLoop(model, start=1, end=2, stages=1):
        looped = model(x)
    torch.testing.assert_close(looped, baseline, rtol=0, atol=0)


def test_cached_feature_overlap_is_rejected() -> None:
    model = ToyAggregator()
    try:
        AlternatingAttentionEulerLoop(model, start=2, end=3, stages=3)
    except ValueError as error:
        assert "cached DPT" in str(error)
    else:
        raise AssertionError("expected cached feature overlap to be rejected")


def test_omega_damped_euler_preserves_register_attention() -> None:
    model = ToyOmegaAggregator()
    x = torch.arange(1, 13, dtype=torch.float32).reshape(1, 2, 3, 2)
    stages = 3
    with OmegaAlternatingAttentionEulerLoop(model, start=1, end=2, stages=stages):
        actual = model(x)

    expected = model.pure_layer(x, 0)
    anchor = expected
    proposal = model.pure_layer(model.pure_layer(anchor, 1), 2)
    expected = anchor + (proposal - anchor) / stages
    for _ in range(1, stages):
        proposal = model.pure_layer(model.pure_layer(expected, 1), 2)
        expected = expected + (proposal - expected) / stages
    expected = model.pure_layer(expected, 3)
    torch.testing.assert_close(actual, expected)


def test_omega_one_stage_is_exact_baseline() -> None:
    model = ToyOmegaAggregator()
    x = torch.randn(2, 3, 4, 2)
    baseline = model(x)
    with OmegaAlternatingAttentionEulerLoop(model, start=1, end=2, stages=1):
        looped = model(x)
    torch.testing.assert_close(looped, baseline, rtol=0, atol=0)


def test_omega_cached_feature_overlap_is_rejected() -> None:
    model = ToyOmegaAggregator()
    try:
        OmegaAlternatingAttentionEulerLoop(model, start=2, end=3, stages=3)
    except ValueError as error:
        assert "cached DPT" in str(error)
    else:
        raise AssertionError("expected cached feature overlap to be rejected")


if __name__ == "__main__":
    test_damped_euler_three_stages()
    test_one_stage_is_exact_baseline()
    test_cached_feature_overlap_is_rejected()
    test_omega_damped_euler_preserves_register_attention()
    test_omega_one_stage_is_exact_baseline()
    test_omega_cached_feature_overlap_is_rejected()
    print("looped_inference tests passed")
