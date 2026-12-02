"""Unit tests for the original Pi3 pair-level loop wrapper."""

import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from looped_inference import Pi3AlternatingAttentionEulerLoop


class ScaleBlock(nn.Module):
    def __init__(self, scale: float):
        super().__init__()
        self.scale = scale

    def forward(self, x: torch.Tensor, xpos=None) -> torch.Tensor:
        assert xpos is not None
        return x * self.scale


class ToyPi3(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Four logical pairs. Pair 3 represents Pi3's two-feature head boundary.
        self.scales = (1.0, 1.0, 2.0, 3.0, 2.0, 3.0, 1.0, 1.0)
        self.decoder = nn.ModuleList(ScaleBlock(scale) for scale in self.scales)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, frames, tokens, channels = x.shape
        frame_pos = torch.zeros(batch * frames, tokens, 2)
        global_pos = frame_pos.reshape(batch, frames * tokens, 2)
        hidden = x.reshape(batch * frames, tokens, channels)
        head_features = []
        for index, block in enumerate(self.decoder):
            if index % 2 == 0:
                hidden = hidden.reshape(batch * frames, tokens, channels)
                pos = frame_pos
            else:
                hidden = hidden.reshape(batch, frames * tokens, channels)
                pos = global_pos
            hidden = block(hidden, xpos=pos)
            if index in (6, 7):
                head_features.append(hidden.reshape(batch * frames, tokens, channels))
        return tuple(head_features)


def test_pi3_damped_euler_pair_window() -> None:
    model = ToyPi3()
    x = torch.ones(2, 3, 4, 1)
    with Pi3AlternatingAttentionEulerLoop(model, start=1, end=2, stages=3):
        actual = model(x)

    # The two-pair window is F(x)=36x. The final pair is identity and exposes
    # two separate head features, both of which must receive the loop endpoint.
    expected = torch.full_like(actual[0], 54872 / 27)
    torch.testing.assert_close(actual[0], expected)
    torch.testing.assert_close(actual[1], expected)


def test_pi3_one_stage_is_exact_baseline() -> None:
    model = ToyPi3()
    x = torch.randn(2, 3, 4, 2)
    baseline = model(x)
    with Pi3AlternatingAttentionEulerLoop(model, start=1, end=2, stages=1):
        looped = model(x)
    for actual, expected in zip(looped, baseline):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_pi3_final_head_pair_is_rejected() -> None:
    model = ToyPi3()
    try:
        Pi3AlternatingAttentionEulerLoop(model, start=2, end=3, stages=3)
    except ValueError as error:
        assert "prediction-head boundary" in str(error)
    else:
        raise AssertionError("expected Pi3's final head pair to be rejected")


if __name__ == "__main__":
    test_pi3_damped_euler_pair_window()
    test_pi3_one_stage_is_exact_baseline()
    test_pi3_final_head_pair_is_rejected()
    print("Pi3 loop wrapper tests passed")
