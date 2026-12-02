"""Endpoint/cache correctness and exact legacy equivalence on all pair windows."""
import unittest
import torch
from torch import nn
from looped_inference.test_da3_mapanything import Affine
from looped_inference.mapanything_wrapper import MapAnythingEulerLoop, legal_windows as legacy_windows
from looped_inference.mapanything_pair_wrapper import MapAnythingPairEulerLoop, legal_windows


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attention_blocks = nn.ModuleList(Affine(i) for i in range(16))
        self.indices = [7, 11]
        self.custom_positional_encoding = None
        self.norm = nn.LayerNorm(5)
        self.norm_intermediate = True

    def step(self, x, i):
        if i % 2 == 0:
            return self.self_attention_blocks[i](x, [None])
        # Same native alias semantics as the released uniception forward.
        additional = x[:, -1:]
        frame = self.self_attention_blocks[i](x[:, :-1].reshape(4, 3, 5).contiguous(), [None])
        return torch.cat((frame.reshape(2, 6, 5).contiguous(), additional), dim=1)

    def forward(self, x, window=None, k=1):
        taps, i = [], 0
        while i < 16:
            if window is not None and i == window[0]:
                for _ in range(k):
                    proposal = x
                    for j in range(window[0], window[1]+1):
                        proposal = self.step(proposal, j)
                    x = x + (proposal-x)/k
                i = window[1]
            else:
                x = self.step(x, i)
            if i in (7, 11):
                taps.append((self.norm(x) if self.norm_intermediate else x).clone())
            i += 1
        return [*taps, self.norm(x)]


class Tests(unittest.TestCase):
    @torch.no_grad()
    def test_all_64_cases_and_caches(self):
        torch.manual_seed(12)
        model, x = Model(), torch.randn(2, 7, 5)
        for normalized in (False, True):
            model.norm_intermediate = normalized
            raw = model(x)
            for s, e in legal_windows():
                for k in (1, 2, 3, 4):
                    expected = raw if k == 1 else model(x, (s, e), k)
                    with MapAnythingPairEulerLoop(model, s, e, k):
                        actual = model(x)
                    for a, b in zip(actual, expected):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
                    for a, b in zip(model(x), raw):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)

    @torch.no_grad()
    def test_all_legacy_windows_bitwise(self):
        model, x = Model(), torch.randn(2, 7, 5)
        for s, e in legacy_windows():
            for k in (2, 3, 4):
                with MapAnythingEulerLoop(model, s, e, k):
                    old = model(x)
                with MapAnythingPairEulerLoop(model, s, e, k):
                    new = model(x)
                for a, b in zip(old, new):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_boundaries_and_grad_guard(self):
        self.assertEqual(len(legal_windows()), 16)
        for s, e in ((6, 7), (10, 11), (14, 15)):
            self.assertIn((s, e), legal_windows())
        for s, e in ((6, 9), (10, 13), (0, 15), (1, 2)):
            with self.assertRaises(ValueError):
                MapAnythingPairEulerLoop(Model(), s, e)
        model = Model()
        with MapAnythingPairEulerLoop(model, 6, 7, 2):
            with self.assertRaises(RuntimeError):
                model(torch.randn(2, 7, 5))


if __name__ == '__main__':
    unittest.main()
