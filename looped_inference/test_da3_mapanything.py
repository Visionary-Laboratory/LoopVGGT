"""CPU tests: Euler reference, full scale state, boundary rules and restoration."""

import unittest
import torch
from torch import nn
from looped_inference.da3_wrapper import DA3EulerLoop, legal_windows as da3_windows
from looped_inference.mapanything_wrapper import MapAnythingEulerLoop, legal_windows as map_windows


class Affine(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.scale = 1 + (i + 1) * 0.003

    def forward(self, x, *args, **kwargs):
        # Attention-like interaction makes losing the scale token observable.
        return x * self.scale + x.mean(dim=-2, keepdim=True) * 0.02


class ToyDA3(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(Affine(i) for i in range(40))
        self.alt_start = 13

    def process_attention(self, x, block, mode, pos=None):
        shape = x.shape
        y = x.flatten(1, 2) if mode == 'global' else x.flatten(0, 1)
        return block(y, pos).reshape(shape)

    def forward(self, x):
        taps = []
        for i, block in enumerate(self.blocks):
            mode = 'global' if i >= 13 and i % 2 else 'local'
            x = self.process_attention(x, block, mode, pos=None)
            if mode == 'local':
                local = x
            if i in (19, 27, 33, 39):
                taps.append(torch.cat((local, x), dim=-1))
        return taps


class ToyMap(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attention_blocks = nn.ModuleList(Affine(i) for i in range(16))
        self.indices = [7, 11]
        self.custom_positional_encoding = None

    def step(self, x, i):
        if i % 2 == 0:
            return self.self_attention_blocks[i](x, [None])
        views = self.self_attention_blocks[i](x[:, :-1].reshape(4, 3, 5), [None])
        return torch.cat((views.reshape(2, 6, 5), x[:, -1:]), dim=1)

    def forward(self, x, window=None, k=1):
        taps = []
        i = 0
        while i < 16:
            if window is not None and i == window[0]:
                for _ in range(k):
                    proposal = x
                    for j in range(window[0], window[1] + 1):
                        proposal = self.step(proposal, j)
                    x = x + (proposal - x) / k
                i = window[1] + 1
                continue
            x = self.step(x, i)
            if i in (7, 11, 15):
                taps.append(x.clone())
            i += 1
        return taps


class Tests(unittest.TestCase):
    def test_map_all_windows_against_reference(self):
        model, x = ToyMap(), torch.randn(2, 7, 5)
        raw = model(x)
        for window in map_windows():
            for k in (1, 2, 3, 4):
                expected = model(x, window, k) if k > 1 else raw
                with MapAnythingEulerLoop(model, *window, k):
                    actual = model(x)
                for a, b in zip(actual, expected):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                for a, b in zip(model(x), raw):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_da3_all_windows_against_reference(self):
        model, x = ToyDA3(), torch.randn(2, 2, 3, 5)
        raw = model(x)
        native = model.process_attention
        for s, e in da3_windows():
            for k in (1, 2, 3, 4):
                state, taps = x, []
                for i, block in enumerate(model.blocks):
                    if s < i <= e:
                        continue
                    if i == s and k > 1:
                        for _ in range(k):
                            proposal = state
                            for j in range(s, e + 1):
                                proposal = native(proposal, model.blocks[j], 'global' if j % 2 else 'local')
                            state = state + (proposal - state) / k
                        continue
                    if i == s:  # K=1 reference traverses the entire window.
                        for j in range(s, e + 1):
                            state = native(state, model.blocks[j], 'global' if j % 2 else 'local')
                        continue
                    mode = 'global' if i >= 13 and i % 2 else 'local'
                    state = native(state, block, mode)
                    if mode == 'local':
                        local = state
                    if i in (19, 27, 33, 39):
                        taps.append(torch.cat((local, state), dim=-1))
                with DA3EulerLoop(model, s, e, k):
                    actual = model(x)
                for a, b in zip(actual, taps):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                for a, b in zip(model(x), raw):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_boundaries(self):
        self.assertEqual(len(da3_windows()), 15)
        self.assertEqual(len(map_windows()), 8)
        for s, e in ((12, 13), (18, 19), (16, 21), (38, 39)):
            with self.assertRaises(ValueError):
                DA3EulerLoop(ToyDA3(), s, e)
        for s, e in ((6, 7), (4, 9), (10, 11), (14, 15), (1, 2)):
            with self.assertRaises(ValueError):
                MapAnythingEulerLoop(ToyMap(), s, e)


if __name__ == '__main__':
    unittest.main()
