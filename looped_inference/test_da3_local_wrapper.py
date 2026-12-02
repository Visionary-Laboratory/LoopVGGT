"""Exhaustive local-window reference, transition and restoration tests."""
import unittest
import torch
from looped_inference.da3_local_wrapper import DA3LocalEulerLoop, legal_windows
from looped_inference.test_da3_mapanything import ToyDA3


class Model(ToyDA3):
    def forward(self, x, window=None, k=1):
        taps, i = [], 0
        while i < len(self.blocks):
            if window is not None and i == window[0]:
                for _ in range(k):
                    proposal = x
                    for j in range(window[0], window[1]+1):
                        proposal = self.process_attention(proposal, self.blocks[j], 'local')
                    x = x + (proposal-x)/k
                local = x
                i = window[1]+1
                continue
            if i == 13:
                x = x.clone()
                x[:, :, 0] = 0.25  # Native one-time camera token overwrite.
            mode = 'global' if i >= 13 and i % 2 else 'local'
            x = self.process_attention(x, self.blocks[i], mode)
            if mode == 'local':
                local = x
            if i in (19, 27, 33, 39):
                taps.append(torch.cat((local, x), dim=-1))
            i += 1
        return taps


class LocalTests(unittest.TestCase):
    def test_all_364_cases(self):
        torch.manual_seed(0)
        model, x = Model(), torch.randn(2, 2, 3, 5)
        raw = model(x)
        for window in legal_windows():
            for k in (1, 2, 3, 4):
                expected = raw if k == 1 else model(x, window, k)
                with DA3LocalEulerLoop(model, *window, k):
                    actual = model(x)
                for a, b in zip(actual, expected):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                for a, b in zip(model(x), raw):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_scope(self):
        self.assertEqual(len(legal_windows()), 91)
        self.assertIn((0, 12), legal_windows())
        self.assertIn((12, 12), legal_windows())
        for s, e in [(-1, 2), (2, 1), (12, 13), (13, 13), (0, 19), (14, 15)]:
            with self.assertRaises(ValueError):
                DA3LocalEulerLoop(Model(), s, e, 2)


if __name__ == '__main__':
    unittest.main()
