"""MapAnything global/frame pair loop, including the global scale token."""

import torch


def legal_windows():
    return [(s, e) for lo, hi in ((0, 5), (8, 9), (12, 13))
            for s in range(lo, hi, 2) for e in range(s + 1, hi + 1, 2)]


class MapAnythingEulerLoop:
    """Finish at the next global input, after native scale-token reattachment.

    Cache pairs are excluded, so no head reads the state between the last
    frame operation and this hook. One global scale token is required.
    """

    def __init__(self, fusion, start, end, stages=3):
        if (start, end) not in legal_windows() or stages < 1:
            raise ValueError("invalid MapAnything physical pair window or K")
        if len(fusion.self_attention_blocks) != 16 or list(fusion.indices) != [7, 11]:
            raise ValueError("expected MapAnything 16-block fusion with taps [7, 11]")
        if fusion.custom_positional_encoding is not None:
            raise ValueError("this wrapper requires the released no-custom-PE configuration")
        self.blocks = fusion.self_attention_blocks
        self.start, self.end, self.stages = start, end, stages
        self.handles, self.calls = [], {}
        self.replaying = False
        self.x0 = None

    def attach(self):
        if self.handles or self.stages == 1:
            return self
        for i in range(self.start, self.end + 1):
            def capture(_module, args, kwargs, i=i):
                if not self.replaying:
                    if i == self.start:
                        self.calls.clear()
                        self.x0 = args[0].clone()
                    self.calls[i] = (args[0].shape, args[1:], kwargs)
            self.handles.append(self.blocks[i].register_forward_pre_hook(capture, with_kwargs=True))
        self.handles.append(self.blocks[self.end + 1].register_forward_pre_hook(
            self._finish, with_kwargs=True))
        return self

    def _finish(self, _module, args, kwargs):
        if self.x0 is None:
            raise RuntimeError("missing MapAnything window input")
        proposal = args[0]
        if proposal.shape != self.x0.shape:
            raise RuntimeError("MapAnything full-state shape changed")
        hidden = self.x0 + (proposal - self.x0) / self.stages
        self.replaying = True
        try:
            for _ in range(1, self.stages):
                proposal = hidden
                for i in range(self.start, self.end + 1):
                    shape, extra, kw = self.calls[i]
                    if i % 2 == 0:
                        proposal = self.blocks[i](proposal, *extra, **kw)
                    else:
                        views, scale = proposal[:, :-1], proposal[:, -1:]
                        if views.numel() != shape.numel():
                            raise RuntimeError("expected exactly one global scale token")
                        views = self.blocks[i](views.reshape(shape), *extra, **kw)
                        proposal = torch.cat((views.reshape_as(proposal[:, :-1]), scale), dim=1)
                hidden = hidden + (proposal - hidden) / self.stages
            return (hidden, *args[1:]), kwargs
        finally:
            self.replaying = False
            self.x0 = None
            self.calls.clear()

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.calls.clear()
        self.x0 = None

    def __enter__(self):
        return self.attach()

    def __exit__(self, *_):
        self.remove()
