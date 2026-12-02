"""DA3 Giant pair loop; indices are zero-based physical backbone blocks."""

from types import MethodType


def legal_windows():
    return [(s, e) for lo, hi in ((14, 17), (20, 25), (28, 31), (34, 37))
            for s in range(lo, hi, 2) for e in range(s + 1, hi + 1, 2)]


class DA3EulerLoop:
    """Replay native local/global operations without replaying camera injection."""

    def __init__(self, backbone, start, end, stages=3):
        if (start, end) not in legal_windows() or stages < 1:
            raise ValueError("invalid DA3 Giant physical pair window or K")
        if len(backbone.blocks) != 40 or backbone.alt_start != 13:
            raise ValueError("expected the DA3 Giant 40-block backbone")
        self.backbone, self.start, self.end, self.stages = backbone, start, end, stages
        self.original = None
        self.calls = {}
        self.x0 = None

    def attach(self):
        if self.original is not None or self.stages == 1:
            return self
        self.original = self.backbone.process_attention
        indices = {id(block): i for i, block in enumerate(self.backbone.blocks)}
        owner = self

        def process(_backbone, x, block, *args, **kwargs):
            i = indices[id(block)]
            if i == owner.start:
                owner.calls.clear()
                owner.x0 = x.clone()
            if owner.start <= i <= owner.end:
                owner.calls[i] = (args, kwargs)
            proposal = owner.original(x, block, *args, **kwargs)
            if i != owner.end:
                return proposal
            hidden = owner.x0 + (proposal - owner.x0) / owner.stages
            try:
                for _ in range(1, owner.stages):
                    proposal = hidden
                    for j in range(owner.start, owner.end + 1):
                        a, kw = owner.calls[j]
                        proposal = owner.original(proposal, _backbone.blocks[j], *a, **kw)
                    hidden = hidden + (proposal - hidden) / owner.stages
                return hidden
            finally:
                owner.x0 = None
                owner.calls.clear()

        self.backbone.process_attention = MethodType(process, self.backbone)
        return self

    def remove(self):
        if self.original is not None:
            self.backbone.process_attention = self.original
            self.original = None
        self.calls.clear()
        self.x0 = None

    def __enter__(self):
        return self.attach()

    def __exit__(self, *_):
        self.remove()
