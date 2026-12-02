"""DA3 single-view blocks 0--12; reuse the validated damped-Euler replay.

Only the project's frozen first-reference API is supported. Block 12 performs
reference selection before attention; with ref_view_strategy='first' that
permutation is identity. No window includes camera-token injection at 13.
"""
from .da3_wrapper import DA3EulerLoop


def legal_windows():
    return [(s, e) for s in range(13) for e in range(s, 13)]


class DA3LocalEulerLoop(DA3EulerLoop):
    def __init__(self, backbone, start, end, stages=3):
        if (start, end) not in legal_windows() or stages < 1:
            raise ValueError('local window must satisfy 0 <= start <= end <= 12, K >= 1')
        if len(backbone.blocks) != 40 or backbone.alt_start != 13:
            raise ValueError('expected the DA3 Giant 40-block backbone')
        self.backbone, self.start, self.end, self.stages = backbone, start, end, stages
        self.original = None
        self.calls = {}
        self.x0 = None
