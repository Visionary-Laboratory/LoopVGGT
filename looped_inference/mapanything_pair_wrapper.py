"""Inference-only MapAnything pair endpoint update, before native DPT capture.

The frame block returns view tokens; its global scale token is held as a view
into the preceding global output by the caller. Updating that one-token buffer
and returning updated view tokens lets the native caller assemble the complete
Euler endpoint before caching/normalizing it. No next-block hook is needed.
"""
import torch


def legal_windows():
    # A head tap may be the endpoint, never strictly inside a window.
    return [(s, e) for lo, hi in ((0, 7), (8, 11), (12, 15))
            for s in range(lo, hi, 2) for e in range(s+1, hi+1, 2)]


class MapAnythingPairEulerLoop:
    def __init__(self, fusion, start, end, stages=3):
        if (start, end) not in legal_windows() or stages < 1:
            raise ValueError('expected whole global/frame pairs without an internal head tap')
        if len(fusion.self_attention_blocks) != 16 or list(fusion.indices) != [7, 11]:
            raise ValueError('expected released 16-block fusion with taps [7, 11]')
        if fusion.custom_positional_encoding is not None:
            raise ValueError('only released no-custom-PE inference is supported')
        self.blocks = fusion.self_attention_blocks
        self.start, self.end, self.stages = start, end, stages
        self.handles, self.calls = [], {}
        self.replaying = False
        self.x0 = self.scale_buffer = None

    def attach(self):
        if self.handles or self.stages == 1:
            return self
        for i in range(self.start, self.end+1):
            def capture(_module, args, kwargs, i=i):
                if self.replaying:
                    return
                if torch.is_grad_enabled():
                    raise RuntimeError('pair endpoint wrapper is inference-only; disable autograd')
                if i == self.start:
                    self.calls.clear()
                    self.x0 = args[0].clone()
                self.calls[i] = (args[0].shape, args[1:], kwargs)
            self.handles.append(self.blocks[i].register_forward_pre_hook(capture, with_kwargs=True))
        self.handles.append(self.blocks[self.end-1].register_forward_hook(self._capture_scale))
        self.handles.append(self.blocks[self.end].register_forward_hook(self._finish))
        return self

    def _capture_scale(self, _module, _args, output):
        if not self.replaying:
            # The native frame-attention branch retains an alias of this slice.
            self.scale_buffer = output[:, -1:]

    def _finish(self, _module, _args, output):
        if self.replaying:
            return output
        if self.x0 is None or self.scale_buffer is None:
            raise RuntimeError('missing complete pair state')
        views = self.x0[:, :-1]
        if views.numel() != output.numel():
            raise RuntimeError('expected exactly one bypassed global scale token')
        proposal = torch.cat((output.reshape_as(views), self.scale_buffer), dim=1)
        hidden = self.x0 + (proposal-self.x0)/self.stages
        self.replaying = True
        try:
            for _ in range(1, self.stages):
                proposal = hidden
                for i in range(self.start, self.end+1):
                    shape, extra, kwargs = self.calls[i]
                    if i % 2 == 0:
                        proposal = self.blocks[i](proposal, *extra, **kwargs)
                    else:
                        scale = proposal[:, -1:]
                        frame = self.blocks[i](proposal[:, :-1].reshape(shape), *extra, **kwargs)
                        proposal = torch.cat((frame.reshape_as(proposal[:, :-1]), scale), dim=1)
                hidden = hidden + (proposal-hidden)/self.stages
            if hidden.dtype != self.scale_buffer.dtype:
                raise RuntimeError('unexpected native scale-token dtype change')
            # Both components must reach the native concatenation/cache point.
            # This is a local inference-buffer write, never a model-weight edit.
            self.scale_buffer.copy_(hidden[:, -1:])
            return hidden[:, :-1].reshape_as(output)
        finally:
            self.replaying = False
            self.x0 = self.scale_buffer = None
            self.calls.clear()

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.calls.clear()
        self.x0 = self.scale_buffer = None

    def __enter__(self):
        return self.attach()

    def __exit__(self, *_):
        self.remove()
