"""Opt-in paired-cache Euler readout; the legacy backbone wrapper is unchanged."""
from __future__ import annotations

from types import SimpleNamespace

import torch

from .wrapper import AlternatingAttentionEulerLoop


class PairedCacheEulerLoop(AlternatingAttentionEulerLoop):
    """Maintain auxiliary F/G Euler states only for taps inside a loop window.

    Every tap starts at the previous pair's actual (F, G) outputs. Its two
    accumulators follow the current replay's F/G proposals with step 1/K;
    neither accumulator is fed back into attention. The inherited h update is
    used verbatim. At an endpoint tap its G accumulator therefore equals h_K.

    This class is explicit opt-in; cache-free windows delegate to the legacy
    implementation without extra hooks. K=1 is native raw. Windows starting at
    zero and containing a tap require a separate initialization policy and are
    intentionally unsupported for K>1.
    """

    def __init__(self, aggregator, start, end, stages=3):
        self.aggregator = aggregator
        self.cache_taps = tuple(sorted(set(getattr(aggregator, "cached_layer_indices", ()))
                                       .intersection(range(start, end+1))))
        # The new class, not the legacy wrapper, owns the explicit cache policy.
        # Do not alter aggregator.cached_layer_indices, even temporarily.
        target = aggregator if not self.cache_taps else SimpleNamespace(
            frame_blocks=aggregator.frame_blocks, global_blocks=aggregator.global_blocks,
            cached_layer_indices=())
        super().__init__(target, start, end, stages)
        if self.cache_taps and stages > 1 and start == 0:
            raise ValueError("start=0 with a cached tap needs an explicit F/G initialization policy")
        if self.cache_taps and getattr(aggregator, "aa_block_size", 1) != 1:
            raise ValueError("paired-cache Euler requires one frame/global pair per step")
        self._previous_frame = None
        self._cache_states = {}
        self._cache_counts = {}

    def attach(self):
        if self._handles or self.stages == 1:
            return self
        super().attach()
        if not self.cache_taps:
            return self
        self._handles.append(self.frame_blocks[self.start-1].register_forward_hook(self._save_previous_frame))
        for index in self.cache_taps:
            self._handles.append(self.frame_blocks[index].register_forward_hook(
                lambda _m, _a, out, index=index: self._update_cache(index, 0, out)))
            # Endpoint proposal must be captured BEFORE the inherited hook replaces
            # the outer global output with h_K. Nested replay outputs are proposals.
            self._handles.append(self.global_blocks[index].register_forward_hook(
                lambda _m, _a, out, index=index: self._update_cache(index, 1, out), prepend=True))
        self._handles.append(self.aggregator.register_forward_hook(self._publish_cache))
        return self

    def _save_previous_frame(self, _module, _args, output):
        self._previous_frame = output

    def _capture_frame(self, module, args, kwargs):
        super()._capture_frame(module, args, kwargs)
        if self._replaying or not self.cache_taps:
            return
        if self._previous_frame is None or self._previous_frame.shape != args[0].shape:
            raise RuntimeError("previous pair's frame output was not captured")
        self._cache_states = {i: [self._previous_frame, args[0]] for i in self.cache_taps}
        self._cache_counts = {i: [0, 0] for i in self.cache_taps}

    def _update_cache(self, index, branch, proposal):
        if index not in self._cache_states:
            raise RuntimeError("cache accumulator was not initialized")
        state = self._cache_states[index][branch].reshape(proposal.shape)
        self._cache_states[index][branch] = state + (proposal-state)/self.stages
        self._cache_counts[index][branch] += 1
        # Return None: observers must not replace backbone activations.

    def _publish_cache(self, _module, _args, output):
        features, patch_start = output
        updated = list(features)
        try:
            for index in self.cache_taps:
                if self._cache_counts.get(index) != [self.stages, self.stages]:
                    raise RuntimeError(f"tap {index}: missing F/G Euler updates")
                original = features[index]
                if original is None or original.shape[-1] % 2:
                    raise RuntimeError(f"tap {index}: invalid native paired feature")
                shape = (*original.shape[:-1], original.shape[-1]//2)
                frame, glob = self._cache_states[index]
                updated[index] = torch.cat((frame.reshape(shape), glob.reshape(shape)), dim=-1)
            return updated, patch_start
        finally:
            self._previous_frame = None
            self._cache_states.clear()
            self._cache_counts.clear()

    def remove(self):
        super().remove()
        self._previous_frame = None
        self._cache_states.clear()
        self._cache_counts.clear()
