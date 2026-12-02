"""Training-free looped inference for VGGT's alternating-attention backbone."""

from __future__ import annotations

from types import MethodType
from typing import Any

import torch


class AlternatingAttentionEulerLoop:
    """Loop a contiguous sequence of VGGT ``frame -> global`` block pairs.

    The ordinary forward pass supplies Euler stage 1. Subsequent stages reuse
    the same block weights, and every stage applies a ``1 / stages`` damped
    update. Windows containing cached DPT feature layers are rejected because
    those intermediate features would otherwise belong to different stages.
    """

    def __init__(
        self,
        aggregator: torch.nn.Module,
        start: int,
        end: int,
        stages: int = 3,
    ) -> None:
        frame_blocks = getattr(aggregator, "frame_blocks", None)
        global_blocks = getattr(aggregator, "global_blocks", None)
        if frame_blocks is None or global_blocks is None:
            raise TypeError("expected a VGGT aggregator with frame_blocks/global_blocks")
        if len(frame_blocks) != len(global_blocks):
            raise ValueError("frame_blocks and global_blocks must have equal length")
        if not 0 <= start <= end < len(frame_blocks):
            raise ValueError(
                f"invalid window [{start}, {end}] for {len(frame_blocks)} logical layers"
            )
        if stages < 1:
            raise ValueError("stages must be >= 1")

        cached = set(getattr(aggregator, "cached_layer_indices", ()))
        overlap = cached.intersection(range(start, end + 1))
        if overlap:
            raise ValueError(
                "loop window overlaps cached DPT feature layers: "
                f"{sorted(overlap)}"
            )

        self.frame_blocks = frame_blocks
        self.global_blocks = global_blocks
        self.start = start
        self.end = end
        self.stages = stages

        self._handles: list[Any] = []
        self._replaying = False
        self._x0: torch.Tensor | None = None
        self._frame_pos: torch.Tensor | None = None
        self._global_pos: torch.Tensor | None = None
        self._frame_shape: torch.Size | None = None
        self._global_shape: torch.Size | None = None

    def attach(self) -> "AlternatingAttentionEulerLoop":
        if self._handles or self.stages == 1:
            return self
        self._handles.append(
            self.frame_blocks[self.start].register_forward_pre_hook(
                self._capture_frame, with_kwargs=True
            )
        )
        self._handles.append(
            self.global_blocks[self.start].register_forward_pre_hook(
                self._capture_global, with_kwargs=True
            )
        )
        self._handles.append(
            self.global_blocks[self.end].register_forward_hook(
                self._finish_window, with_kwargs=True
            )
        )
        return self

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._clear_call()

    def __enter__(self) -> "AlternatingAttentionEulerLoop":
        return self.attach()

    def __exit__(self, *_args: Any) -> None:
        self.remove()

    def _capture_frame(
        self,
        _module: torch.nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        if self._replaying:
            return
        if not args or not isinstance(args[0], torch.Tensor):
            raise RuntimeError("frame block did not receive tensor tokens")
        self._x0 = args[0]
        self._frame_shape = args[0].shape
        self._frame_pos = kwargs.get("pos")

    def _capture_global(
        self,
        _module: torch.nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        if self._replaying:
            return
        if not args or not isinstance(args[0], torch.Tensor):
            raise RuntimeError("global block did not receive tensor tokens")
        self._global_shape = args[0].shape
        self._global_pos = kwargs.get("pos")

    def _run_window(self, hidden: torch.Tensor) -> torch.Tensor:
        assert self._frame_shape is not None
        assert self._global_shape is not None
        for index in range(self.start, self.end + 1):
            hidden = self.frame_blocks[index](
                hidden.reshape(self._frame_shape), pos=self._frame_pos
            )
            hidden = self.global_blocks[index](
                hidden.reshape(self._global_shape), pos=self._global_pos
            )
        return hidden

    def _finish_window(
        self,
        _module: torch.nn.Module,
        _args: tuple[Any, ...],
        _kwargs: dict[str, Any],
        output: torch.Tensor,
    ) -> torch.Tensor:
        if self._replaying:
            return output
        if self._x0 is None or self._frame_shape is None or self._global_shape is None:
            raise RuntimeError("loop window inputs were not captured")
        if self._x0.numel() != output.numel():
            raise RuntimeError("loop window changed the number of token elements")

        x0 = self._x0.reshape(self._global_shape)
        hidden = x0 + (output - x0) / self.stages
        self._replaying = True
        try:
            for _ in range(1, self.stages):
                proposal = self._run_window(hidden)
                hidden = hidden + (proposal - hidden) / self.stages
        finally:
            self._replaying = False
            self._clear_call()
        return hidden

    def _clear_call(self) -> None:
        self._x0 = None
        self._frame_pos = None
        self._global_pos = None
        self._frame_shape = None
        self._global_shape = None


class OmegaAlternatingAttentionEulerLoop:
    """Loop VGGT-Omega logical layers without modifying vendored source.

    Omega alternates a per-frame block with either full global attention or
    register-only inter-frame attention.  Replaying the aggregator's own
    helper methods preserves both paths exactly.  As with the VGGT wrapper,
    the ordinary pass is stage 1 and every stage uses a ``1 / stages`` damped
    Euler update.
    """

    def __init__(
        self,
        aggregator: torch.nn.Module,
        start: int,
        end: int,
        stages: int = 3,
    ) -> None:
        frame_blocks = getattr(aggregator, "frame_blocks", None)
        inter_frame_blocks = getattr(aggregator, "inter_frame_blocks", None)
        attention_types = getattr(aggregator, "inter_frame_attention_types", None)
        if frame_blocks is None or inter_frame_blocks is None:
            raise TypeError(
                "expected a VGGT-Omega aggregator with "
                "frame_blocks/inter_frame_blocks"
            )
        if attention_types is None:
            raise TypeError("expected VGGT-Omega inter_frame_attention_types")
        if not (
            len(frame_blocks) == len(inter_frame_blocks) == len(attention_types)
        ):
            raise ValueError("Omega logical-layer lists must have equal length")
        if not 0 <= start <= end < len(frame_blocks):
            raise ValueError(
                f"invalid window [{start}, {end}] for {len(frame_blocks)} logical layers"
            )
        if stages < 1:
            raise ValueError("stages must be >= 1")

        cached = set(getattr(aggregator, "cached_layer_indices", ()))
        overlap = cached.intersection(range(start, end + 1))
        if overlap:
            raise ValueError(
                "loop window overlaps cached DPT feature layers: "
                f"{sorted(overlap)}"
            )

        run_frame = getattr(aggregator, "_run_frame_block", None)
        run_inter_frame = getattr(
            aggregator,
            "_run_inter_frame_attention_block",
            None,
        )
        if not callable(run_frame) or not callable(run_inter_frame):
            raise TypeError("expected callable VGGT-Omega aggregator helpers")

        self.aggregator = aggregator
        self.attention_types = tuple(attention_types)
        self.start = start
        self.end = end
        self.stages = stages
        self._original_run_frame = run_frame
        self._original_run_inter_frame = run_inter_frame
        self._attached = False
        self._replaying = False
        self._x0: torch.Tensor | None = None
        self._context: tuple[int, int, int, int] | None = None
        self._frame_rope: Any = None

    def attach(self) -> "OmegaAlternatingAttentionEulerLoop":
        if self._attached or self.stages == 1:
            return self

        controller = self

        def run_frame_proxy(
            _aggregator: torch.nn.Module,
            tokens: torch.Tensor,
            batch_size: int,
            num_frames: int,
            num_tokens: int,
            embed_dim: int,
            block_idx: int,
            rope_sincos: Any,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if not controller._replaying and block_idx == controller.start:
                controller._x0 = tokens.reshape(
                    batch_size,
                    num_frames,
                    num_tokens,
                    embed_dim,
                )
                controller._context = (
                    batch_size,
                    num_frames,
                    num_tokens,
                    embed_dim,
                )
                controller._frame_rope = rope_sincos
            return controller._original_run_frame(
                tokens,
                batch_size,
                num_frames,
                num_tokens,
                embed_dim,
                block_idx,
                rope_sincos,
            )

        def run_inter_frame_proxy(
            _aggregator: torch.nn.Module,
            tokens: torch.Tensor,
            batch_size: int,
            num_frames: int,
            num_tokens: int,
            embed_dim: int,
            block_idx: int,
            attention_type: str,
        ) -> torch.Tensor:
            output = controller._original_run_inter_frame(
                tokens,
                batch_size,
                num_frames,
                num_tokens,
                embed_dim,
                block_idx,
                attention_type,
            )
            if controller._replaying or block_idx != controller.end:
                return output
            return controller._finish_window(output)

        self.aggregator._run_frame_block = MethodType(  # type: ignore[method-assign]
            run_frame_proxy,
            self.aggregator,
        )
        self.aggregator._run_inter_frame_attention_block = MethodType(  # type: ignore[method-assign]
            run_inter_frame_proxy,
            self.aggregator,
        )
        self._attached = True
        return self

    def remove(self) -> None:
        if self._attached:
            self.aggregator._run_frame_block = self._original_run_frame  # type: ignore[method-assign]
            self.aggregator._run_inter_frame_attention_block = (  # type: ignore[method-assign]
                self._original_run_inter_frame
            )
        self._attached = False
        self._clear_call()

    def __enter__(self) -> "OmegaAlternatingAttentionEulerLoop":
        return self.attach()

    def __exit__(self, *_args: Any) -> None:
        self.remove()

    def _run_window(self, hidden: torch.Tensor) -> torch.Tensor:
        assert self._context is not None
        batch_size, num_frames, num_tokens, embed_dim = self._context
        for block_idx in range(self.start, self.end + 1):
            hidden, _frame_tokens = self._original_run_frame(
                hidden,
                batch_size,
                num_frames,
                num_tokens,
                embed_dim,
                block_idx,
                self._frame_rope,
            )
            hidden = self._original_run_inter_frame(
                hidden,
                batch_size,
                num_frames,
                num_tokens,
                embed_dim,
                block_idx,
                self.attention_types[block_idx],
            )
        return hidden

    def _finish_window(self, output: torch.Tensor) -> torch.Tensor:
        if self._x0 is None or self._context is None:
            raise RuntimeError("Omega loop window input was not captured")
        if self._x0.shape != output.shape:
            raise RuntimeError(
                "Omega loop window changed token shape: "
                f"{tuple(self._x0.shape)} -> {tuple(output.shape)}"
            )

        hidden = self._x0 + (output - self._x0) / self.stages
        self._replaying = True
        try:
            for _ in range(1, self.stages):
                proposal = self._run_window(hidden)
                hidden = hidden + (proposal - hidden) / self.stages
        finally:
            self._replaying = False
            self._clear_call()
        return hidden

    def _clear_call(self) -> None:
        self._x0 = None
        self._context = None
        self._frame_rope = None
