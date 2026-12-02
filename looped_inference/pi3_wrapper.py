"""Training-free pair-level looped inference for the original Pi3 decoder."""

from __future__ import annotations

from typing import Any

import torch


class Pi3AlternatingAttentionEulerLoop:
    """Loop complete Pi3 ``frame -> global`` decoder-block pairs.

    Pi3 has 36 physical decoder blocks, alternating frame and global attention,
    hence 18 logical pairs. The final pair is deliberately excluded: Pi3's
    heads concatenate the separate outputs of physical blocks 34 and 35,
    whereas a pair-level Euler state has only one endpoint. Leaving pair 17
    outside the loop preserves the released head interface exactly.

    The ordinary forward supplies stage 1. Every stage uses the same
    ``1 / stages`` damped-Euler update as the VGGT experiments (anchor beta 0).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        start: int,
        end: int,
        stages: int = 3,
    ) -> None:
        decoder = getattr(model, "decoder", None)
        if decoder is None or len(decoder) % 2:
            raise TypeError("expected a Pi3 model with an even-length decoder")
        pair_count = len(decoder) // 2
        last_loopable = pair_count - 2
        if not 0 <= start <= end <= last_loopable:
            raise ValueError(
                f"invalid Pi3 pair window [{start}, {end}]; pair {pair_count - 1} "
                "is reserved for the two-feature prediction-head boundary"
            )
        if stages < 1:
            raise ValueError("stages must be >= 1")

        self.decoder = decoder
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

    def attach(self) -> "Pi3AlternatingAttentionEulerLoop":
        if self._handles or self.stages == 1:
            return self
        frame_start = 2 * self.start
        global_start = frame_start + 1
        global_end = 2 * self.end + 1
        self._handles.append(
            self.decoder[frame_start].register_forward_pre_hook(
                self._capture_frame, with_kwargs=True
            )
        )
        self._handles.append(
            self.decoder[global_start].register_forward_pre_hook(
                self._capture_global, with_kwargs=True
            )
        )
        self._handles.append(
            self.decoder[global_end].register_forward_hook(
                self._finish_window, with_kwargs=True
            )
        )
        return self

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._clear_call()

    def __enter__(self) -> "Pi3AlternatingAttentionEulerLoop":
        return self.attach()

    def __exit__(self, *_args: Any) -> None:
        self.remove()

    @staticmethod
    def _position(args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor | None:
        value = kwargs.get("xpos")
        if value is None and len(args) > 1:
            value = args[1]
        return value

    def _capture_frame(
        self,
        _module: torch.nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        if self._replaying:
            return
        if not args or not isinstance(args[0], torch.Tensor):
            raise RuntimeError("Pi3 frame block did not receive tensor tokens")
        self._x0 = args[0]
        self._frame_shape = args[0].shape
        self._frame_pos = self._position(args, kwargs)

    def _capture_global(
        self,
        _module: torch.nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        if self._replaying:
            return
        if not args or not isinstance(args[0], torch.Tensor):
            raise RuntimeError("Pi3 global block did not receive tensor tokens")
        self._global_shape = args[0].shape
        self._global_pos = self._position(args, kwargs)

    def _run_window(self, hidden: torch.Tensor) -> torch.Tensor:
        assert self._frame_shape is not None
        assert self._global_shape is not None
        for pair in range(self.start, self.end + 1):
            hidden = self.decoder[2 * pair](
                hidden.reshape(self._frame_shape), xpos=self._frame_pos
            )
            hidden = self.decoder[2 * pair + 1](
                hidden.reshape(self._global_shape), xpos=self._global_pos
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
            raise RuntimeError("Pi3 loop window inputs were not captured")
        if self._x0.numel() != output.numel():
            raise RuntimeError("Pi3 loop window changed the number of token elements")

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
