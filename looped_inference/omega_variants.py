"""Experimental VGGT-Omega loop strategies built on the released aggregator.

The production Window/K sweep uses :class:`OmegaAlternatingAttentionEulerLoop`.
This controller extends the same damped-Euler endpoint with the orthogonal
design axes needed by the follow-up study: block/layer iteration, pair/frame/
inter-frame units, token-scoped updates, and the paper's one-step-output
anchor blend.
"""

from __future__ import annotations

from types import MethodType
from typing import Any, Callable

import torch


class OmegaLoopVariant:
    """Apply a configurable training-free loop to a VGGT-Omega aggregator.

    ``unit="pair"`` treats ``frame_i -> inter_frame_i`` as one logical layer.
    Block mode replays the complete ``[start, end]`` composition, whereas
    layer mode completes the K-stage integration independently at each pair.
    Split units (``frame`` or ``inter``) deliberately support one index only,
    which gives an unambiguous minimal-block ablation.

    The anchor follows Training-Free Looped Transformers exactly: the ordinary
    one-step output ``g(x0)`` is retained and the final endpoint is
    ``beta * g(x0) + (1 - beta) * F_K(x0)``. ``beta=0`` recovers the existing
    VGGT/VGGT-Omega Window/K implementation.
    """

    MODES = ("block", "layer")
    UNITS = ("pair", "frame", "inter")
    TOKEN_SCOPES = (
        "all", "special", "camera", "register", "patch",
        "patch_register", "patch_camera",
    )

    def __init__(
        self,
        aggregator: torch.nn.Module,
        start: int,
        end: int,
        stages: int = 3,
        *,
        mode: str = "block",
        unit: str = "pair",
        token_scope: str = "all",
        anchor_beta: float = 0.0,
    ) -> None:
        frame_blocks = getattr(aggregator, "frame_blocks", None)
        inter_blocks = getattr(aggregator, "inter_frame_blocks", None)
        attention_types = getattr(aggregator, "inter_frame_attention_types", None)
        if frame_blocks is None or inter_blocks is None or attention_types is None:
            raise TypeError("expected a VGGT-Omega alternating-attention aggregator")
        if not (len(frame_blocks) == len(inter_blocks) == len(attention_types)):
            raise ValueError("Omega logical-layer lists must have equal length")
        if not 0 <= start <= end < len(frame_blocks):
            raise ValueError(f"invalid window [{start}, {end}] for {len(frame_blocks)} layers")
        if stages < 1:
            raise ValueError("stages must be >= 1")
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}: {mode}")
        if unit not in self.UNITS:
            raise ValueError(f"unit must be one of {self.UNITS}: {unit}")
        if token_scope not in self.TOKEN_SCOPES:
            raise ValueError(
                f"token_scope must be one of {self.TOKEN_SCOPES}: {token_scope}"
            )
        if not 0.0 <= anchor_beta <= 1.0:
            raise ValueError("anchor_beta must be in [0, 1]")
        if unit != "pair" and start != end:
            raise ValueError("frame/inter split-unit ablations require start == end")
        if unit != "pair" and mode != "block":
            raise ValueError("layer mode is defined only for pair units")

        cached = set(getattr(aggregator, "cached_layer_indices", ()))
        overlap = cached.intersection(range(start, end + 1))
        if overlap:
            raise ValueError(
                "loop window overlaps cached DPT feature layers: " f"{sorted(overlap)}"
            )

        run_frame = getattr(aggregator, "_run_frame_block", None)
        run_inter = getattr(aggregator, "_run_inter_frame_attention_block", None)
        if not callable(run_frame) or not callable(run_inter):
            raise TypeError("expected callable VGGT-Omega aggregator helpers")

        patch_token_start = getattr(aggregator, "patch_token_start", None)
        if not isinstance(patch_token_start, int) or patch_token_start < 1:
            raise TypeError("expected a positive integer patch_token_start")
        if token_scope in {"register", "patch_register"} and patch_token_start < 2:
            raise ValueError("register token scope requested but no register tokens exist")

        self.aggregator = aggregator
        self.attention_types = tuple(attention_types)
        self.patch_token_start = patch_token_start
        self.start = start
        self.end = end
        self.stages = stages
        self.mode = mode
        self.unit = unit
        self.token_scope = token_scope
        self.anchor_beta = float(anchor_beta)

        self._original_run_frame = run_frame
        self._original_run_inter = run_inter
        self._attached = False
        self._x0: torch.Tensor | None = None
        self._context: tuple[int, int, int, int] | None = None
        self._frame_rope: Any = None

    def attach(self) -> "OmegaLoopVariant":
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
            selected = controller.start <= block_idx <= controller.end

            if controller.unit == "frame" and selected:
                x0 = tokens.reshape(batch_size, num_frames, num_tokens, embed_dim)
                output, _ = controller._original_run_frame(
                    tokens,
                    batch_size,
                    num_frames,
                    num_tokens,
                    embed_dim,
                    block_idx,
                    rope_sincos,
                )
                anchor = output.reshape(batch_size, num_frames, num_tokens, embed_dim)

                def operator(hidden: torch.Tensor) -> torch.Tensor:
                    proposal, _ = controller._original_run_frame(
                        hidden,
                        batch_size,
                        num_frames,
                        num_tokens,
                        embed_dim,
                        block_idx,
                        rope_sincos,
                    )
                    return proposal.reshape_as(anchor)

                hidden = controller._integrate(x0, anchor, operator)
                return hidden.reshape(batch_size * num_frames, num_tokens, embed_dim), hidden

            capture_pair = controller.unit == "pair" and (
                (controller.mode == "block" and block_idx == controller.start)
                or (controller.mode == "layer" and selected)
            )
            if capture_pair:
                controller._x0 = tokens.reshape(
                    batch_size, num_frames, num_tokens, embed_dim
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

        def run_inter_proxy(
            _aggregator: torch.nn.Module,
            tokens: torch.Tensor,
            batch_size: int,
            num_frames: int,
            num_tokens: int,
            embed_dim: int,
            block_idx: int,
            attention_type: str,
        ) -> torch.Tensor:
            selected = controller.start <= block_idx <= controller.end
            x0 = tokens.reshape(batch_size, num_frames, num_tokens, embed_dim)
            output = controller._original_run_inter(
                tokens,
                batch_size,
                num_frames,
                num_tokens,
                embed_dim,
                block_idx,
                attention_type,
            )

            if controller.unit == "inter" and selected:
                anchor = output.reshape_as(x0)

                def operator(hidden: torch.Tensor) -> torch.Tensor:
                    return controller._original_run_inter(
                        hidden,
                        batch_size,
                        num_frames,
                        num_tokens,
                        embed_dim,
                        block_idx,
                        attention_type,
                    ).reshape_as(anchor)

                return controller._integrate(x0, anchor, operator)

            finish_pair = controller.unit == "pair" and (
                (controller.mode == "block" and block_idx == controller.end)
                or (controller.mode == "layer" and selected)
            )
            if not finish_pair:
                return output
            if controller._x0 is None or controller._context is None:
                raise RuntimeError("Omega pair-loop input was not captured")
            anchor = output.reshape_as(controller._x0)
            operator = (
                controller._run_pair_window
                if controller.mode == "block"
                else lambda hidden: controller._run_pair_layer(hidden, block_idx)
            )
            try:
                return controller._integrate(controller._x0, anchor, operator)
            finally:
                controller._clear_call()

        self.aggregator._run_frame_block = MethodType(  # type: ignore[method-assign]
            run_frame_proxy, self.aggregator
        )
        self.aggregator._run_inter_frame_attention_block = MethodType(  # type: ignore[method-assign]
            run_inter_proxy, self.aggregator
        )
        self._attached = True
        return self

    def remove(self) -> None:
        if self._attached:
            self.aggregator._run_frame_block = self._original_run_frame  # type: ignore[method-assign]
            self.aggregator._run_inter_frame_attention_block = self._original_run_inter  # type: ignore[method-assign]
        self._attached = False
        self._clear_call()

    def __enter__(self) -> "OmegaLoopVariant":
        return self.attach()

    def __exit__(self, *_args: Any) -> None:
        self.remove()

    def _run_pair_layer(self, hidden: torch.Tensor, block_idx: int) -> torch.Tensor:
        assert self._context is not None
        batch_size, num_frames, num_tokens, embed_dim = self._context
        hidden, _ = self._original_run_frame(
            hidden,
            batch_size,
            num_frames,
            num_tokens,
            embed_dim,
            block_idx,
            self._frame_rope,
        )
        return self._original_run_inter(
            hidden,
            batch_size,
            num_frames,
            num_tokens,
            embed_dim,
            block_idx,
            self.attention_types[block_idx],
        )

    def _run_pair_window(self, hidden: torch.Tensor) -> torch.Tensor:
        for block_idx in range(self.start, self.end + 1):
            hidden = self._run_pair_layer(hidden, block_idx)
        return hidden

    def _integrate(
        self,
        x0: torch.Tensor,
        anchor: torch.Tensor,
        operator: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        if x0.shape != anchor.shape:
            raise RuntimeError(
                "Omega loop unit changed token shape: "
                f"{tuple(x0.shape)} -> {tuple(anchor.shape)}"
            )
        hidden = self._scope_merge(anchor, x0 + (anchor - x0) / self.stages)
        for _ in range(1, self.stages):
            proposal = operator(hidden)
            candidate = hidden + (proposal - hidden) / self.stages
            hidden = self._scope_merge(anchor, candidate)
        blended = self.anchor_beta * anchor + (1.0 - self.anchor_beta) * hidden
        return self._scope_merge(anchor, blended)

    def _scope_merge(self, anchor: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        if self.token_scope == "all":
            return candidate
        mask = torch.zeros(
            (1, 1, anchor.shape[2], 1),
            dtype=torch.bool,
            device=anchor.device,
        )
        if self.token_scope == "special":
            mask[:, :, : self.patch_token_start] = True
        elif self.token_scope == "camera":
            mask[:, :, :1] = True
        elif self.token_scope == "register":
            mask[:, :, 1 : self.patch_token_start] = True
        elif self.token_scope == "patch":
            mask[:, :, self.patch_token_start :] = True
        elif self.token_scope == "patch_register":
            mask[:, :, 1:] = True
        elif self.token_scope == "patch_camera":
            mask[:, :, :1] = True
            mask[:, :, self.patch_token_start :] = True
        return torch.where(mask, candidate, anchor)

    def _clear_call(self) -> None:
        self._x0 = None
        self._context = None
        self._frame_rope = None
