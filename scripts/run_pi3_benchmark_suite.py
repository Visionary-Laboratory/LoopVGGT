#!/usr/bin/env python3
"""Run Pi3 raw or one configured loop with native Pi3 geometry evaluation."""

from __future__ import annotations

import run_vggt_benchmark_suite as shared


def create_api(options):
    import torch
    from model_adapters.pi3 import Pi3BenchmarkAPI

    api = Pi3BenchmarkAPI(options.checkpoint, options.device, getattr(torch, options.dtype),
                          preprocess_workers=options.preprocess_workers, save_workers=options.save_workers)
    if options.loop_start is not None:
        from looped_inference.pi3_wrapper import Pi3AlternatingAttentionEulerLoop
        api.loop = Pi3AlternatingAttentionEulerLoop(
            api.model, options.loop_start, options.loop_end, options.loop_stages).attach()
    return api


def main(argv: list[str] | None = None) -> None:
    shared.run_suite(shared.parse_args(argv, model="pi3"), api_factory=create_api)


if __name__ == "__main__":
    main()
