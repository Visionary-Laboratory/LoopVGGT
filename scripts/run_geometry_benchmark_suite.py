#!/usr/bin/env python3
"""Run DA3 or MapAnything raw or one configured main-method loop."""

from __future__ import annotations

import run_vggt_benchmark_suite as shared


def create_api(options):
    if options.model == "da3":
        from model_adapters.da3 import DA3BenchmarkAPI as API
    else:
        from model_adapters.mapanything import MapAnythingBenchmarkAPI as API
    api = API(options.checkpoint, device=options.device)
    if options.loop_start is not None:
        if options.model == "da3":
            from looped_inference.da3_local_wrapper import DA3LocalEulerLoop
            api.loop = DA3LocalEulerLoop(
                api.model.model.backbone.pretrained,
                options.loop_start, options.loop_end, options.loop_stages).attach()
        else:
            from looped_inference.mapanything_wrapper import MapAnythingEulerLoop
            api.loop = MapAnythingEulerLoop(
                api.model.info_sharing,
                options.loop_start, options.loop_end, options.loop_stages).attach()
    return api


def main(argv: list[str] | None = None) -> None:
    shared.run_suite(shared.parse_args(argv, model="geometry"), api_factory=create_api)


if __name__ == "__main__":
    main()
