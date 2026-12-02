#!/usr/bin/env python3
"""Run raw or one configured loop on the supported benchmark tasks.

Load the model once, evaluate each task, validate its results, then remove its
large predictions. GPU evaluators temporarily move the model to CPU so that a
single NVIDIA GPU is sufficient without retaining predictions for the suite.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@dataclass(frozen=True)
class Task:
    name: str
    kind: str
    dataset: str
    mode_or_metrics: str
    sampling: str | None = None
    max_frames: int | None = None
    cpu_eval: bool = False


TASKS = {task.name: task for task in (
    Task("da3-hiroom", "da3", "hiroom", "pose_recon", cpu_eval=True),
    Task("da3-eth3d", "da3", "eth3d", "pose_recon", cpu_eval=True),
    Task("da3-dtu64", "da3", "dtu64", "pose", max_frames=64, cpu_eval=True),
    Task("da3-dtu49", "da3", "dtu", "recon_unposed", max_frames=49),
    Task("da3-7scenes", "da3", "7scenes", "pose_recon", cpu_eval=True),
    Task("da3-scannetpp", "da3", "scannetpp", "pose_recon", cpu_eval=True),
    Task("omega-7scenes", "omega", "7scenes", "both", "pi3_random_order"),
    Task("omega-7scenes-depth", "omega", "7scenes", "depth", "pi3_random_order"),
    Task("omega-nrgbd", "omega", "nrgbd", "both", "pi3_random_order"),
    Task("omega-eth3d", "omega", "eth3d", "both", "pi3_random_order"),
    Task("omega-eth3d-legacy-depth", "omega", "eth3d", "depth", "legacy_sorted"),
    Task("omega-dycheck", "omega", "dycheck", "both", "pi3_random_order"),
    Task("omega-sintel", "omega", "sintel", "both", "pi3_random_order"),
    Task("omega-tum-dynamic", "omega", "tum_dynamic", "both", "pi3_random_order"),
)}
RAW_TASKS = (
    "da3-hiroom", "da3-eth3d", "da3-dtu64", "da3-dtu49", "da3-7scenes",
    "da3-scannetpp", "omega-7scenes", "omega-nrgbd", "omega-eth3d-legacy-depth",
    "omega-dycheck", "omega-sintel", "omega-tum-dynamic",
)
LOOP_TASKS = tuple("omega-7scenes-depth" if t == "omega-7scenes" else t for t in RAW_TASKS)
VGGT_OMEGA_TASKS = (
    "omega-7scenes", "omega-nrgbd", "omega-eth3d", "omega-dycheck",
    "omega-sintel", "omega-tum-dynamic",
)


def parse_args(argv: list[str] | None = None, *, model: str | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    if model is None:
        parser.add_argument("--model", choices=("vggt", "vggt-omega"), default="vggt")
    elif model == "geometry":
        parser.add_argument("--model", choices=("da3", "mapanything"), required=True)
    else:
        parser.set_defaults(model=model)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="weight file, or checkpoint directory for DA3/MapAnything")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--task", action="append", choices=tuple(TASKS), help="repeat to select tasks")
    parser.add_argument("--scene", action="append", help="repeat to select smoke-test scenes")
    parser.add_argument("--eth3d-support-root", type=Path)
    parser.add_argument("--loop-start", type=int)
    parser.add_argument("--loop-end", type=int)
    parser.add_argument("--loop-stages", type=int)
    parser.add_argument("--loop-mode", choices=("block",), default="block")
    parser.add_argument("--loop-unit", choices=("pair",), default="pair")
    parser.add_argument("--token-scope", choices=("patch",), default=None)
    parser.add_argument("--anchor-beta", type=float)
    parser.add_argument("--num-fusion-workers", type=int, default=1)
    parser.add_argument("--num-metric-workers", type=int, default=4)
    parser.add_argument("--preprocess-workers", type=int, default=8)
    parser.add_argument("--save-workers", type=int, default=2)
    parser.add_argument("--keep-artifacts", action="store_true", help="retain task prediction files")
    parser.add_argument("--dry-run", action="store_true", help="print task and evaluation plan without loading dependencies")
    return parser.parse_args(argv)


def selected_tasks(options: argparse.Namespace) -> list[Task]:
    defaults = VGGT_OMEGA_TASKS if options.model == "vggt-omega" else (
        LOOP_TASKS if options.loop_start is not None else RAW_TASKS)
    names = options.task or defaults
    allowed = set(VGGT_OMEGA_TASKS) if options.model == "vggt-omega" else set(RAW_TASKS + LOOP_TASKS)
    if len(set(names)) != len(names) or not set(names) <= allowed:
        raise ValueError(f"duplicate or unsupported tasks for {options.model}: {names}")
    return [TASKS[name] for name in names]


def validate_options(options: argparse.Namespace) -> list[Task]:
    loop = (options.loop_start, options.loop_end, options.loop_stages)
    if any(value is not None for value in loop):
        if not all(value is not None for value in loop):
            raise ValueError("--loop-start, --loop-end and --loop-stages must be set together")
        if not 0 <= options.loop_start <= options.loop_end or options.loop_stages < 1:
            raise ValueError("loop must satisfy 0 <= start <= end and stages >= 1")
    if options.model == "vggt-omega":
        options.token_scope = options.token_scope or "patch"
        options.anchor_beta = 0.125 if options.anchor_beta is None else options.anchor_beta
    else:
        if options.token_scope not in (None, "all") or options.anchor_beta not in (None, 0.0):
            raise ValueError("--token-scope and --anchor-beta are specific to VGGT-Omega")
        options.token_scope, options.anchor_beta = "all", 0.0
    if not 0 <= options.anchor_beta <= 1:
        raise ValueError("--anchor-beta must be in [0,1]")
    if options.model in ("da3", "mapanything", "vggt-omega") and options.dtype != "bfloat16":
        raise ValueError(f"{options.model}'s native benchmark protocol requires --dtype bfloat16")
    for name in ("num_fusion_workers", "num_metric_workers", "preprocess_workers"):
        if getattr(options, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if options.save_workers < 0:
        raise ValueError("--save-workers must be non-negative")
    for name in ("checkpoint", "data_root", "output_root", "eth3d_support_root"):
        value = getattr(options, name)
        if value is not None:
            setattr(options, name, value.expanduser().resolve())
    tasks = selected_tasks(options)
    if options.scene:
        from validate_results import DA3_TASKS, OMEGA_TASKS
        for task in tasks:
            scenes = DA3_TASKS[task.name][0][1] if task.kind == "da3" else OMEGA_TASKS[task.name]["scenes"]
            if len(set(options.scene)) != len(options.scene) or not set(options.scene) <= set(scenes):
                raise ValueError(f"scene subset {options.scene} does not match {task.name}; select the corresponding --task")
    return tasks


def da3_modes(task: Task) -> tuple[str, ...]:
    return ("pose", "recon_unposed") if task.mode_or_metrics == "pose_recon" else (task.mode_or_metrics,)


def common_argv(options: argparse.Namespace) -> list[str]:
    checkpoint = options.checkpoint
    if options.model in ("da3", "mapanything"):
        checkpoint = checkpoint / "model.safetensors"
    argv = ["--checkpoint", str(checkpoint), "--data-root", str(options.data_root),
            "--device", options.device, "--dtype", options.dtype,
            "--preprocess-workers", str(options.preprocess_workers),
            "--save-workers", str(options.save_workers)]
    for scene in options.scene or []:
        argv += ["--scene", scene]
    return argv


def da3_argv(task: Task, work: Path, options: argparse.Namespace, mode: str, phase: str) -> list[str]:
    argv = ["--dataset", task.dataset, "--mode", mode, "--work-dir", str(work),
            *common_argv(options), "--num-fusion-workers", str(options.num_fusion_workers),
            "--num-metric-workers", str(options.num_metric_workers)]
    if task.max_frames is not None:
        argv += ["--max-frames", str(task.max_frames)]
    if options.eth3d_support_root is not None:
        argv += ["--eth3d-support-root", str(options.eth3d_support_root)]
    argv.append("--infer-only" if phase == "infer" else "--eval-only")
    return argv


def omega_argv(task: Task, work: Path, options: argparse.Namespace, phase: str) -> list[str]:
    return ["--dataset", task.dataset, "--sampling", task.sampling or "pi3_random_order",
            "--metrics", task.mode_or_metrics, "--work-dir", str(work), *common_argv(options),
            "--infer-only" if phase == "infer" else "--eval-only"]


def create_api(options: argparse.Namespace):
    import torch
    if options.model == "vggt-omega":
        from model_adapters.vggt_omega import VGGTOmegaBenchmarkAPI as API
    else:
        from run_benchmark import VGGTBenchmarkAPI as API
    api = API(options.checkpoint, options.device, getattr(torch, options.dtype),
              preprocess_workers=options.preprocess_workers, save_workers=options.save_workers)
    if options.loop_start is not None:
        if options.model == "vggt-omega":
            from looped_inference.omega_variants import OmegaLoopVariant
            api.loop = OmegaLoopVariant(
                api.model.aggregator, options.loop_start, options.loop_end, options.loop_stages,
                mode=options.loop_mode, unit=options.loop_unit,
                token_scope=options.token_scope, anchor_beta=options.anchor_beta).attach()
        else:
            from looped_inference.wrapper import AlternatingAttentionEulerLoop
            api.loop = AlternatingAttentionEulerLoop(
                api.model.aggregator, options.loop_start, options.loop_end, options.loop_stages).attach()
    return api


def infer_task(task: Task, work: Path, options: argparse.Namespace, api) -> None:
    if options.model == "pi3":
        api.configure_output(include_points=task.kind == "da3" and "recon" in task.mode_or_metrics,
                             image_width=518 if task.kind == "da3" else 512)
    elif options.model == "mapanything":
        api.include_points = task.kind == "da3" and "recon" in task.mode_or_metrics
    if task.kind == "da3":
        import run_benchmark
        run_benchmark.main(da3_argv(task, work, options, da3_modes(task)[0], "infer"), api=api)
    else:
        import run_omega_benchmark
        run_omega_benchmark.main(omega_argv(task, work, options, "infer"), api=api)
    api.flush()


def eval_commands(task: Task, work: Path, options: argparse.Namespace) -> list[list[str]]:
    if task.kind == "omega":
        return [[sys.executable, "-B", str(SCRIPT_DIR / "run_omega_benchmark.py"),
                 *omega_argv(task, work, options, "eval")]]
    commands = []
    for mode in da3_modes(task):
        if options.model in ("pi3", "mapanything") and mode == "recon_unposed":
            command = [sys.executable, "-B", str(SCRIPT_DIR / "run_pi3_reconstruction.py"),
                       "--dataset", task.dataset, "--work-dir", str(work),
                       "--data-root", str(options.data_root), "--max-frames", str(task.max_frames or 100)]
            if options.model == "pi3" and task.dataset in ("eth3d", "7scenes", "scannetpp"):
                command.append("--pi3-gt-sampling")
            for scene in options.scene or []:
                command += ["--scene", scene]
            if options.eth3d_support_root is not None:
                command += ["--eth3d-support-root", str(options.eth3d_support_root)]
        else:
            command = [sys.executable, "-B", str(SCRIPT_DIR / "run_benchmark.py"),
                       *da3_argv(task, work, options, mode, "eval")]
        commands.append(command)
    return commands


def cpu_evaluation(task: Task, options: argparse.Namespace) -> bool:
    return task.cpu_eval or (options.model in ("pi3", "mapanything") and task.kind == "da3")


def run_eval(task: Task, work: Path, options: argparse.Namespace) -> None:
    env = dict(os.environ, DA3_BENCH_KDTREE_WORKERS=str(options.num_metric_workers))
    if cpu_evaluation(task, options):
        env["CUDA_VISIBLE_DEVICES"] = ""
    for command in eval_commands(task, work, options):
        subprocess.run(command, check=True, env=env)


def cleanup(work: Path) -> None:
    for pattern in ("*.npz", "*.ply"):
        for path in work.rglob(pattern):
            path.unlink()


def run_suite(options: argparse.Namespace, api_factory=create_api) -> None:
    tasks = validate_options(options)
    if options.dry_run:
        print(json.dumps({
            "model": options.model, "mode": "loop" if options.loop_start is not None else "raw",
            "loop": {key: getattr(options, key) for key in ("loop_start", "loop_end", "loop_stages", "loop_mode", "loop_unit", "token_scope", "anchor_beta")},
            "tasks": [task.name for task in tasks], "scenes": options.scene,
            "output_root": str(options.output_root),
            "evaluators": {task.name: eval_commands(task, options.output_root / task.name, options) for task in tasks},
        }, indent=2))
        return
    if not options.data_root.is_dir():
        raise FileNotFoundError(options.data_root)
    if options.model in ("da3", "mapanything"):
        if not options.checkpoint.is_dir():
            raise ValueError("DA3/MapAnything --checkpoint must be a directory containing config.json and model.safetensors")
        for filename in ("config.json", "model.safetensors"):
            if not (options.checkpoint / filename).is_file():
                raise FileNotFoundError(options.checkpoint / filename)
    if options.model not in ("da3", "mapanything") and not options.checkpoint.is_file():
        raise FileNotFoundError(options.checkpoint)
    from runtime_state import build_manifest, ensure_manifest, is_complete, mark_complete, run_lock, write_json
    from validate_results import required_files
    with run_lock(options.output_root):
        run_identity = ensure_manifest(options.output_root, build_manifest(options, tasks))
        pending = [task for task in tasks if not is_complete(options.output_root / task.name, task.name, run_identity, options)]
        if pending:
            (options.output_root / "run_complete.json").unlink(missing_ok=True)
            import torch
            if not options.device.startswith("cuda") or not torch.cuda.is_available():
                raise RuntimeError("benchmark inference requires one NVIDIA CUDA GPU")
            if options.dtype == "bfloat16":
                with torch.cuda.device(options.device):
                    if not torch.cuda.is_bf16_supported():
                        raise RuntimeError("selected GPU does not support bfloat16")
            started = time.perf_counter()
            api = api_factory(options)
            print(f"[suite] model loaded seconds={time.perf_counter() - started:.3f}", flush=True)
            try:
                for task in pending:
                    work = options.output_root / task.name
                    work.mkdir(parents=True, exist_ok=True)
                    # Partial tasks are rerun with the same recorded identity.
                    # Removing partial metric files avoids evaluator cache reuse.
                    cleanup(work)
                    for relative in required_files(task.name):
                        (work / relative).unlink(missing_ok=True)
                    task_started = time.perf_counter()
                    print(f"[suite] infer {task.name}", flush=True)
                    try:
                        infer_task(task, work, options, api)
                        offloaded = not cpu_evaluation(task, options)
                        if offloaded:
                            api.model.to("cpu")
                            gc.collect()
                            torch.cuda.empty_cache()
                        print(f"[suite] evaluate {task.name}", flush=True)
                        run_eval(task, work, options)
                        mark_complete(work, task.name, run_identity, options)
                        if offloaded:
                            api.model.to(options.device)
                        print(f"[suite] complete {task.name} seconds={time.perf_counter() - task_started:.3f}", flush=True)
                    finally:
                        if not options.keep_artifacts:
                            cleanup(work)
            finally:
                loop = getattr(api, "loop", None)
                if loop is not None:
                    loop.remove()
                api.close()
                del api
                gc.collect()
                torch.cuda.empty_cache()
        write_json(options.output_root / "run_complete.json", {
            "identity": run_identity, "model": options.model,
            "tasks": [task.name for task in tasks], "smoke_only": bool(options.scene),
        })
        print(f"[suite] complete tasks={len(tasks)} resumed={len(tasks) - len(pending)}", flush=True)


def main(argv: list[str] | None = None) -> None:
    run_suite(parse_args(argv))


if __name__ == "__main__":
    main()
