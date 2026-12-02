"""Run raw and looped VGGT on the bundled demo scenes (DyCheck backpack or ETH3D terrains)."""
import argparse
from contextlib import nullcontext
from functools import partial
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from matplotlib import colormaps, font_manager
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
from run_benchmark import VGGTBenchmarkAPI
from run_omega_benchmark import _depth_metrics, vggt_depth_target
from looped_inference import AlternatingAttentionEulerLoop
from vggt.utils.load_fn import load_and_preprocess_images


def render_backpack_comparisons(images, targets, depths, scores, output):
    frames = []
    cmap = colormaps["inferno"].with_extremes(bad="lightgrey")
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size=15)
    for index in sorted(range(len(images)), key=lambda i: images[i].stem):
        image = images[index]
        with Image.open(image) as rgb:
            gt = vggt_depth_target(targets[image.stem], rgb.width, rgb.height)
        valid = np.isfinite(gt) & (gt > 0) & (gt < 3)
        pixels = load_and_preprocess_images([str(image)], mode="crop")[0]
        rgb = Image.fromarray(pixels.mul(255).round().byte().permute(1, 2, 0).numpy())
        panels = [("Input RGB", rgb)]
        for mode in ("raw", "loop"):
            pred = cv2.resize(depths[mode][index], gt.shape[::-1], interpolation=cv2.INTER_CUBIC)
            aligned = pred * scores[mode]["scale"] + scores[mode]["shift"]
            error = np.full_like(gt, np.nan)
            error[valid] = np.abs(aligned[valid] - gt[valid]) / gt[valid]
            heatmap = Image.fromarray(cmap(np.clip(error / 0.10, 0, 1), bytes=True)).convert("RGB")
            panels.append((f"{mode.title()}  |  frame AbsRel {error[valid].mean():.4f}", heatmap))

        frame = Image.new("RGB", (840, 361), "white")
        draw = ImageDraw.Draw(frame)
        draw.text((8, 5), f"VGGT  /  DyCheck backpack  /  {image.stem}", font=font, fill="black")
        for col, (title, panel) in enumerate(panels):
            x = 280 * col + 8
            draw.text((x, 34), title, font=font, fill="black")
            frame.paste(panel.resize((264, 264), Image.Resampling.LANCZOS), (x, 60))
        draw.text((8, 333), "Relative depth error: black = 0%, yellow = 10% or higher, grey = no valid depth.",
                  font=font, fill="black")
        frames.append(frame)
        if image.stem == "0_00015":
            frame.save(output / "comparison.png")
    frames[0].save(output / "comparison.gif", save_all=True, append_images=frames[1:],
                   duration=650, loop=0, disposal=2)


def run_backpack(args, cfg):
    scene = HERE / "backpack"
    frame_ids = json.loads((scene / "frames.json").read_text())
    images = [scene / "rgb" / f"{name}.png" for name in frame_ids]
    with np.load(scene / "depth.npz", allow_pickle=False) as archive:
        targets = {name: archive[name] for name in frame_ids}
    api = VGGTBenchmarkAPI(args.checkpoint, args.device, torch.bfloat16)
    depths, scores = {}, {}
    try:
        with TemporaryDirectory(dir=args.output_dir) as tmp:
            for mode in ("raw", "loop"):
                window = AlternatingAttentionEulerLoop(api.model.aggregator, cfg["start"], cfg["end"], cfg["K"]) if mode == "loop" else nullcontext()
                with window:
                    dest = Path(tmp) / mode
                    api.inference([str(p) for p in images], export_dir=dest)
                    api.flush()
                with np.load(dest / "exports/mini_npz/results.npz") as prediction:
                    depths[mode] = prediction["depth"]
    finally:
        api.close()
    readers = [partial(targets.__getitem__, name) for name in frame_ids]
    for mode, depth in depths.items():
        score = _depth_metrics(depth, readers, images, max_depth=3.0, post_clip_max=None)
        scores[mode] = score
        print(f"{mode:4}  AbsRel {score['abs_rel']:.4f}  delta < 1.25 {score['delta_1.25']:.4f}")
    (args.output_dir / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    render_backpack_comparisons(images, targets, depths, scores, args.output_dir)
    print(f"Saved metrics.json, comparison.png and comparison.gif in {args.output_dir.resolve()}")


def _unproject_cloud(depths, intrinsics, extrinsics, images_rgb):
    """Unproject all per-view depth maps into one world-space RGB point cloud."""
    n, h, w = depths.shape
    ys, xs = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    pts_list, cols_list = [], []
    for i in range(n):
        z = depths[i].astype(np.float32)
        valid = np.isfinite(z) & (z > 1e-4)
        if not np.any(valid):
            continue
        k = intrinsics[i].astype(np.float32)
        e = extrinsics[i].astype(np.float32)
        u, v, zv = xs[valid], ys[valid], z[valid]
        cam = np.stack([(u - k[0, 2]) * zv / k[0, 0], (v - k[1, 2]) * zv / k[1, 1], zv], axis=-1)
        pts_list.append((cam - e[:3, 3]) @ e[:3, :3])
        cols_list.append(images_rgb[i][valid])
    return np.concatenate(pts_list, axis=0), np.concatenate(cols_list, axis=0)


@torch.inference_mode()
def _render_cloud_view(pts_np, cols_np, ext, intri, width, height, device, scale_factor=2):
    """Render a dense RGB point cloud from camera (ext, intri) via GPU z-buffered splatting."""
    rw, rh = width * scale_factor, height * scale_factor
    pts = torch.from_numpy(pts_np).to(device=device, dtype=torch.float32)
    cols = torch.from_numpy(cols_np).to(device=device, dtype=torch.uint8)
    rot = torch.from_numpy(ext[:3, :3]).to(device=device, dtype=torch.float32)
    trans = torch.from_numpy(ext[:3, 3]).to(device=device, dtype=torch.float32)
    cam = pts @ rot.T + trans
    z = cam[:, 2]
    in_front = z > 1e-3
    cam, cols, z = cam[in_front], cols[in_front], z[in_front]

    fx = float(intri[0, 0]) * scale_factor
    fy = float(intri[1, 1]) * scale_factor
    cx = float(intri[0, 2]) * scale_factor
    cy = float(intri[1, 2]) * scale_factor
    u = torch.round(cam[:, 0] * (fx / z) + cx).to(torch.int64)
    v = torch.round(cam[:, 1] * (fy / z) + cy).to(torch.int64)
    in_bounds = (u >= 0) & (u < rw) & (v >= 0) & (v < rh)
    u, v, z, cols = u[in_bounds], v[in_bounds], z[in_bounds], cols[in_bounds]

    du = torch.tensor([0, 1, 0, 1], device=device, dtype=torch.int64)
    dv = torch.tensor([0, 0, 1, 1], device=device, dtype=torch.int64)
    us = (u[:, None] + du[None, :]).clamp_(0, rw - 1).reshape(-1)
    vs = (v[:, None] + dv[None, :]).clamp_(0, rh - 1).reshape(-1)
    zs = z[:, None].expand(-1, 4).reshape(-1)
    cs = cols[:, None, :].expand(-1, 4, 3).reshape(-1, 3)

    order = torch.argsort(zs, descending=True)
    canvas = torch.full((rh * rw, 3), 245, device=device, dtype=torch.uint8)
    canvas[vs[order] * rw + us[order]] = cs[order]
    return Image.fromarray(canvas.view(rh, rw, 3).cpu().numpy())


def render_terrains_comparison(images_rgb, frame_ids, preds, scores, cfg, device, output):
    """Render side-by-side Raw vs Loop 3D RGB point clouds for DSC_0614 and DSC_0658."""
    from depth_anything_3.utils.pose_align import align_poses_umeyama

    _, h, w, _ = images_rgb.shape
    raw_ext = preds["raw"]["extrinsics"]
    raw_intri = preds["raw"]["intrinsics"]
    loop_ext = preds["loop"]["extrinsics"]
    loop_intri = preds["loop"]["intrinsics"]

    _, _, loop_to_raw_scale, loop_ext_in_raw = align_poses_umeyama(
        raw_ext.copy(), loop_ext.copy(), return_aligned=True, ransac=False
    )
    raw_pts, raw_cols = _unproject_cloud(preds["raw"]["depth"], raw_intri, raw_ext, images_rgb)
    loop_pts, loop_cols = _unproject_cloud(
        preds["loop"]["depth"] * float(loop_to_raw_scale), loop_intri, loop_ext_in_raw, images_rgb
    )

    views = [frame_ids.index("DSC_0614"), frame_ids.index("DSC_0658")]
    panel_w, panel_h = 740, 500
    pad_x, gap_x, gap_y = 18, 18, 16
    pad_top, pad_bot = 52, 42
    canvas_w = 2 * pad_x + 2 * panel_w + gap_x
    canvas_h = pad_top + len(views) * panel_h + (len(views) - 1) * gap_y + pad_bot

    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)
    font_bold = ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), size=23)
    font_foot = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size=18)

    r_auc30 = scores["raw"]["pose"]["auc30"] * 100.0
    l_auc30 = scores["loop"]["pose"]["auc30"] * 100.0
    r_dist = scores["raw"]["reconstruction"]["overall"]
    l_dist = scores["loop"]["reconstruction"]["overall"]

    draw.text(
        (pad_x + panel_w // 2, pad_top // 2),
        f"Raw (VGGT)  |  AUC@30° {r_auc30:.2f}",
        font=font_bold, fill=(25, 25, 25), anchor="mm",
    )
    draw.text(
        (pad_x + panel_w + gap_x + panel_w // 2, pad_top // 2),
        f"LoopVGGT ([{cfg['start']}, {cfg['end']}], K = {cfg['K']})  |  AUC@30° {l_auc30:.2f}",
        font=font_bold, fill=(15, 118, 110), anchor="mm",
    )

    for row, vi in enumerate(views):
        y = pad_top + row * (panel_h + gap_y)
        raw_img = _render_cloud_view(raw_pts, raw_cols, raw_ext[vi], raw_intri[vi], w, h, device).resize((panel_w, panel_h), Image.Resampling.LANCZOS)
        loop_img = _render_cloud_view(loop_pts, loop_cols, raw_ext[vi], raw_intri[vi], w, h, device).resize((panel_w, panel_h), Image.Resampling.LANCZOS)
        canvas.paste(raw_img, (pad_x, y))
        canvas.paste(loop_img, (pad_x + panel_w + gap_x, y))

    dist_drop = 100.0 * (r_dist - l_dist) / r_dist
    footer = (
        f"ETH3D terrains ({len(frame_ids)} views, {len(raw_pts) / 1e6:.2f}M RGB pts; top: DSC_0614, bottom: DSC_0658)  |  "
        f"Overall 3D distance: {r_dist:.3f} → {l_dist:.3f} m (−{dist_drop:.1f}%)"
    )
    draw.text((canvas_w // 2, canvas_h - pad_bot // 2), footer, font=font_foot, fill=(50, 50, 50), anchor="mm")
    canvas.save(output / "comparison.png")


def run_terrains(args, cfg):
    import open3d as o3d
    from depth_anything_3.bench.utils import (
        compute_pose,
        create_tsdf_volume,
        evaluate_3d_reconstruction,
        fuse_depth_to_tsdf,
        sample_points_from_mesh,
    )
    from depth_anything_3.utils.constants import (
        ETH3D_DOWN_SAMPLE,
        ETH3D_EVAL_THRESHOLD,
        ETH3D_MAX_DEPTH,
        ETH3D_SAMPLING_NUMBER,
        ETH3D_SDF_TRUNC,
        ETH3D_VOXEL_LENGTH,
    )
    from depth_anything_3.utils.pose_align import align_poses_umeyama

    scene = HERE / "terrains"
    frame_ids = json.loads((scene / "frames.json").read_text())
    images = [scene / "rgb" / f"{name}.png" for name in frame_ids]
    images_rgb = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in images], axis=0)
    with np.load(scene / "gt.npz", allow_pickle=False) as gt:
        gt_ext = gt["extrinsics"]
        valid_masks = gt["valid_masks"]
        mesh_verts = gt["mesh_vertices"]
        mesh_tris = gt["mesh_triangles"]

    gt_mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(mesh_verts.astype(np.float64)),
        o3d.utility.Vector3iVector(mesh_tris.astype(np.int32)),
    )
    gt_pcd = sample_points_from_mesh(gt_mesh, ETH3D_SAMPLING_NUMBER)

    api = VGGTBenchmarkAPI(args.checkpoint, args.device, torch.bfloat16)
    preds, scores = {}, {}
    try:
        with TemporaryDirectory(dir=args.output_dir) as tmp:
            for mode in ("raw", "loop"):
                window = AlternatingAttentionEulerLoop(api.model.aggregator, cfg["start"], cfg["end"], cfg["K"]) if mode == "loop" else nullcontext()
                with window:
                    dest = Path(tmp) / mode
                    api.inference([str(p) for p in images], export_dir=dest)
                    api.flush()
                with np.load(dest / "exports/mini_npz/results.npz") as prediction:
                    preds[mode] = {
                        "depth": prediction["depth"].copy(),
                        "extrinsics": prediction["extrinsics"].copy(),
                        "intrinsics": prediction["intrinsics"].copy(),
                    }
    finally:
        api.close()

    for mode in ("raw", "loop"):
        pred = preds[mode]
        p_ext44 = np.broadcast_to(np.eye(4, dtype=np.float32), (len(images), 4, 4)).copy()
        p_ext44[:, :3, :4] = pred["extrinsics"][:, :3, :4]
        pose_metrics = {
            k: float(v) for k, v in compute_pose(
                torch.from_numpy(p_ext44).double(), torch.from_numpy(gt_ext).double()
            ).items()
        }
        _, _, scale, aligned_ext = align_poses_umeyama(
            gt_ext.copy(), pred["extrinsics"].copy(), return_aligned=True, ransac=True, random_state=42
        )
        depths = pred["depth"].copy()
        depths[~valid_masks | ~np.isfinite(depths)] = 0.0
        depths = depths * float(scale)
        vol = create_tsdf_volume(voxel_length=ETH3D_VOXEL_LENGTH, sdf_trunc=ETH3D_SDF_TRUNC)
        mesh = fuse_depth_to_tsdf(vol, depths, images_rgb, pred["intrinsics"], aligned_ext, max_depth=ETH3D_MAX_DEPTH)
        pcd = sample_points_from_mesh(mesh, ETH3D_SAMPLING_NUMBER)
        o3d.io.write_point_cloud(str(args.output_dir / f"{mode}.ply"), pcd)
        recon_metrics = {
            k: float(v) for k, v in evaluate_3d_reconstruction(
                pcd, gt_pcd, threshold=ETH3D_EVAL_THRESHOLD, down_sample=ETH3D_DOWN_SAMPLE
            ).items()
        }
        scores[mode] = {
            "pose": pose_metrics,
            "reconstruction": recon_metrics,
            "scale": float(scale),
        }
        print(
            f"{mode:4}  AUC@3 {pose_metrics['auc03']*100:5.2f}  "
            f"AUC@30 {pose_metrics['auc30']*100:5.2f}  "
            f"Overall {recon_metrics['overall']:.4f} m "
            f"(Acc {recon_metrics['acc']:.4f}, Comp {recon_metrics['comp']:.4f}, F1 {recon_metrics['fscore']*100:5.2f})"
        )

    (args.output_dir / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    render_terrains_comparison(images_rgb, frame_ids, preds, scores, cfg, torch.device(args.device), args.output_dir)
    print(f"Saved metrics.json, comparison.png, raw.ply and loop.ply in {args.output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=("backpack", "terrains"), default="backpack",
                        help="bundled demo scene to run (default: backpack)")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/VGGT-1B.pt")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="output directory (default: outputs/<scene>)")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = ROOT / "outputs" / args.scene
    if not args.checkpoint.is_file():
        parser.error("download the weights with: python scripts/download_checkpoints.py --model vggt")
    if not torch.cuda.is_available():
        parser.error("the demo requires a CUDA-capable NVIDIA GPU with bfloat16 support")
    torch.cuda.set_device(args.device)
    torch.manual_seed(0)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "configs/main.json").read_text())["models"]["vggt"]
    if args.scene == "backpack":
        run_backpack(args, cfg)
    else:
        run_terrains(args, cfg)


if __name__ == "__main__":
    main()
