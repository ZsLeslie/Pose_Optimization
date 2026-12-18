"""Optimize a side camera trajectory using visual and laser constraints in metric BA."""
import argparse
import os
from pathlib import Path

# Small dense 3x3 blocks are faster without a thread pool per operation.
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.spatial.transform import Rotation

from left_matches import camera_pixels, inputs, measurements
from left_ba import bundle, project, triangulate
from left_geometry import align, split_tracks, validate
from left_lidar import check_alignment, read_xyz, refine


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Base for default paths only (default: project directory)")
    parser.add_argument("--camera", choices=("left", "right"), default="left")
    parser.add_argument("--image-dir", type=Path,
                        help="Directory of left_*.jpg or right_*.jpg (default: ROOT/images or ROOT/right_images)")
    parser.add_argument("--poses", type=Path, help="Input pose JSON (default: ROOT/poses/poses.json)")
    parser.add_argument("--output", type=Path, help="Default: ROOT/outputs or ROOT/outputs_right")
    parser.add_argument("--cache", type=Path, help="Optional feature cache (.npz)")
    parser.add_argument("--refresh", action="store_true", help="Recompute cached feature matches")
    parser.add_argument("--intrinsics", type=Path, help="Calibration YAML for the unmirrored view")
    parser.add_argument("--mirrored", action=argparse.BooleanOptionalAction, default=True,
                        help="Input images are horizontally mirrored (default: yes)")
    parser.add_argument("--max-dt-ms", type=int, default=50)
    parser.add_argument("--rotation-sigma-deg", type=float, default=0.15)
    parser.add_argument("--position-sigma-m", type=float, default=0.002)
    parser.add_argument("--iterations", type=int, default=60, help="Maximum steps per BA pass")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--visual-only", action="store_true", help="Run only the visual initialization")
    mode.add_argument("--lidar", type=Path, help="Metric ASCII PLY in the front world frame")
    parser.add_argument("--lidar-sigma-m", type=float, default=.020)
    args = parser.parse_args()
    if min(args.rotation_sigma_deg, args.position_sigma_m, args.iterations, args.lidar_sigma_m) <= 0:
        parser.error("Positive prior sigmas and iteration count required")
    if args.output is None:
        folder = "outputs" if args.camera == "left" else "outputs_right"
        args.output = args.root / (folder + ("_visual" if args.visual_only else ""))
    if not args.visual_only and args.lidar is None:
        args.lidar = args.root / "laser_456_reference.ply"
    if args.lidar is not None and not args.lidar.is_file():
        parser.error("Missing laser file. Specify --lidar PATH or --visual-only")
    return args


def prune(X, cam, point, xy, good):
    # Only keep points with two or more independent camera observations.
    good = good & (np.bincount(point[good], minlength=len(X))[point] >= 2)
    kept, new = np.unique(point[good], return_inverse=True)
    if not len(kept):
        raise ValueError("No tracks survived geometric checks")
    return X[kept], cam[good], new.ravel(), xy[good]


def solve(args, frames, K, pixels, cameras, edges):
    def matrices(camera):
        return np.array([f["poses"][camera]["camera_from_world"] for f in frames])

    T = matrices(args.camera)
    ext = T @ np.linalg.inv(matrices("front"))
    if not np.allclose(ext, ext[0], atol=1e-6):
        raise ValueError(f"Input poses do not have a shared front-to-{args.camera} transform")
    R = T[:, :3, :3]
    C = np.array([f["poses"][args.camera]["camera_center_world"] for f in frames])
    if not np.allclose((R @ C[..., None])[..., 0], -T[:, :3, 3], atol=1e-7):
        raise ValueError("Inconsistent input translations and camera centers")
    ids, point, fit, hold = split_tracks(cameras, edges)
    D = align(R, C, fit, cameras, pixels, K)
    R0 = D @ R
    angle = float(np.rad2deg(Rotation.from_matrix(D).magnitude()))
    print(f"Shared rotation correction: {angle:.4f} deg", flush=True)
    cam, xy = cameras[ids], pixels[ids]
    X, valid = triangulate(R0, C, K, cam, point, xy)
    X, cam, point, xy = prune(X, cam, point, xy, valid[point])
    prior = (K, R0, C, args.rotation_sigma_deg, args.position_sigma_m)
    r, c, X, err, _, _ = bundle(R0, C, X, cam, point, xy, *prior,
                                  huber=3.0, max_iter=args.iterations)
    X, cam, point, xy = prune(X, cam, point, xy, err < 4.0)
    r, c, X, err, _, _ = bundle(r, c, X, cam, point, xy, *prior,
                                   huber=1.5, max_iter=args.iterations)
    X, cam, point, xy = prune(X, cam, point, xy, err < 4.0)
    stages = {"initial": (R, C), "shared": (R0, C), "visual": (r, c)}
    if args.lidar is not None:
        laser = read_xyz(args.lidar)
        U = matrices("front")[:, :3, :3].transpose(0, 2, 1)
        baseline = X
        r, c, X, _, _, _ = refine(laser, U, r, c, X, cam, point, xy, prior,
                                  args.lidar_sigma_m, args.iterations)
        stages["final"] = (r, c)
        check_alignment(laser, baseline, X, stages, hold, cameras, pixels, K)
    else:
        stages["final"] = (r, c)
    pred, depth = project(r, c, X, cam, point, K)
    if np.any(depth[:, 2] <= 0) or not np.all(np.isfinite(pred)):
        raise ValueError("Invalid point depths or projections")
    validation, _ = validate(stages, hold, cameras, pixels, K)
    print(f"Reprojection median: {np.median(np.linalg.norm(pred-xy, axis=1)):.3f} px")
    if validation["final"]["pair_median_px"]["median"] >= validation["initial"]["pair_median_px"]["median"]:
        raise RuntimeError("No improvement on held-out tracks")
    return r, c, X, cam, point, xy


def main():
    args = options()
    source, frames, images, offsets, K, size, dist = inputs(
        args.root, args.max_dt_ms, args.intrinsics, args.camera,
        image_dir=args.image_dir, poses_path=args.poses)
    print(f"Camera: {args.camera}, {len(images)} images, max time offset {abs(offsets).max()} ms", flush=True)
    pose_path = args.output / "poses.json"
    if pose_path.resolve() == (args.root / "poses/poses.json").resolve() or (
            args.poses is not None and pose_path.exists() and pose_path.samefile(args.poses)):
        raise ValueError("Output poses.json must be separate from the input poses.json")
    if (args.output / "images").resolve() == images[0].parent.resolve():
        raise ValueError("Output images must be separate from the original images")
    raw, cameras, edges = measurements(images, size, args.cache, args.refresh)
    pixels = camera_pixels(raw, size[0], K, dist, args.mirrored)
    print(f"Horizontal mirror correction: {args.mirrored}, undistortion: {dist is not None}", flush=True)
    result = solve(args, frames, K, pixels, cameras, edges)
    from left_export import export, write_poses
    model = export(args.output, images, K, size, dist, args.mirrored, *result)
    write_poses(pose_path, source, frames, images, model, args.camera)


if __name__ == "__main__":
    main()
