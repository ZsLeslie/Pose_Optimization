"""Optimize a left, mid or right camera trajectory using visual and laser constraints."""
import argparse
import os
from pathlib import Path

# Small dense 3x3 blocks are faster without a thread pool per operation.
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.spatial.transform import Rotation

from bundle_adjustment import bundle, project, prune, triangulate_tracks
from camera_io import add_camera_argument, camera_pixels, load_camera, validate_output
from colmap_export import export_result
from lidar_constraints import LaserIndex, check_alignment, read_xyz, refine
from sift_matching import measurements
from track_geometry import align, split_tracks, validate


ROTATION_SIGMA_DEG = 0.15
POSITION_SIGMA_M = 0.002
ITERATIONS = 60
LIDAR_SIGMA_M = 0.020


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Base for default paths only (default: project directory)")
    add_camera_argument(parser)
    parser.add_argument("--image-dir", type=Path,
                        help="Override the directory containing <camera>_<timestamp>.jpg")
    parser.add_argument("--poses", type=Path, help="Input pose JSON (default: ROOT/poses/poses.json)")
    parser.add_argument("--output", type=Path,
                        help="Default: ROOT/outputs, ROOT/outputs_mid or ROOT/outputs_right "
                             "(append _visual for --visual-only)")
    parser.add_argument("--cache", type=Path, help="Optional feature cache (.npz)")
    parser.add_argument("--refresh", action="store_true", help="Recompute cached feature matches")
    parser.add_argument("--intrinsics", type=Path, help="Calibration YAML for the unmirrored view")
    parser.add_argument("--mirrored", action=argparse.BooleanOptionalAction, default=True,
                        help="Input images are horizontally mirrored (default: yes)")
    parser.add_argument("--max-dt-ms", type=int, default=50)
    parser.add_argument("--rotation-sigma-deg", type=float, default=ROTATION_SIGMA_DEG)
    parser.add_argument("--position-sigma-m", type=float, default=POSITION_SIGMA_M)
    parser.add_argument("--iterations", type=int, default=ITERATIONS, help="Maximum steps per BA pass")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--visual-only", action="store_true", help="Run only the visual initialization")
    mode.add_argument("--lidar", type=Path, help="Metric ASCII PLY in the front world frame")
    parser.add_argument("--lidar-sigma-m", type=float, default=LIDAR_SIGMA_M)
    args = parser.parse_args()
    if min(args.rotation_sigma_deg, args.position_sigma_m, args.iterations, args.lidar_sigma_m) <= 0:
        parser.error("Positive prior sigmas and iteration count required")
    if args.output is None:
        folder = "outputs" if args.camera == "left" else f"outputs_{args.camera}"
        args.output = args.root / (folder + ("_visual" if args.visual_only else ""))
    if not args.visual_only and args.lidar is None:
        args.lidar = args.root / "laser_456_reference.ply"
    if args.lidar is not None and not args.lidar.is_file():
        parser.error("Missing laser file. Specify --lidar PATH or --visual-only")
    return args


def optimize_camera(scene, laser=None, *, cache=None, refresh=False,
                    rotation_sigma_deg=ROTATION_SIGMA_DEG, position_sigma_m=POSITION_SIGMA_M,
                    iterations=ITERATIONS, lidar_sigma_m=LIDAR_SIGMA_M):
    """Solve one trajectory without exporting images or geometry."""
    raw, cameras, edges = measurements(scene.paths, scene.size, cache, refresh)
    pixels = camera_pixels(raw, scene.size[0], scene.K, scene.dist, scene.mirrored)
    K = scene.K
    R = scene.side[:, :3, :3]
    C = np.linalg.inv(scene.side)[:, :3, 3]
    ids, point, fit, hold = split_tracks(cameras, edges)
    D = align(R, C, fit, cameras, pixels, K)
    R0 = D @ R
    angle = float(np.rad2deg(Rotation.from_matrix(D).magnitude()))
    print(f"Shared rotation correction: {angle:.4f} deg", flush=True)
    X, cam, point, xy = triangulate_tracks(R0, C, K, cameras, pixels, ids, point)
    prior = (K, R0, C, rotation_sigma_deg, position_sigma_m)
    r, c = R0, C
    for huber in (3., 1.5):
        r, c, X, err, _, _ = bundle(r, c, X, cam, point, xy, *prior,
                                    huber=huber, max_iter=iterations)
        X, cam, point, xy = prune(X, cam, point, xy, err < 4.)
    stages = {"initial": (R, C), "shared": (R0, C), "visual": (r, c)}
    if laser is not None:
        U = scene.front[:, :3, :3].transpose(0, 2, 1)
        baseline = X
        r, c, X, _, _, _ = refine(laser, U, r, c, X, cam, point, xy, prior,
                                  lidar_sigma_m, iterations)
        stages["final"] = (r, c)
        check_alignment(laser, baseline, X, stages, hold, cameras, pixels, K)
    else:
        stages["final"] = (r, c)
    pred, depth = project(r, c, X, cam, point, K)
    if np.any(depth[:, 2] <= 0) or not np.all(np.isfinite(pred)):
        raise ValueError("Invalid point depths or projections")
    validation = validate(stages, hold, cameras, pixels, K)
    print(f"Reprojection median: {np.median(np.linalg.norm(pred-xy, axis=1)):.3f} px")
    if validation["final"]["pair_median_px"]["median"] >= validation["initial"]["pair_median_px"]["median"]:
        raise RuntimeError("No improvement on held-out tracks")
    return r, c, X, cam, point, xy


def main():
    args = options()
    poses = args.poses or args.root / "poses/poses.json"
    scene = load_camera(args.root, args.camera, poses, image_dir=args.image_dir,
                        intrinsics=args.intrinsics, max_dt_ms=args.max_dt_ms,
                        mirrored=args.mirrored, use_distortion=True)
    validate_output(args.root, args.output, poses, scene.paths)
    laser = LaserIndex(read_xyz(args.lidar)) if args.lidar else None
    result = optimize_camera(scene, laser, cache=args.cache, refresh=args.refresh,
                             rotation_sigma_deg=args.rotation_sigma_deg,
                             position_sigma_m=args.position_sigma_m,
                             iterations=args.iterations, lidar_sigma_m=args.lidar_sigma_m)
    export_result(args.output, scene, result)


if __name__ == "__main__":
    main()
