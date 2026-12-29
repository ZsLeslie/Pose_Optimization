"""Optimize left, right and mid cameras and publish one frame-aligned poses.json."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from camera_io import pose_path


# Keep mid last: its reference models are produced by the first two stages.
SOURCES = {"left": "left", "right": "right", "mid": "mid_joint"}


def read_frames(path):
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    meta = doc["metadata"]
    if (meta["length_unit"], meta["quaternion_order"], meta["quaternion_direction"]) != (
            "m", "wxyz", "world_to_camera"):
        raise ValueError(f"{path}: expected metric world-to-camera poses in wxyz order")
    frames = {f["front_image_name"]: f["poses"] for f in doc["frames"]}
    if not frames or len(frames) != len(doc["frames"]):
        raise ValueError(f"{path}: empty or duplicate front frame keys")
    if meta.get("frame_count", len(frames)) != len(frames):
        raise ValueError(f"{path}: frame_count disagrees with the frame list")
    return doc, frames


def check_pose(pose, label):
    """Reject partial poses and inconsistent redundant representations."""
    H = np.asarray(pose["camera_from_world"], dtype=float)
    W = np.asarray(pose["world_from_camera"], dtype=float)
    q = np.asarray(pose["qvec_wxyz"], dtype=float)
    t = np.asarray(pose["tvec"], dtype=float)
    center = np.asarray(pose["camera_center_world"], dtype=float)
    if (H.shape != (4, 4) or W.shape != (4, 4) or q.shape != (4,)
            or t.shape != (3,) or center.shape != (3,)):
        raise ValueError(f"{label}: invalid pose dimensions")

    def close(a, b):
        return np.allclose(a, b, atol=1e-6, rtol=0)

    if not (close(np.linalg.norm(q), 1.) and close(H[3], [0, 0, 0, 1])
            and close(H[:3, :3], Rotation.from_quat(np.roll(q, -1)).as_matrix())
            and close(H[:3, 3], t) and close(W[:3, 3], center) and close(H @ W, np.eye(4))):
        raise ValueError(f"{label}: inconsistent pose fields")


def merge(base, sources):
    # The indexed dictionaries refer to the original frames, preserving CAD order and metadata.
    result, target = read_frames(base)
    for camera in SOURCES:
        path = sources[camera]
        _, frames = read_frames(path)
        report = path.with_name("report.json")
        if report.is_file():
            recorded = json.loads(report.read_text(encoding="utf-8-sig")).get("camera", camera)
            if recorded != camera:
                raise ValueError(f"{path}: expected {camera}, report.json identifies {recorded}")
        if frames.keys() != target.keys():
            raise ValueError(f"{path}: missing {len(target.keys() - frames.keys())} frames, "
                             f"unexpected {len(frames.keys() - target.keys())} frames")
        for name, poses in target.items():
            other = frames[name]
            front = np.asarray(other["front"]["camera_from_world"])
            if front.shape != (4, 4) or not np.allclose(
                    poses["front"]["camera_from_world"], front, atol=1e-6, rtol=0):
                raise ValueError(f"{path}: different front trajectory at {name}")
            check_pose(other[camera], f"{path} {name} {camera}")
            poses[camera] = other[camera]
        print(f"{camera}: {len(frames)} poses from {path}", flush=True)
    return result


def optimize(args, base, work):
    # Each process releases its model and GPU memory before the next camera starts.
    script = Path(__file__).with_name("optimize_poses.py" if args.lidar else "optimize_cross.py")
    sources = {}
    for camera in SOURCES:
        directory = work / camera
        cmd = [sys.executable, "-u", script, "--camera", camera, "--root", args.root,
               "--poses", base, "--output", directory]
        if args.lidar:
            cmd.extend(["--lidar", args.lidar])
        else:
            cmd.extend(["--device", args.device, "--warp-rounds", str(args.warp_rounds)])
            if camera == "mid":
                cmd.extend(["--reference", "left", "right", "--reference-root", work])
            else:
                cmd.extend(["--reference", "front", "--pairs", str(args.pairs)])
        print(f"Optimizing {camera}", flush=True)
        subprocess.run(cmd, check=True)
        sources[camera] = directory / "poses.json"
    return merge(base, sources)


def publish(result, target):
    # A failed stage or write must never leave a partial combined trajectory.
    f = NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, delete=False)
    tmp = Path(f.name)
    try:
        with f:
            json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--poses", type=Path, help="Initial CAD poses JSON")
    parser.add_argument("--output", type=Path, help="Final output directory (default: ROOT/output/all)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--merge-only", action="store_true", help="Merge existing per-camera results")
    mode.add_argument("--lidar", type=Path, help="Use visual + LiDAR optimization for all three cameras")
    for name, folder in SOURCES.items():
        parser.add_argument(f"--{name}-poses", type=Path,
                            help=f"With --merge-only, default ROOT/output/{folder}/poses.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--pairs", type=int, default=4, help="Maximum front views per side image")
    parser.add_argument("--warp-rounds", type=int, default=2, help="Maximum cross-camera rounds per stage")
    args = parser.parse_args()
    if min(args.pairs, args.warp_rounds) < 1:
        parser.error("--pairs and --warp-rounds must be positive")
    if not args.merge_only and any(getattr(args, f"{c}_poses") for c in SOURCES):
        parser.error("Per-camera input files require --merge-only")
    base = pose_path(args.root, args.poses)
    output = args.output or args.root / "output/all"
    target = output / "poses.json"
    sources = {c: getattr(args, f"{c}_poses") or args.root / "output" / folder / "poses.json"
               for c, folder in SOURCES.items()}
    inputs = [base, args.root / "poses/poses.json", args.root / "poses/cad/poses.json",
              *sources.values(), args.root / "output/mid/poses.json", args.root / "output/mid_lidar/poses.json"]
    if (target.resolve() in {path.resolve() for path in inputs}
            or (output / "sparse/0/images.bin").is_file() or (output / "report.json").is_file()):
        parser.error("Choose an output directory separate from CAD and per-camera inputs")
    output.mkdir(parents=True, exist_ok=True)
    if args.merge_only:
        result = merge(base, sources)
    else:
        with TemporaryDirectory(prefix="stages-", dir=output) as work:
            result = optimize(args, base, Path(work))
    publish(result, target)
    print(f"Saved {len(result['frames'])} frames with front, left, mid and right to {target.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Could not produce combined poses: {exc}") from exc
