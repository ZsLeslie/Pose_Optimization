"""Optimize left, right and mid cameras and publish camera.json or legacy poses.json."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

# Include the numerical libraries and model initialization in the CLI runtime.
START_TIME = perf_counter()

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.spatial.transform import Rotation

from camera_export import CAMERAS, camera_document, camera_parameters, load_template
from camera_io import load_camera, pose_path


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


def merge(target, sources):
    """Update the combined trajectory in place, indexed by front image name."""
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


def optimize_cross_camera(args, scene, refs, available=None):
    import cross_matching
    import side_references
    from optimize_cross import solve

    def match_round(number, warp_poses=None):
        print(f"Matching with homographies for round {number}/{args.warp_rounds}", flush=True)
        if available is None:
            return side_references.collect(scene, refs, args.device, warp_poses)
        return cross_matching.collect(scene, refs[0].model, available, args.device,
                                      args.pairs, warp_poses)

    print(f"Optimizing {scene.camera}", flush=True)
    result, report = solve(scene, refs, match_round(1), warp_rounds=args.warp_rounds,
                           rematch=lambda n, poses: match_round(n, poses)[0])
    print(f"Selected homography round {report['selected_round']}", flush=True)
    return result


def optimize(args, base, target):
    """Update the indexed poses in place and return the export calibration if requested."""
    from colmap_export import camera_pose, update_pose

    scenes = {name: load_camera(args.root, name, base, use_distortion=args.lidar is not None)
              for name in SOURCES}
    # Both the shared front model and mid's reference indices use timestamp order.
    order = [f["front_image_name"] for f in scenes["left"].frames]
    front_poses = np.array([target[name]["front"]["camera_from_world"] for name in order])
    for scene in scenes.values():
        if (len(order) != len(target) or order != [f["front_image_name"] for f in scene.frames]
                or not np.allclose(front_poses, scene.front, atol=1e-6, rtol=0)):
            raise ValueError(f"{scene.camera}: inconsistent frame keys or front trajectory")

    def store(camera, state):
        for name, rotation, center in zip(order, *state[:2], strict=True):
            pose = target[name][camera]
            update_pose(pose, camera_pose(rotation, center))
            check_pose(pose, f"{name} {camera}")

    params = None
    if args.lidar:
        from lidar_constraints import LaserIndex, read_xyz
        from optimize_poses import optimize_camera

        if args.format == "camera":
            params = camera_parameters(args.root, scenes=scenes)
        laser = LaserIndex(read_xyz(args.lidar))
        for camera, scene in scenes.items():
            print(f"Optimizing {camera}", flush=True)
            store(camera, optimize_camera(scene, laser))
    else:
        import cross_matching
        import side_references

        model, available = cross_matching.load_front_model(args.root, scenes["left"])
        if args.format == "camera":
            params = camera_parameters(args.root, model=model, scenes=scenes)
        front = [side_references.front_reference(scenes["left"], model)]
        sides = []
        for camera in ("left", "right"):
            scene = scenes[camera]
            state = optimize_cross_camera(args, scene, front, available)
            store(camera, state)
            sides.append(side_references.memory_reference(scene, state))
            del state
        del front, model, available
        store("mid", optimize_cross_camera(args, scenes["mid"], sides))
    return params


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
    parser.add_argument("--format", choices=("camera", "poses"), default="camera",
                        help="Write camera.json (default) or legacy poses.json")
    parser.add_argument("--camera-template", type=Path, help="Frame distances and coordinate metadata (default: ROOT/camera.json)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--convert", type=Path, help="Convert an existing combined poses.json without solving")
    mode.add_argument("--merge-only", action="store_true", help="Merge existing per-camera results")
    mode.add_argument("--lidar", type=Path, help="Use visual + LiDAR optimization for all three cameras")
    parser.add_argument("--right-distortion", action="store_true",
                        help="With --convert or --merge-only, use right-camera LiDAR calibration")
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
    if args.convert and (args.poses or args.format != "camera"):
        parser.error("--convert takes a combined poses.json and writes camera.json")
    if args.right_distortion and (args.format != "camera" or not (args.convert or args.merge_only)):
        parser.error("--right-distortion is for camera.json conversion or merging only")
    base = args.convert or pose_path(args.root, args.poses)
    template_path = args.camera_template or args.root / "camera.json"
    output = args.output or args.root / "output/all"
    target = output / f"{args.format}.json"
    sources = {c: getattr(args, f"{c}_poses") or args.root / "output" / folder / "poses.json"
               for c, folder in SOURCES.items()}
    inputs = [base, template_path, args.root / "camera.json", args.root / "poses/poses.json",
              args.root / "poses/cad/poses.json", *sources.values(), args.root / "output/mid/poses.json",
              args.root / "output/mid_lidar/poses.json"]
    if (target.resolve() in {path.resolve() for path in inputs}
            or (output / "sparse/0/images.bin").is_file() or (output / "report.json").is_file()):
        parser.error("Choose an output directory separate from input files and the camera template")
    output.mkdir(parents=True, exist_ok=True)
    result, frames = read_frames(base)
    template = load_template(template_path, len(frames)) if args.format == "camera" else None
    if template is not None:
        for key, poses in frames.items():
            for name in (CAMERAS if args.convert else ("front",)):
                check_pose(poses[name], f"{key} {name}")

    params = None
    if args.merge_only:
        merge(frames, sources)
    elif not args.convert:
        params = optimize(args, base, frames)
    if template is not None:
        if params is None:
            params = camera_parameters(args.root, right_distortion=args.right_distortion)
        result = camera_document(template, result, params)
    publish(result, target)
    print(f"Saved {len(result['frames'])} frames with front, left, mid and right to {target.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise SystemExit(f"Could not produce combined poses: {exc}") from exc
    elapsed = round(perf_counter() - START_TIME, 2)
    minutes, seconds = divmod(elapsed, 60)
    hours, minutes = divmod(int(minutes), 60)
    print(f"Total elapsed time: {hours:02d}:{minutes:02d}:{seconds:05.2f} ({elapsed:.2f} s)")
