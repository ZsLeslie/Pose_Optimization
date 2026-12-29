"""Data association and calibrated feature measurements for the selected camera."""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from camera_rig import rig_poses


IMAGE_DIRS = {"left": "images", "mid": "mid_images", "right": "right_images"}


def add_camera_argument(parser):
    parser.add_argument("--camera", choices=tuple(IMAGE_DIRS), default="left",
                        help="Camera to optimize (default: left)")


@dataclass
class CameraData:
    camera: str
    source: dict
    frames: list
    paths: list[Path]
    K: np.ndarray
    size: tuple[int, int]
    dist: np.ndarray | None
    mirrored: bool
    front: np.ndarray
    side: np.ndarray


def pose_path(root, explicit):
    if explicit is not None:
        return explicit
    cad = root / "poses/cad/poses.json"
    if cad.is_file():
        return cad
    path = root / "poses/poses.json"
    if path.is_file():
        meta = json.loads(path.read_text(encoding="utf-8-sig"))["metadata"]
        if "pipeline_cad" in meta.get("source_images", "").replace("\\", "/").split("/"):
            print(f"{cad} missing. Using CAD export {path}", flush=True)
            return path
    raise FileNotFoundError(f"Missing CAD poses: {cad}. Specify --poses PATH.")


def timestamp(path):
    return int(Path(path).stem.rsplit("_", 1)[1])


def load_camera(root, camera, poses_path, *, max_dt_ms=50, intrinsics=None, image_dir=None,
                mirrored=True, use_distortion=False):
    source = json.loads(poses_path.read_text(encoding="utf-8-sig"))
    meta = source["metadata"]
    if (meta["length_unit"], meta["quaternion_order"], meta["quaternion_direction"]) != (
            "m", "wxyz", "world_to_camera"):
        raise ValueError("Expected metric world-to-camera poses in wxyz order")
    frames = sorted(source["frames"], key=lambda f: timestamp(f["front_image_name"]))
    image_dir = image_dir or root / IMAGE_DIRS[camera]
    images = sorted(image_dir.glob(f"{camera}_*.jpg"), key=timestamp)
    if len(frames) < 3:
        raise ValueError(f"Expected at least three frames in {poses_path}")
    if not images:
        raise ValueError(f"No {camera}_*.jpg images in {image_dir}")
    dt = np.subtract.outer([timestamp(p) for p in images],
                           [timestamp(f["front_image_name"]) for f in frames])
    indices = abs(dt).argmin(axis=0)
    offsets = dt[indices, np.arange(len(frames))]
    if np.any(np.diff(indices) <= 0) or abs(offsets).max() > max_dt_ms:
        raise ValueError(f"{camera} timestamps are ambiguous, missing or too far apart")
    K, size, dist = read_calibration(root, camera, intrinsics, use_distortion)
    front, side = rig_poses(frames, camera)
    print(f"{len(frames)} {camera} frames, max offset {abs(offsets).max()} ms, "
          f"horizontal flip: {mirrored}, undistortion: {dist is not None}", flush=True)
    return CameraData(camera, source, frames, [images[i] for i in indices], K, size,
                      dist, mirrored, front, side)


def read_calibration(root, camera, intrinsics=None, use_distortion=False):
    """Read the calibration used for matching or exporting a side camera."""
    calibration = intrinsics or root / "intrinsics" / f"{camera}_camera_intrinsic.yaml"
    if intrinsics is None and not calibration.is_file():
        calibration = root / calibration.name
    if not calibration.is_file():
        raise FileNotFoundError(f"Missing {camera} calibration: {calibration}")
    fs = cv.FileStorage(str(calibration), cv.FILE_STORAGE_READ)
    K = fs.getNode("camera_matrix").mat()
    size = tuple(int(fs.getNode("image_" + key).real()) for key in ("width", "height"))
    # Only the right-camera RootSIFT pipeline uses distortion correction.
    dist = fs.getNode("distortion_coefficients").mat() if use_distortion and camera == "right" else None
    fs.release()
    if K is None or K.shape != (3, 3) or min(size) <= 0:
        raise ValueError(f"Invalid {camera} camera calibration")
    return K, size, dist


def validate_output(root, out, poses, paths):
    target = out / "poses.json"
    for source in (poses, root / "poses/poses.json", root / "poses/cad/poses.json"):
        if target.resolve() == source.resolve() or (
                target.exists() and source.exists() and target.samefile(source)):
            raise ValueError("Output poses.json must be separate from input poses")
    directories = [paths[0].parent, root / "front_images"]
    directories.extend(root / folder for folder in IMAGE_DIRS.values())
    if (out / "images").resolve() in {folder.resolve() for folder in directories}:
        raise ValueError("Output images must be separate from input images")


def read_image(path, size, *, color=False, mirrored=False):
    mode = cv.IMREAD_COLOR if color else cv.IMREAD_GRAYSCALE
    image = cv.imread(str(path), mode | cv.IMREAD_IGNORE_ORIENTATION)
    if image is None or image.shape[:2][::-1] != size:
        raise ValueError(f"Unreadable image or size mismatch: {path}")
    return cv.flip(image, 1) if mirrored else image


def camera_pixels(raw, width, K, dist, mirrored):
    """Map disk pixels to calibrated pinhole pixels before using the camera poses."""
    xy = np.array(raw, dtype=np.float64, copy=True)
    if mirrored:
        xy[:, 0] = width - 1 - xy[:, 0]
    if dist is not None:
        xy = cv.undistortPoints(xy[:, None], K, dist, P=K).reshape(-1, 2)
    return xy
