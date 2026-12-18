"""Data association and calibrated feature measurements for a side camera."""
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def timestamp(path):
    return int(Path(path).stem.rsplit("_", 1)[1])


def inputs(root, max_dt_ms, intrinsics=None, camera="left", *, image_dir=None, poses_path=None):
    poses_path = poses_path or root / "poses/poses.json"
    source = json.loads(poses_path.read_text(encoding="utf-8-sig"))
    meta = source["metadata"]
    if (meta["length_unit"], meta["quaternion_order"], meta["quaternion_direction"]) != (
            "m", "wxyz", "world_to_camera"):
        raise ValueError("Expected metric world-to-camera poses in wxyz order")
    frames = sorted(source["frames"], key=lambda f: timestamp(f["front_image_name"]))
    image_dir = image_dir or root / {"left": "images", "right": "right_images"}[camera]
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
    calibration = intrinsics or root / f"{camera}_camera_intrinsic.yaml"
    if not calibration.is_file():
        raise FileNotFoundError(f"Missing {camera} calibration: {calibration}. Use --intrinsics PATH.")
    fs = cv.FileStorage(str(calibration), cv.FILE_STORAGE_READ)
    K = fs.getNode("camera_matrix").mat()
    size = tuple(int(fs.getNode("image_" + key).real()) for key in ("width", "height"))
    dist = fs.getNode("distortion_coefficients").mat()
    fs.release()
    if K is None or K.shape != (3, 3) or min(size) <= 0:
        raise ValueError(f"Invalid {camera} camera calibration")
    return source, frames, [images[i] for i in indices], offsets, K, size, dist


def camera_pixels(raw, width, K, dist, mirrored):
    """Map disk pixels to calibrated pinhole pixels before using the camera poses."""
    xy = np.array(raw, dtype=np.float64, copy=True)
    if mirrored:
        xy[:, 0] = width - 1 - xy[:, 0]
    if dist is not None:
        xy = cv.undistortPoints(xy[:, None], K, dist, P=K).reshape(-1, 2)
    return xy


def features(path, sift, size):
    gray = cv.imread(str(path), cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION)
    if gray is None or gray.shape[::-1] != size:
        raise ValueError(f"Unreadable image or size mismatch: {path}")
    small = cv.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
    keys, desc = sift.detectAndCompute(small, None)
    if len(keys) < 8:
        raise ValueError(f"Insufficient features: {path}")
    xy = (np.array([k.pt for k in keys]) + 0.5) * (np.array(size) / small.shape[::-1]) - 0.5
    return xy, np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1e-9))


def match(a, b, matcher=None):
    if matcher is None:
        matcher = cv.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))

    def nearest(x, y):
        return {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(x, y, k=2)
                if m.distance < 0.78 * n.distance}

    ab, ba = nearest(a[1], b[1]), nearest(b[1], a[1])
    ids = np.array([(i, j) for i, j in ab.items() if ba.get(j) == i], dtype=int)
    if len(ids) < 12:
        return None
    x, y = a[0][ids[:, 0]], b[0][ids[:, 1]]
    F, mask = cv.findFundamentalMat(x, y, cv.USAC_MAGSAC, 3.0, 0.999, 5000)
    if F is None or mask.sum() < 12:
        return None
    return ids[mask.ravel().astype(bool)]


def measurements(images, size, cache=None, refresh=False):
    # Match in disk coordinates. The uncalibrated F filter does not use K or poses.
    if cache is not None:
        if cache.suffix.lower() != ".npz":
            raise ValueError("Feature cache path must end in .npz")
        cache.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(Path(__file__).read_bytes())
        digest.update(str((cv.__version__, size)).encode())
        for path in images:
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        key = digest.hexdigest()
        if cache.is_file() and not refresh:
            with np.load(cache, allow_pickle=False) as f:
                if str(f["key"]) == key:
                    print("Reusing verified feature cache", flush=True)
                    return f["raw_xy"], f["cam"], f["edges"]

    cv.setNumThreads(4)
    cv.setRNGSeed(42)
    sift = cv.SIFT_create(nfeatures=3000, contrastThreshold=0.025)
    pixels, cameras, edges, recent = [], [], [], []
    offset = 0
    for j, path in enumerate(images):
        b = features(path, sift, size)
        for start, a in reversed(recent):
            ids = match(a, b)
            if ids is not None:
                edges.append(ids + [start, offset])
        recent = recent[-1:] + [(offset, b)]
        pixels.append(b[0])
        cameras.append(np.full(len(b[0]), j, dtype=np.int32))
        offset += len(b[0])
        if j % 10 == 0 or j + 1 == len(images):
            print(f"Matched {j + 1}/{len(images)}", flush=True)
    if not edges:
        raise ValueError("No usable feature matches")
    xy, cam, edges = np.vstack(pixels), np.concatenate(cameras), np.vstack(edges)
    if cache is not None:
        np.savez(cache, key=key, raw_xy=xy, cam=cam, edges=edges)
    return xy, cam, edges
