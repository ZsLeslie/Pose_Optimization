"""Match the middle camera to synchronized, fixed left/right COLMAP views."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

import cross_matching as cm
from camera_io import read_image, timestamp
from colmap_export import build_model
from feature_matching import TemporalMatches, cached_matches


@dataclass
class Reference:
    name: str
    model: pycolmap.Reconstruction
    poses: np.ndarray
    images: list
    K: np.ndarray
    paths: list[Path]
    files: list[Path]
    raw_mirrored: bool | None = None

    def gray(self, i):
        camera = self.images[i].camera
        size = (camera.width, camera.height)
        if self.raw_mirrored is None:
            return read_image(self.paths[i], size)
        # Match libpng's 15-bit BGR weights and truncation on the decoded JPEG.
        # cv.transform rounds to nearest, so shift by just under half a level.
        bgr = read_image(self.paths[i], size, color=True, mirrored=self.raw_mirrored)
        weights = np.float32([[3737, 19234, 9797, -16383.5]]) / 32768
        return cv.transform(bgr, weights)


def front_reference(scene, model):
    images = [model.find_image_with_name(f["front_image_name"]) for f in scene.frames]
    K = np.array([cm.front_intrinsics(im.camera) for im in images])
    return Reference("front", model, scene.front, images, K, [], [])


def memory_reference(scene, result):
    """Keep just the solved side geometry and original image paths for mid."""
    if scene.dist is not None:
        raise ValueError("Raw side references require undistorted pixel coordinates")
    model = build_model(scene.paths, scene.K, scene.size, *result)
    images = [model.images[i + 1] for i in range(len(scene.paths))]
    poses = np.tile(np.eye(4), (len(images), 1, 1))
    poses[:, :3] = [im.cam_from_world().matrix() for im in images]
    K = np.broadcast_to(scene.K, (len(images), 3, 3))
    return Reference(scene.camera, model, poses, images, K, scene.paths, [], scene.mirrored)


def load_reference(scene, name, directory, output):
    """Align exports by front-frame key. The optimized side rig is not rigid per frame."""
    directory = directory.resolve()
    out = output.resolve()
    if directory == out or directory in out.parents or out in directory.parents:
        raise ValueError(f"Output must be separate from reference directory {directory}")
    sparse = directory / "sparse/0"
    files = [directory / "poses.json", directory / "report.json", *sorted(sparse.glob("*.bin"))]
    for p in [*files[:2], sparse / "images.bin", sparse / "cameras.bin", sparse / "points3D.bin"]:
        if not p.is_file():
            raise FileNotFoundError(f"Missing {name} reference {p}. Optimize --camera {name} first.")
    source, report = [json.loads(p.read_text(encoding="utf-8-sig")) for p in files[:2]]
    if report["camera"] != name or source["metadata"]["length_unit"] != "m":
        raise ValueError(f"Expected a metric {name} camera export in {directory}")
    frames = {f["front_image_name"]: f["poses"] for f in source["frames"]}
    names = {f["front"]: f[name] for f in report["frames"]}
    order = [f["front_image_name"] for f in scene.frames]
    if (set(order) != frames.keys() or set(order) != names.keys()
            or len(source["frames"]) != len(report["frames"]) or len(source["frames"]) != len(order)):
        raise ValueError(f"{name}: reference and CAD frame keys differ")
    front = np.array([frames[k]["front"]["camera_from_world"] for k in order])
    if not np.allclose(front, scene.front, atol=1e-6, rtol=0):
        raise ValueError(f"{name}: different front trajectory or world coordinate frame")
    poses = np.array([frames[k][name]["camera_from_world"] for k in order])
    paths = [directory / "images" / (Path(names[k]).stem + ".png") for k in order]
    model = pycolmap.Reconstruction(str(sparse))
    if not model.is_valid() or model.num_reg_images() != len(order) or len(set(paths)) != len(order):
        raise ValueError(f"{name}: incomplete or invalid COLMAP reconstruction")
    images = []
    for i, path in enumerate(paths):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} reference image {path}")
        if not path.name.startswith(name + "_") or abs(timestamp(path)-timestamp(order[i])) > 50:
            raise ValueError(f"{name}: invalid timestamp or filename for {path}")
        image = model.find_image_with_name(path.name)
        if image is None or not np.allclose(image.cam_from_world().matrix(), poses[i, :3],
                                            atol=1e-6, rtol=0):
            raise ValueError(f"{name}: COLMAP and poses.json disagree for {path.name}")
        images.append(image)
    K = np.array([cm.front_intrinsics(im.camera) for im in images])
    print(f"Fixed {name}: {len(paths)} views, {model.num_points3D()} points from {directory}", flush=True)
    return Reference(name, model, poses, images, K, paths, files)


def match_pair(ref, i, target, pose, K, features, match, clahe):
    """Rotate both images halfway towards one another, retaining the actual parallax."""
    size = (512, 576)
    V = np.array([[545., 0, 255.5], [0, 545., 287.5], [0, 0, 1.]])
    R1, R2 = ref.poses[i, :3, :3], pose[:3, :3]
    delta = Rotation.from_matrix(R2 @ R1.T).as_rotvec()
    common = Rotation.from_rotvec(.5 * delta).as_matrix() @ R1
    H1 = V @ common @ R1.T @ np.linalg.inv(ref.K[i])
    H2 = V @ common @ R2.T @ np.linalg.inv(K)
    source = ref.gray(i)
    a = features(clahe.apply(cv.warpPerspective(source, H1, size)))
    b = features(clahe.apply(cv.warpPerspective(target, H2, size)))
    links, scores = match(a, b)
    keep = scores >= .2
    if keep.sum() < 12:
        return None
    links, scores = links[keep], scores[keep]
    x = cm.transform(np.linalg.inv(H1), a["keypoints"][0, links[:, 0]].cpu().numpy())
    y = cm.transform(np.linalg.inv(H2), b["keypoints"][0, links[:, 1]].cpu().numpy())
    good = ((x > 5) & (x < np.array(source.shape[::-1])-5)
            & (y > 5) & (y < np.array(target.shape[::-1])-5)).all(1)
    if good.sum() < 12:
        return None
    _, mask = cv.findFundamentalMat(x[good], y[good], cv.USAC_MAGSAC, 3., .999, 5000)
    if mask is None or mask.sum() < 12:
        return None
    return np.column_stack((x[good], y[good], scores[good]))[mask.ravel().astype(bool)]


def collect(scene, refs, device, warp_poses):
    cv.setNumThreads(3)
    cv.setRNGSeed(2026)
    features, match = cm.matching_functions(device)
    clahe = cv.createCLAHE(4., (10, 6))
    temporal = (1024, 576)
    to_full = np.linalg.inv(cm.resize_matrix(scene.size, temporal))
    tracks = TemporalMatches() if warp_poses is None else None
    poses = scene.side if warp_poses is None else warp_poses
    cross = []
    n = len(scene.paths)
    for i, path in enumerate(scene.paths):
        image = read_image(path, scene.size, mirrored=scene.mirrored)
        if tracks is not None:
            feat = features(clahe.apply(cv.resize(image, temporal, interpolation=cv.INTER_AREA)))
            xy = cm.transform(to_full, feat["keypoints"][0].cpu().numpy())
            tracks.add(xy, feat, lambda a, b: match(a, b)[0])
        for index, ref in enumerate(refs):
            pairs = match_pair(ref, i, image, poses[i], scene.K, features, match, clahe)
            if pairs is not None:
                # Column 1 indexes [left frames..., right frames...] for the joint solver.
                cross.append(np.column_stack((np.full(len(pairs), i),
                                              np.full(len(pairs), index*n + i), pairs)))
        if (i+1) % 10 == 0 or i+1 == n:
            print(f"{i+1}/{n} frames, {sum(map(len, cross))} cross-camera inliers", flush=True)
    matches = np.vstack(cross) if cross else np.empty((0, 7))
    return (matches,) if tracks is None else (*tracks.arrays(), matches)


def measurements(scene, refs, *, poses, cache, refresh, device, warp_poses=None):
    files = [Path(cm.__file__), poses, *scene.paths]
    for ref in refs:
        files.extend(ref.files)
        files.extend(ref.paths)
    side = scene.side if warp_poses is None else warp_poses
    settings = (scene.camera, [r.name for r in refs], scene.size, scene.K.tolist(), scene.mirrored,
                device, hashlib.sha256(side.tobytes()).hexdigest())
    fields = ("pixels", "cameras", "edges", "cross") if warp_poses is None else ("cross",)
    return cached_matches(cache, refresh, code=__file__, files=files, settings=settings, fields=fields,
                          compute=lambda: collect(scene, refs, device, warp_poses))
