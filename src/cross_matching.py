"""Match side-camera frames to each other and to oblique front views."""
from collections import Counter
from functools import lru_cache
import hashlib

import cv2 as cv
import numpy as np
import pycolmap

from camera_io import read_image
from feature_matching import TemporalMatches, cached_matches


def load_front_model(root, scene):
    model = pycolmap.Reconstruction(str(root / "sparse_metric"))
    available = {}
    for i, frame in enumerate(scene.frames):
        image = model.find_image_with_name(frame["front_image_name"])
        if image is None or not np.allclose(image.cam_from_world().matrix(), scene.front[i, :3],
                                             atol=1e-6, rtol=0):
            raise ValueError(f"Front pose differs from sparse_metric: {frame['front_image_name']}")
        path = root / "front_images" / image.name
        if path.is_file():
            available[image.image_id] = (i, path)
        else:
            print(f"Missing front view, skipping: {path}")
    print(f"{len(available)} front images, {model.num_points3D()} points", flush=True)
    return model, available


def resize_matrix(size, target):
    ratio = np.array(target) / size
    A = np.diag([*ratio, 1.])
    A[:2, 2] = (ratio - 1) / 2
    return A


def transform(H, xy):
    return cv.perspectiveTransform(xy.astype(float).reshape(-1, 1, 2), H).reshape(-1, 2)


def wall_patch(X, pose, K, size, rng):
    """Fit a dominant plane facing the camera, including a local ceiling patch."""
    y = X @ pose[:3, :3].T + pose[:3, 3]
    pix = y @ K.T
    visible = (y[:, 2] > .1) & (pix[:, :2] > 0).all(1) & (pix[:, :2] < pix[:, 2:] * size).all(1)
    idx = np.flatnonzero(visible)
    if len(idx) < 12:
        return None
    pts = X[idx]
    a, b, c = pts[rng.integers(len(pts), size=(3, 400))]
    n = np.cross(a-b, a-c)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    mask = np.abs(pts @ n.T - (a*n).sum(1)) < .015
    score = mask.sum(0) * (np.abs(n @ pose[2, :3]) > .7)
    if score.max() < 12:
        return None
    keep = mask[:, score.argmax()]
    center = pts[keep].mean(0)
    normal = np.linalg.svd(pts[keep]-center, full_matrices=False)[2][-1]
    return idx[keep], center, normal


def plane_warp(front, side, Kf, Ks, center, normal):
    """Map front pixels to a virtual side view through the fitted wall."""
    rel = side @ np.linalg.inv(front)
    n = front[:3, :3] @ normal
    distance = n @ (front[:3, :3] @ center + front[:3, 3])
    if abs(distance) < 1e-6:
        return None
    H = Ks @ (rel[:3, :3] + np.outer(rel[:3, 3], n) / distance) @ np.linalg.inv(Kf)
    if not np.isfinite(H).all() or np.linalg.cond(H) > 1e12:
        return None
    return H


def front_intrinsics(camera):
    if camera.model_name != "PINHOLE":
        raise ValueError("Expected undistorted PINHOLE front images")
    K = camera.calibration_matrix()
    K[:2, 2] -= .5
    return K


@lru_cache(maxsize=1)
def matching_functions(device):
    """Load the networks once, and only if a matching pass misses its cache."""
    import torch
    from lightglue import ALIKED, LightGlue

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = ALIKED(max_num_keypoints=1200, detection_threshold=.05).eval().to(device)
    matcher = LightGlue(features="aliked", filter_threshold=.05).eval().to(device)

    @torch.inference_mode()
    def features(im):
        tensor = torch.from_numpy(im).to(device).float()[None] / 255.
        return extractor.extract(tensor, resize=None)

    @torch.inference_mode()
    def match(a, b):
        if min(a["keypoints"].shape[1], b["keypoints"].shape[1]) < 8:
            return np.empty((0, 2), dtype=int), np.empty(0)
        result = matcher({"image0": a, "image1": b})
        return result["matches"][0].cpu().numpy(), result["scores"][0].cpu().numpy()

    return features, match


def collect(scene, model, available, device, pairs, warp_poses=None):
    """Rebuild front warps on every pass. Temporal features only depend on side images."""
    paths, K, size = scene.paths, scene.K, scene.size
    cv.setNumThreads(3)
    cv.setRNGSeed(2026)
    rng = np.random.default_rng(2026)
    features, match = matching_functions(device)
    side_poses = scene.side if warp_poses is None else warp_poses

    @lru_cache(maxsize=12)
    def front_gray(image_id):
        camera = model.images[image_id].camera
        return read_image(available[image_id][1], (camera.width, camera.height))

    ids = np.array(list(model.points3D.keys()))
    X = np.array([model.points3D[k].xyz for k in ids])
    tracks = TemporalMatches() if warp_poses is None else None
    cross = []
    temporal = (1024, 576)
    virtual = (640, 256)
    A = resize_matrix(size, virtual)
    to_full = np.linalg.inv(resize_matrix(size, temporal))
    virtual_to_full = np.linalg.inv(A)
    clahe = cv.createCLAHE(4., (10, 6))
    for i, path in enumerate(paths):
        image = read_image(path, size, mirrored=scene.mirrored)
        if tracks is not None:
            feat = features(clahe.apply(cv.resize(image, temporal, interpolation=cv.INTER_AREA)))
            xy = transform(to_full, feat["keypoints"][0].cpu().numpy())
            tracks.add(xy, feat, lambda a, b: match(a, b)[0])
        patch = wall_patch(X, side_poses[i], K, size, rng)
        if patch is not None:
            indices, center, normal = patch
            votes = Counter(e.image_id for k in ids[indices] for e in model.points3D[k].track.elements
                            if e.image_id in available)
            small = cv.resize(image, virtual, interpolation=cv.INTER_AREA)
            side = features(clahe.apply(cv.GaussianBlur(small, (3, 5), .65, sigmaY=1.15)))
            for image_id, count in votes.most_common(pairs):
                if count < 8:
                    continue
                j, _ = available[image_id]
                camera = model.images[image_id].camera
                Kf = front_intrinsics(camera)
                H = plane_warp(scene.front[j], side_poses[i], Kf, A @ K, center, normal)
                if H is None:
                    continue
                warped = cv.warpPerspective(front_gray(image_id), H, virtual)
                ref = features(clahe.apply(warped))
                links, scores = match(ref, side)
                if not len(links):
                    continue
                xf = transform(np.linalg.inv(H), ref["keypoints"][0, links[:, 0]].cpu().numpy())
                xs = transform(virtual_to_full, side["keypoints"][0, links[:, 1]].cpu().numpy())
                valid = ((xf > 5) & (xf < [camera.width-5, camera.height-5])).all(1)
                cross.append(np.column_stack((np.full(len(xf), i), np.full(len(xf), j),
                                              xf, xs, scores))[valid])
        if i % 5 == 0 or i+1 == len(paths):
            progress = f"{tracks.count} temporal, " if tracks is not None else ""
            print(f"{i+1}/{len(paths)} frames, {progress}"
                  f"{sum(map(len, cross))} cross-camera matches", flush=True)
    matches = np.vstack(cross) if cross else np.empty((0, 7))
    if tracks is None:
        return (matches,)
    if not len(matches):
        raise ValueError("Insufficient cross-camera matches")
    return (*tracks.arrays(), matches)


def measurements(scene, model, available, *, root, poses, cache, refresh, pairs, device,
                 warp_poses=None):
    files = [poses, *sorted((root / "sparse_metric").glob("*.bin")), *scene.paths,
             *sorted(path for _, path in available.values())]
    side = scene.side if warp_poses is None else warp_poses
    pose_key = hashlib.sha256(side.tobytes()).hexdigest()
    settings = (scene.camera, scene.size, scene.K.tolist(), scene.mirrored, pairs, device, pose_key)
    fields = ("pixels", "cameras", "edges", "cross") if warp_poses is None else ("cross",)
    return cached_matches(cache, refresh, code=__file__,
                          files=files, settings=settings, fields=fields,
                          compute=lambda: collect(scene, model, available, device, pairs, warp_poses))
