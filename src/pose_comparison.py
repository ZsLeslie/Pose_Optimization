"""Paired pose evaluation on fixed feature observations and held-out LiDAR strips."""
import json

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from left_ba import triangulate
from left_geometry import epipolar_data
from left_lidar import read_xyz, training_mask
from left_matches import camera_pixels, match


def orb_pairs(images, size, K, dist, mirrored):
    """Generate adjacent matches independently of either optimization."""
    cv.setNumThreads(4)
    cv.setRNGSeed(42)
    orb = cv.ORB_create(nfeatures=3500)
    matcher = cv.BFMatcher(cv.NORM_HAMMING)
    pixels, cameras = [], []
    previous = None
    for i, path in enumerate(images):
        gray = cv.imread(str(path), cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION)
        if gray is None or gray.shape[::-1] != size:
            raise ValueError(f"Unreadable image or size mismatch: {path}")
        keys, desc = orb.detectAndCompute(gray, None)
        if len(keys) < 12:
            previous = None
            continue
        xy = camera_pixels([k.pt for k in keys], size[0], K, dist, mirrored)
        if previous is not None:
            ids = match(previous, (xy, desc), matcher)
            if ids is not None:
                a, b = ids.T
                pixels.append(np.stack([previous[0][a], xy[b]], axis=1).reshape(-1, 2))
                cameras.append(np.tile([i - 1, i], len(ids)))
        previous = (xy, desc)
    if not pixels:
        raise ValueError("No usable ORB validation pairs")
    cam = np.concatenate(cameras)
    return np.vstack(pixels), cam, np.arange(len(cam)).reshape(-1, 2)


def read_trajectory(path, camera, frames):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    by_name = {f["front_image_name"]: f["poses"][camera] for f in data["frames"]}
    names = [f["front_image_name"] for f in frames]
    if len(data["frames"]) != len(names) or set(by_name) != set(names):
        raise ValueError(f"Frame names do not match the input trajectory: {path}")
    poses = np.array([by_name[name]["camera_from_world"] for name in names])
    R = poses[:, :3, :3]
    C = -(R.transpose(0, 2, 1) @ poses[:, :3, 3:4])[:, :, 0]
    return R, C


def compare(paths, camera, frames, K, pixels, cameras, hold, lidar):
    trajectories = [read_trajectory(path, camera, frames) for path in paths]
    errors = epipolar_data(hold, cameras, pixels, K)
    pair = cameras[hold[:, 0]]
    groups = [np.flatnonzero(pair == i) for i in np.unique(pair)]
    print(f"Same {len(hold)} held-out matches across {len(groups)} adjacent pairs")
    for path, (R, C) in zip(paths, trajectories):
        residual = np.abs(errors(R, C))
        p50, p90 = np.percentile([np.median(residual[g]) for g in groups], [50, 90])
        print(f"{path}: pair Sampson median {p50:.4f} px, p90 {p90:.4f} px")
    if lidar is None:
        return

    # Triangulate each pair independently, without optimizing points against LiDAR.
    ids = hold.ravel()
    point = np.repeat(np.arange(len(hold)), 2)
    clouds, valid = zip(*(triangulate(R, C, K, cameras[ids], point, pixels[ids])
                          for R, C in trajectories))
    # Choose the same strip samples symmetrically, independent of input order.
    mid_z = np.mean([cloud[:, 2] for cloud in clouds], axis=0)
    common = np.all(valid, axis=0)
    mask = common & (np.abs(mid_z % 1 - .5) < .06)
    print(f"Common valid triangulations: {common.sum()}, shared strip samples: {mask.sum()}")
    laser = read_xyz(lidar)
    test = laser[~training_mask(laser)]
    if not len(test) or mask.sum() < 30:
        raise ValueError("Insufficient samples for paired LiDAR validation")
    tree = cKDTree(test)
    for path, cloud in zip(paths, clouds):
        distances = tree.query(cloud[mask], workers=4)[0] * 100
        p50, p90 = np.percentile(distances, [50, 90])
        print(f"{path}: held-out LiDAR median {p50:.3f} cm, p90 {p90:.3f} cm")
