"""Supplement sparse mid-camera matches at measured COLMAP keypoints."""
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

import cross_matching as cm
from camera_io import read_image
from feature_matching import cached_matches


# Virtual size, patch half-size, search radius, target blur and minimum ZNCC.
# The oblique front view has much lower resolution along the tunnel axis.
SCALES = (
    ((448, 128), (29, 14), (24, 41), (.9, 1.4), .35),
    ((640, 160), (42, 17), (34, 52), (1.15, 2.), .30),
)


def texture(image, clahe):
    image = clahe.apply(image)
    smooth = cv.GaussianBlur(image, (0, 0), 4., sigmaY=3.)
    return cv.addWeighted(image, 2., smooth, -2., 128.)


def peak(source, target, center, radius, search, minimum):
    x, y = center
    w, h = radius
    a, b = search
    patch = source[y-h:y+h+1, x-w:x+w+1]
    if patch.std() < 4:
        return None
    x0, y0 = max(0, x-w-a), max(0, y-h-b)
    area = target[y0:y+h+b+1, x0:x+w+a+1]
    corr = cv.matchTemplate(area, patch, cv.TM_CCOEFF_NORMED)
    _, score, _, (dx, dy) = cv.minMaxLoc(corr)
    if score < minimum:
        return None
    # Measure ambiguity outside the local peak, especially on repeated ceiling panels.
    corr[max(dy-5, 0):dy+6, max(dx-6, 0):dx+7] = -1
    return np.array([x0+w+dx, y0+h+dy]), score, score - cv.minMaxLoc(corr)[1]


def match_scale(front, target, H, observations, scale, A, clahe):
    size, radius, search, _, minimum = scale
    warped = cv.warpPerspective(front, A @ H, size)
    ref = texture(cv.GaussianBlur(warped, (3, 3), .65), clahe)
    pts = cm.transform(A @ H, observations)
    inside = ((pts > radius) & (pts < np.subtract(size, radius) - 1)).all(1)
    inv = np.linalg.inv(A)
    found = {}
    for k in np.flatnonzero(inside):
        src = np.rint(pts[k]).astype(int)
        forward = peak(ref, target, src, radius, search, minimum)
        if forward is None:
            continue
        dst, score, gap = forward
        reverse = peak(target, ref, dst, radius, search, minimum)
        if reverse is None or np.linalg.norm(reverse[0] - src) > 3:
            continue
        xy = cm.transform(inv, (dst + pts[k] - src)[None])[0]
        found[k] = (xy, score, gap, reverse[2])
    return found


def collect(scene, model, front_paths, cross, poses):
    """Rebuild the same planes and use only pairs actually matched by LightGlue."""
    cv.setNumThreads(3)
    rng = np.random.default_rng(2026)
    X = np.array([model.points3D[k].xyz for k in model.points3D.keys()])
    clahe = cv.createCLAHE(3., (8, 4))
    transforms = [cm.resize_matrix(scene.size, s[0]) for s in SCALES]

    @lru_cache(maxsize=12)
    def reference(j):
        image = model.find_image_with_name(scene.frames[j]["front_image_name"])
        camera = image.camera
        gray = read_image(front_paths[j], (camera.width, camera.height))
        xy = np.array([p.xy for p in image.points2D if p.has_point3D()]) - .5
        return gray, cm.front_intrinsics(camera), xy

    matches = []
    for i, pose in enumerate(poses):
        plane = cm.wall_patch(X, pose, scene.K, scene.size, rng)
        if plane is None:
            continue
        refs = np.unique(cross[cross[:, 0] == i, 1].astype(int))
        if not len(refs):
            continue
        _, center, normal = plane
        image = read_image(scene.paths[i], scene.size, mirrored=scene.mirrored)
        targets = []
        for size, _, _, (sx, sy), _ in SCALES:
            small = cv.resize(image, size, interpolation=cv.INTER_AREA)
            targets.append(texture(cv.GaussianBlur(small, (0, 0), sx, sigmaY=sy), clahe))
        for j in refs:
            front, Kf, obs = reference(j)
            H = cm.plane_warp(scene.front[j], pose, Kf, scene.K, center, normal)
            if H is None or not len(obs):
                continue
            low, high = [match_scale(front, target, H, obs, scale, A, clahe)
                         for target, scale, A in zip(targets, SCALES, transforms, strict=True)]
            for k, (x, score, gap, back_gap) in low.items():
                if k not in high:
                    continue
                y, second, gap2, back_gap2 = high[k]
                if min(gap + gap2, back_gap + back_gap2) <= .02:
                    continue
                if np.all(np.abs(x-y) < (18., 36.)):
                    matches.append([i, j, *obs[k], *((x+y)/2), (score+second)/2])
    return (np.asarray(matches, dtype=float).reshape(-1, 7),)


def supplement(scene, model, available, cross, poses, source, refresh):
    # The verified parent cache covers input images, model, intrinsics and warp poses.
    front_paths = dict(available.values())
    extra, = cached_matches(source.with_suffix(".landmarks.npz"), refresh, code=__file__,
                            files=[source, Path(cm.__file__)], settings=(), fields=("cross",),
                            compute=lambda: collect(scene, model, front_paths, cross, poses))
    return extra
