"""RootSIFT descriptors and mutual nearest-neighbor matching."""
import cv2 as cv
import numpy as np

from camera_io import read_image
from feature_matching import TemporalMatches, cached_matches


def features(path, sift, size):
    gray = read_image(path, size)
    small = cv.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
    keys, desc = sift.detectAndCompute(small, None)
    if len(keys) < 8:
        raise ValueError(f"Insufficient features: {path}")
    xy = (np.array([k.pt for k in keys]) + 0.5) * (np.array(size) / small.shape[::-1]) - 0.5
    return xy, np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1e-9))


def match(a, b):
    matcher = cv.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))

    def nearest(x, y):
        return {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(x, y, k=2)
                if m.distance < 0.78 * n.distance}

    ab, ba = nearest(a, b), nearest(b, a)
    return np.array([(i, j) for i, j in ab.items() if ba.get(j) == i], dtype=int).reshape(-1, 2)


def collect(images, size):
    cv.setNumThreads(4)
    cv.setRNGSeed(42)
    sift = cv.SIFT_create(nfeatures=3000, contrastThreshold=0.025)
    tracks = TemporalMatches()
    for j, path in enumerate(images):
        xy, descriptors = features(path, sift, size)
        tracks.add(xy, descriptors, match, newest_first=True)
        if j % 10 == 0 or j + 1 == len(images):
            print(f"Matched {j + 1}/{len(images)}", flush=True)
    return tracks.arrays()


def measurements(images, size, cache=None, refresh=False):
    # These cached coordinates precede mirroring and undistortion.
    return cached_matches(cache, refresh, code=__file__, files=images, settings=size,
                          fields=("raw_xy", "cam", "edges"), compute=lambda: collect(images, size))
