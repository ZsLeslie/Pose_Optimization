"""Common temporal match filtering, indexing and on-disk cache."""
from collections import deque
import hashlib
from pathlib import Path

import cv2 as cv
import numpy as np

import camera_io


def cached_matches(cache, refresh, *, code, files, settings, fields, compute):
    if cache is None:
        return compute()
    if cache.suffix.lower() != ".npz":
        raise ValueError("Feature cache path must end in .npz")
    digest = hashlib.sha256()
    for source in (__file__, camera_io.__file__, code):
        digest.update(Path(source).read_bytes())
    digest.update(repr((cv.__version__, settings, fields)).encode())
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    key = digest.hexdigest()
    if cache.is_file() and not refresh:
        with np.load(cache, allow_pickle=False) as data:
            if str(data["key"]) == key:
                print(f"Reusing verified feature cache: {cache}", flush=True)
                return tuple(data[field] for field in fields)
    matches = compute()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, key=key, **dict(zip(fields, matches, strict=True)))
    return matches


def temporal_inliers(a, b, links):
    """Filter matched feature indices in full-resolution coordinates."""
    if len(links) < 12:
        return None
    F, mask = cv.findFundamentalMat(a[links[:, 0]], b[links[:, 1]],
                                    cv.USAC_MAGSAC, 3., .999, 5000)
    if F is None or mask is None or mask.sum() < 12:
        return None
    return links[mask.ravel().astype(bool)]


class TemporalMatches:
    """Match against the previous two frames and index observations globally."""

    def __init__(self):
        self.recent = deque(maxlen=2)
        self.pixels = []
        self.cameras = []
        self.edges = []
        self.offset = 0
        self.count = 0

    def add(self, xy, features, match, *, newest_first=False):
        previous = reversed(self.recent) if newest_first else self.recent
        for start, prev_xy, prev_features in previous:
            links = temporal_inliers(prev_xy, xy, match(prev_features, features))
            if links is not None:
                self.edges.append(links + [start, self.offset])
                self.count += len(links)
        self.recent.append((self.offset, xy, features))
        self.cameras.append(np.full(len(xy), len(self.pixels), dtype=int))
        self.pixels.append(xy)
        self.offset += len(xy)

    def arrays(self):
        if not self.edges:
            raise ValueError("No usable temporal feature matches")
        return np.vstack(self.pixels), np.concatenate(self.cameras), np.vstack(self.edges)
