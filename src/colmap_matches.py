"""Import COLMAP keypoints and geometrically verified correspondences."""
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np


def database_matches(path, images, size, max_gap=None):
    """Return OpenCV pixel centers, frame indices and time-ordered match edges."""
    frames = {p.stem: i for i, p in enumerate(images)}
    if len(frames) != len(images):
        raise ValueError("Duplicate input image stems")
    blocks = [None] * len(images)
    index = {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        rows = db.execute("""
            SELECT i.image_id, i.name, c.width, c.height, k.rows, k.cols, k.data
            FROM images i JOIN cameras c USING(camera_id) JOIN keypoints k USING(image_id)
        """)
        for image_id, name, w, h, n, cols, data in rows:
            frame = frames.get(Path(name).stem)
            if frame is None:
                continue
            if blocks[frame] is not None:
                raise ValueError(f"Ambiguous database image name: {name}")
            if (w, h) != size:
                raise ValueError(f"Database image size mismatch for {name}: {(w, h)} vs {size}")
            if cols not in (2, 4, 6) or len(data or b"") != 4 * n * cols:
                raise ValueError(f"Invalid keypoint data for {name}")
            xy = np.frombuffer(data or b"", "<f4").reshape(n, cols)[:, :2]
            if not np.isfinite(xy).all():
                raise ValueError(f"Non-finite keypoints for {name}")
            blocks[frame] = xy.astype(np.float64) - 0.5
            index[image_id] = frame

        for image, block in zip(images, blocks):
            if block is None:
                raise ValueError(f"No database keypoints for {image.name}")
        counts = np.array([len(x) for x in blocks])
        offsets = np.cumsum(counts) - counts
        edges = []
        for pair, n, cols, data in db.execute(
                "SELECT pair_id, rows, cols, data FROM two_view_geometries WHERE rows > 0"):
            a, b = divmod(pair, 2147483647)
            if a not in index or b not in index:
                continue
            i, j = index[a], index[b]
            if max_gap is not None and abs(i - j) > max_gap:
                continue
            if i == j or cols != 2 or len(data or b"") != 8 * n:
                raise ValueError(f"Invalid database match pair {pair}")
            matches = np.frombuffer(data, "<u4").reshape(n, 2)
            if np.any(matches.max(axis=0) >= counts[[i, j]]):
                raise ValueError(f"Keypoint index out of bounds for pair {pair}")
            ids = matches + offsets[[i, j]]
            # The epipolar validation expects consecutive edges in forward time.
            edges.append(ids if i < j else ids[:, ::-1])
    if not edges:
        raise ValueError("No verified COLMAP matches between selected images")
    pairs = np.vstack(edges)
    print(f"COLMAP: {counts.sum()} keypoints, {len(pairs)} verified matches "
          f"across {len(edges)} pairs", flush=True)
    return np.vstack(blocks), np.repeat(np.arange(len(images), dtype=np.int32), counts), pairs
