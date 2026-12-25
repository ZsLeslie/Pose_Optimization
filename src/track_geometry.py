"""Track separation, shared rotation refinement and epipolar diagnostics."""
import numpy as np
from scipy import sparse
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from bundle_adjustment import mv, skew


def split_tracks(cam, edges):
    graph = sparse.coo_matrix((np.ones(len(edges)), edges.T), shape=(len(cam), len(cam)))
    n, labels = sparse.csgraph.connected_components(graph, directed=False)
    # Discard components with two different keypoints from one image.
    codes, counts = np.unique(labels.astype(np.int64) * (cam.max()+1) + cam,
                              return_counts=True)
    valid = np.bincount(labels) >= 2
    valid[codes[counts > 1] // (cam.max()+1)] = False
    test = np.random.default_rng(2026).random(n) < 0.2
    train_ids = np.flatnonzero(valid[labels] & ~test[labels])
    _, point = np.unique(labels[train_ids], return_inverse=True)
    edge_track = labels[edges[:, 0]]
    adj = np.diff(cam[edges], axis=1).ravel() == 1
    fit = edges[adj & valid[edge_track] & ~test[edge_track]]
    hold = edges[adj & valid[edge_track] & test[edge_track]]
    if not len(fit) or not len(hold):
        raise ValueError("Not enough independent tracks")
    return train_ids, point.ravel(), fit, hold


def sampson_residual(F, x, y):
    """Signed Sampson residual for paired homogeneous image points."""
    l = mv(F, x)
    r = mv(F.transpose(0, 2, 1), y)
    denom = np.sqrt((l[:, :2]**2 + r[:, :2]**2).sum(axis=1))
    return np.sum(l*y, axis=1) / np.maximum(denom, 1e-15)


def epipolar_data(edges, cam, pixels, K):
    a, b = edges.T
    ia = cam[a]
    x, y = [np.c_[pixels[ids], np.ones(len(ids))] for ids in (a, b)]
    Ki = np.linalg.inv(K)

    def errors(R, C):
        rel = R[1:] @ R[:-1].transpose(0, 2, 1)
        t = mv(R[1:], C[:-1] - C[1:])
        F = Ki.T @ skew(t) @ rel @ Ki
        return sampson_residual(F[ia], x, y)

    return errors


def align(R, C, fit, cam, pixels, K):
    # Near-straight motion poorly constrains rotation around the travel axis.
    t = mv(R[1:], C[:-1] - C[1:])
    if (np.linalg.norm(t, axis=1) < 1e-6).any():
        raise ValueError("Zero baseline between adjacent camera centers")
    axis = np.median(t / np.linalg.norm(t, axis=1, keepdims=True), axis=0)
    basis = np.linalg.svd(axis[None])[2][1:].T
    rng = np.random.default_rng(42)
    pairs = cam[fit[:, 0]]
    ids = []
    for i in range(len(C) - 1):
        group = np.flatnonzero(pairs == i)
        if len(group) >= 10:
            ids.extend(rng.choice(group, min(len(group), 100), replace=False))
    if len(ids) < 30:
        raise ValueError("Insufficient adjacent training matches")
    errors = epipolar_data(fit[ids], cam, pixels, K)

    def correction(a):
        return Rotation.from_rotvec(basis @ a).as_matrix()

    result = least_squares(lambda a: errors(correction(a) @ R, C), np.zeros(2),
                           bounds=(-0.13, 0.13), loss="soft_l1", f_scale=2.0)
    if not result.success or np.any(result.active_mask):
        raise RuntimeError("Shared rotation fit failed or reached its bound")
    return correction(result.x)


def stats(x):
    return {"median": float(np.median(x)), "p90": float(np.percentile(x, 90)),
            "max": float(np.max(x)), "rms": float(np.sqrt(np.mean(x*x)))}


def validate(stages, hold, cam, xy, K):
    fn = epipolar_data(hold, cam, xy, K)
    pairs = np.unique(cam[hold[:, 0]])
    records = {}
    by_stage = {}
    for name, (R, C) in stages.items():
        e = np.abs(fn(R, C))
        medians = np.array([np.median(e[cam[hold[:, 0]] == i]) for i in pairs])
        records[name] = {"pair_median_px": stats(medians), "all_matches_px": stats(e),
                         "fraction_under_3px": float(np.mean(e < 3))}
        by_stage[name] = medians
        print(f"Held-out {name}: {np.median(medians):.3f} px", flush=True)
    records["pairs_improved_over_initial"] = int(np.sum(by_stage["final"] < by_stage["initial"]))
    records["pairs"] = len(pairs)
    records["matches"] = len(hold)
    return records
