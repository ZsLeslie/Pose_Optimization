"""Shared rig parameters and robust point-to-plane factors for metric BA."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from left_ba import bundle, triangulate


def read_xyz(path):
    with path.open("rb") as f:
        if f.readline().strip() != b"ply" or not f.readline().startswith(b"format ascii"):
            raise ValueError("Expected an ASCII PLY")
        n, properties = 0, []
        for line in f:
            if line.startswith(b"element vertex"):
                n = int(line.split()[-1])
            elif line.startswith(b"property"):
                properties.append(line.split()[-1])
            elif line.strip() == b"end_header":
                break
        if properties[:3] != [b"x", b"y", b"z"] or n <= 0:
            raise ValueError("Expected nonempty PLY with XYZ first")
        xyz = np.loadtxt(f, max_rows=n, usecols=(0, 1, 2), ndmin=2)
    if len(xyz) != n or not np.isfinite(xyz).all():
        raise ValueError("Incomplete or invalid cloud")
    return xyz


@dataclass
class Rig:
    # D is a left-multiplied correction in left-camera coordinates.
    # offset is a change of optical center in the front camera frame (meters).
    U: np.ndarray
    D: np.ndarray
    offset: np.ndarray
    # The tunnel walls give little information along the front optical axis.
    scale = np.array([.03, .06, .03, .010, .015, .002])

    def reference(self, R0, C0):
        return self.D @ R0, C0 + self.U @ self.offset

    def transform(self, shared):
        result = np.eye(4)
        result[:3, :3] = self.D @ shared[:3, :3]
        center = -shared[:3, :3].T @ shared[:3, 3] + self.offset
        result[:3, 3] = -result[:3, :3] @ center
        return result

    def updated(self, ds):
        return Rig(self.U, Rotation.from_rotvec(ds[:3]).as_matrix() @ self.D,
                   self.offset + ds[3:])

    def vector(self):
        return np.r_[Rotation.from_matrix(self.D).as_rotvec(), self.offset]

    def cost(self):
        return np.sum((self.vector() / self.scale)**2)

    def blocks(self, prior, sigma):
        # Linearize small relative rotations with isotropic per-frame weights.
        J = np.zeros((len(prior), 6, 6))
        J[:, :3, :3] = -np.eye(3)
        J[:, 3:, 3:] = -self.U
        cross = (J / sigma[None, :, None]**2).reshape(-1, 6)
        H = J.reshape(-1, 6).T @ cross + np.diag(1 / self.scale**2)
        g = cross.T @ prior.ravel() + self.vector() / self.scale**2
        return cross, H, g


@dataclass
class Planes:
    ids: np.ndarray
    centers: np.ndarray
    normals: np.ndarray
    sigma: float
    cutoff: float

    def residual(self, X):
        return np.sum((X[self.ids] - self.centers) * self.normals, axis=1)

    def cost(self, X):
        return (self.cutoff / self.sigma)**2 * np.log1p((self.residual(X) / self.cutoff)**2).sum()

    def accumulate(self, X, H, g):
        r = self.residual(X)
        w = 1 / (self.sigma**2 * (1 + (r / self.cutoff)**2))
        H[self.ids] += (w[:, None] * self.normals)[:, :, None] * self.normals[:, None, :]
        g[self.ids] += (w*r)[:, None] * self.normals


def associate(tree, X, distance, sigma, cutoff):
    # Fit a local plane near the closest laser sample. Query around the
    # sample itself so a remote point cannot bridge multiple surfaces.
    d, i = tree.query(X, workers=4)
    ids = np.flatnonzero(d < distance)
    radius, idx = tree.query(tree.data[i[ids]], k=32, workers=4)
    patch = tree.data[idx]
    centers = patch.mean(axis=1)
    A = patch - centers[:, None, :]
    values, vectors = np.linalg.eigh(A.transpose(0, 2, 1) @ A / A.shape[1])
    normals = vectors[:, :, 0]
    diff = X[ids] - centers
    tangent = diff - (diff * normals).sum(axis=1, keepdims=True) * normals
    good = ((radius[:, -1] < .095) & (values[:, 1] > .005**2)
            & (values[:, 0] < .08 * values[:, 1])
            & (np.linalg.norm(tangent, axis=1) < .04))
    if good.sum() < 100:
        raise ValueError("Too few local laser planes. Check units, frame and overlap.")
    return Planes(ids[good], centers[good], normals[good], sigma, cutoff)


def training_mask(laser):
    return np.abs((laser[:, 2] % 1.) - .5) >= .10


def refine(laser, U, r, c, X, cam, point, xy, prior, sigma, max_iter):
    # Reserve consecutive 20 cm sections every meter before any neighbor search.
    fit = training_mask(laser)
    if min(fit.sum(), (~fit).sum()) < 100:
        raise ValueError("Not enough laser coverage along the world Z axis")
    tree = cKDTree(laser[fit])
    rig = Rig(U, np.eye(3), np.zeros(3))
    logs = []
    for dist, weight_scale, cutoff in [(.18, 2., .06), (.14, 1., .04),
                                       (.10, 1., .025), (.08, 1., .02)]:
        planes = associate(tree, X, dist, sigma * weight_scale, cutoff)
        r, c, X, err, costs, rig = bundle(r, c, X, cam, point, xy, *prior,
                                         huber=1.5, max_iter=min(max_iter, 20),
                                         planes=planes, rig=rig)
        logs.append({"plane_count": len(planes.ids), "gate_m": dist, "sigma_m": planes.sigma,
                     "cauchy_m": cutoff, "cost": costs})
        print(f"Planes {len(planes.ids)}, rotation (deg) {np.rad2deg(rig.vector()[:3]).round(3)}, "
              f"offset (mm) {(rig.offset*1000).round(2)}", flush=True)
    return r, c, X, err, rig, logs


def check_alignment(laser, baseline, final, stages, hold, cameras, pixels, K):
    """Use identical tracks and samples before and after, including unseen rays."""
    def distances(tree, clouds):
        stats = {}
        for label, cloud in zip(("visual", "joint"), clouds):
            d = tree.query(cloud, workers=4)[0]
            stats[label] = {"median_m": float(np.median(d)), "p90_m": float(np.percentile(d, 90)),
                            "fraction_over_15cm": float(np.mean(d > .15))}
        return stats

    result = {"all_points": distances(cKDTree(laser), [baseline, final])}
    # Re-triangulate held-out feature pairs without plane factors, using only poses.
    # Select the central part of each withheld strip from the visual solution.
    ids = hold.ravel()
    point = np.repeat(np.arange(len(hold)), 2)
    clouds = [triangulate(*stages[k], K, cameras[ids], point, pixels[ids])
              for k in ("visual", "final")]
    a, good = clouds[0]
    b, ok = clouds[1]
    mask = good & (np.abs(a[:, 2] % 1. - .5) < .06)
    if mask.sum() < 30 or not np.isfinite(b[mask]).all():
        raise ValueError("Insufficient held-out pairs within laser validation strips")
    test_laser = laser[~training_mask(laser)]
    result["held_out_laser_points"] = len(test_laser)
    result["held_out_pairs"] = int(mask.sum())
    result["invalid_after"] = int((mask & ~ok).sum())
    result["held_out_triangulation"] = distances(cKDTree(test_laser), [a[mask], b[mask]])
    for key in ("all_points", "held_out_triangulation"):
        v, j = [result[key][k]["median_m"] for k in ("visual", "joint")]
        print(f"{key}: {v*100:.2f} -> {j*100:.2f} cm", flush=True)
        if j >= v:
            raise RuntimeError(f"Laser agreement did not improve on {key}")
    return result
