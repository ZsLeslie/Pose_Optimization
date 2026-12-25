"""Refine left or right poses using fixed front landmarks and side-camera tracks."""
import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from bundle_adjustment import (bundle, mv, normal_blocks, project, projection_jacobians,
                               prune, skew, triangulate_tracks)
from camera_io import load_camera, pose_path, validate_output
from camera_rig import Rig
from colmap_export import export_result
from cross_matching import front_intrinsics, load_front_model, measurements
from track_geometry import epipolar_data, sampson_residual, split_tracks, stats, validate


@dataclass
class Anchors:
    cam: np.ndarray
    xyz: np.ndarray
    xy: np.ndarray
    pid: np.ndarray
    match: np.ndarray
    # Both side cameras map the front optical axis to their vertical axis.
    sigma = np.array([10., 40.])
    cutoff = 2.5

    def subset(self, keep):
        return Anchors(self.cam[keep], self.xyz[keep], self.xy[keep], self.pid[keep],
                       self.match[keep])

    def epipolar(self, R, C, K, front, Kf):
        """Sampson distance using the original matched front and side pixels."""
        j = self.match[:, 1].astype(int)
        rel = R[self.cam] @ front[j, :3, :3].transpose(0, 2, 1)
        t = -mv(R[self.cam], C[self.cam]) - mv(rel, front[j, :3, 3])
        F = np.linalg.inv(K).T @ skew(t) @ rel @ np.linalg.inv(Kf[j])
        x = np.c_[self.match[:, 2:4], np.ones(len(j))]
        y = np.c_[self.xy, np.ones(len(j))]
        return np.abs(sampson_residual(F, x, y))

    def residual(self, R, C, K):
        uv, y = project(R, C, self.xyz, self.cam, np.arange(len(self.cam)), K)
        return uv - self.xy, y

    def cost(self, R, C, K):
        error, y = self.residual(R, C, K)
        if np.any(y[:, 2] <= .05):
            return np.inf
        return self.cutoff**2 * np.log1p(((error / (self.sigma*self.cutoff))**2).sum(1)).sum()

    def accumulate(self, R, C, K, H, g):
        error, y = self.residual(R, C, K)
        w = 1 / np.sqrt(1 + ((error / (self.sigma*self.cutoff))**2).sum(1))
        weight = w[:, None] / self.sigma
        Jc, _ = projection_jacobians(y, R[self.cam], K, weight)
        h, b = normal_blocks(Jc, error * weight, self.cam, len(R))
        H += h
        g += b


def associate(model, frames, cross, R, C, K):
    # Associate landmarks in the measured front image coordinates.
    cam, ref = cross[:, :2].astype(int).T
    score = cross[:, 6]
    dist = np.full(len(cam), np.inf)
    pid = np.full(len(cam), -1, dtype=np.int64)
    for j in np.unique(ref):
        image = model.find_image_with_name(frames[j]["front_image_name"])
        obs = [p for p in image.points2D if p.has_point3D()]
        if not obs:
            continue
        tree = cKDTree(np.array([p.xy for p in obs]) - .5)
        ids = np.flatnonzero(ref == j)
        d, k = tree.query(cross[ids, 2:4])
        pid[ids] = np.array([p.point3D_id for p in obs])[k]
        dist[ids] = d
    ids = np.flatnonzero((dist <= 5.) & (score >= .2))
    if not len(ids):
        raise ValueError("No matches close to a triangulated front observation")
    # A side keypoint and a 3D landmark can each be used only once per image.
    selected, landmarks, features = [], set(), set()
    for k in ids[np.argsort(dist[ids] - 2 * score[ids])]:
        mark = (cam[k], pid[k])
        key = (cam[k], *cross[k, 4:6])
        if mark not in landmarks and key not in features:
            selected.append(k)
            landmarks.add(mark)
            features.add(key)
    xyz = np.array([model.points3D[k].xyz for k in pid[selected]])
    a = Anchors(cam[selected], xyz, cross[selected, 4:6], pid[selected], cross[selected])
    e, y = a.residual(R, C, K)
    a = a.subset((y[:, 2] > .15) & (np.abs(e[:, 0]) < 140) & (np.abs(e[:, 1]) < 500))
    unique, inverse = np.unique(a.pid, return_inverse=True)
    hold = (np.random.default_rng(2026).random(len(unique)) < .2)[inverse.ravel()]
    if min(hold.sum(), (~hold).sum()) < 30:
        raise ValueError("Insufficient distinct front landmarks for fitting and validation")
    return a.subset(~hold), a.subset(hold)


def initialize(R, C, U, K, anchors, temporal):
    # Start with exactly the CAD poses. Use a common six-DOF increment first.
    def fun(v):
        r = Rotation.from_rotvec(v[:3]).as_matrix() @ R
        c = C + U @ v[3:]
        e, _ = anchors.residual(r, c, K)
        return np.r_[(e / anchors.sigma).ravel(), temporal(r, c) / 2., v / Rig.scale]

    v = np.zeros(6)
    for scale in (4., 1.):
        result = least_squares(fun, v, loss="soft_l1", f_scale=scale,
                               bounds=(-.15, .15), max_nfev=50)
        if not result.success or np.any(result.active_mask):
            raise RuntimeError("Unstable shared pose initialization")
        v = result.x
    print("Shared initialization (deg, m):", np.r_[np.rad2deg(v[:3]), v[3:]], flush=True)
    return Rig(U, Rotation.from_rotvec(v[:3]).as_matrix(), v[3:])


def solve(scene, model, matches):
    frames, K = scene.frames, scene.K
    front, side = scene.front, scene.side
    pixels, cameras, edges, cross = matches
    R = side[:, :3, :3]
    C = np.linalg.inv(side)[:, :3, 3]
    U = front[:, :3, :3].transpose(0, 2, 1)
    train, test = associate(model, frames, cross, R, C, K)
    print(f"Front anchor observations: {len(train.cam)} train, {len(test.cam)} held out", flush=True)
    ids, point, fit, hold = split_tracks(cameras, edges)
    temporal = epipolar_data(fit[::4], cameras, pixels, K)
    rig = initialize(R, C, U, K, train, temporal)
    r, c = rig.reference(R, C)
    X, cam, point, xy = triangulate_tracks(r, c, K, cameras, pixels, ids, point)
    stages = {"initial": (R, C), "shared": (r, c)}
    for huber, gate in [(3., 6.), (1.5, 4.)]:
        err, depth = train.residual(r, c, K)
        good = (depth[:, 2] > .1) & (np.linalg.norm(err / train.sigma, axis=1) < gate)
        anchors = train.subset(good)
        if len(anchors.cam) < 50 or len(np.unique(anchors.cam)) < 3:
            raise ValueError("Insufficient front anchors after geometric filtering")
        r, c, X, err, _, rig = bundle(r, c, X, cam, point, xy, K, R, C, .15, .002,
                                      huber, 20, rig=rig, anchors=anchors)
        X, cam, point, xy = prune(X, cam, point, xy, err < gate)
        print("Shared correction (deg, m):", np.r_[np.rad2deg(rig.vector()[:3]), rig.offset])
    stages["final"] = (r, c)
    validation = validate(stages, hold, cameras, pixels, K)
    reproj, sampson = {}, {}
    Kf = np.array([front_intrinsics(model.find_image_with_name(f["front_image_name"]).camera)
                   for f in frames])
    for name, (rot, center) in stages.items():
        err, depth = test.residual(rot, center, K)
        if np.any(depth[:, 2] <= 0):
            raise ValueError("Invalid validation depth")
        reproj[name] = stats(np.linalg.norm(err, axis=1))
        sampson[name] = stats(test.epipolar(rot, center, K, front, Kf))
        print(f"Held-out front landmark reprojection {name}: {reproj[name]}")
    counts = np.bincount(anchors.cam, minlength=len(R))
    observations = np.bincount(cam, minlength=len(R))
    report = dict(camera=scene.camera, cross_matches=len(cross), temporal_matches=len(edges),
                  training_anchors=len(anchors.cam), training_landmarks=len(np.unique(anchors.pid)),
                  validation_anchors=len(test.cam), validation_landmarks=len(np.unique(test.pid)),
                  held_out_reprojection_px=reproj, held_out_temporal=validation,
                  held_out_cross_sampson_px=sampson,
                  frames_without_anchors=int((counts == 0).sum()),
                  temporal_points=len(X), temporal_observations=len(cam),
                  shared_rotation_correction_deg=np.rad2deg(rig.vector()[:3]).tolist(),
                  shared_center_offset_front_m=rig.offset.tolist(),
                  frames=[{"front": f["front_image_name"], scene.camera: p.name,
                           "anchors": int(n), "temporal_observations": int(o)}
                          for f, p, n, o in zip(frames, scene.paths, counts, observations, strict=True)])
    report[f"{scene.camera}_from_front"] = rig.transform(side[0] @ np.linalg.inv(front[0])).tolist()
    if (sampson["final"]["median"] >= sampson["initial"]["median"] or
            reproj["final"]["median"] >= reproj["initial"]["median"] or
            validation["final"]["pair_median_px"]["median"] >= validation["initial"]["pair_median_px"]["median"]):
        raise RuntimeError("Expected all three held-out median errors to improve")
    return (r, c, X, cam, point, xy), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--camera", choices=("left", "right"), default="left")
    parser.add_argument("--poses", type=Path)
    parser.add_argument("--output", type=Path, help="Default: ROOT/output/<camera>")
    parser.add_argument("--pairs", type=int, default=4, help="Maximum front views per side frame")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--refresh", action="store_true", help="Regenerate image matches")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    args.output = args.output or args.root / "output" / args.camera
    poses = pose_path(args.root, args.poses)
    scene = load_camera(args.root, args.camera, poses)
    validate_output(args.root, args.output, poses, scene.paths)
    model, available = load_front_model(args.root, scene)
    matches = measurements(scene, model, available, root=args.root, poses=poses,
                           cache=args.output / "matches.npz", refresh=args.refresh,
                           pairs=args.pairs, device=args.device)
    result, report = solve(scene, model, matches)
    report.update(poses_input=str(poses), method="ALIKED + LightGlue", max_front_views=args.pairs,
                  front_landmarks=model.num_points3D(),
                  missing_front_images=[f["front_image_name"] for f in scene.frames
                                        if not (args.root / "front_images" / f["front_image_name"]).is_file()])
    report[f"{scene.camera}_frames"] = len(scene.paths)
    report[f"{scene.camera}_undistorted"] = scene.dist is not None
    report[f"{scene.camera}_horizontal_flip"] = scene.mirrored
    export_result(args.output, scene, result)
    (args.output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Frames without direct front landmarks: {report['frames_without_anchors']}")


if __name__ == "__main__":
    main()
