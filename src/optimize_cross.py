"""Refine left, mid or right poses using fixed reference landmarks and temporal tracks."""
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
from camera_io import add_camera_argument, load_camera, pose_path, validate_output
from camera_rig import Rig
from colmap_export import export_result
from cross_matching import load_front_model, measurements
from landmark_matching import supplement
import side_references
from track_geometry import epipolar_data, sampson_residual, split_tracks, stats, validate


@dataclass
class Anchors:
    cam: np.ndarray
    xyz: np.ndarray
    xy: np.ndarray
    pid: np.ndarray
    match: np.ndarray
    weight: np.ndarray
    # All three cameras map the front optical axis to their vertical axis.
    sigma = np.array([10., 40.])
    cutoff = 2.5

    def subset(self, keep):
        return Anchors(self.cam[keep], self.xyz[keep], self.xy[keep], self.pid[keep],
                       self.match[keep], self.weight[keep])

    def inliers(self, r, c, K, gate):
        err, depth = self.residual(r, c, K)
        good = (depth[:, 2] > .1) & (np.linalg.norm(err / self.sigma, axis=1) < gate)
        return self.subset(good)

    def fill_missing_frames(self, previous):
        """Only reuse landmarks in frames where all new associations were lost."""
        keep = ~np.isin(previous.cam, self.cam)
        return Anchors(*(np.concatenate((getattr(self, key), getattr(previous, key)[keep]))
                         for key in ("cam", "xyz", "xy", "pid", "match", "weight")))

    def epipolar(self, R, C, K, reference_poses, Kf):
        """Sampson distance in the original reference and target pixel coordinates."""
        j = self.match[:, 1].astype(int)
        rel = R[self.cam] @ reference_poses[j, :3, :3].transpose(0, 2, 1)
        t = -mv(R[self.cam], C[self.cam]) - mv(rel, reference_poses[j, :3, 3])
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
        loss = np.log1p(((error / (self.sigma*self.cutoff))**2).sum(1))
        return self.cutoff**2 * (self.weight * loss).sum()

    def accumulate(self, R, C, K, H, g):
        error, y = self.residual(R, C, K)
        w = 1 / np.sqrt(1 + ((error / (self.sigma*self.cutoff))**2).sum(1))
        weight = (np.sqrt(self.weight) * w)[:, None] / self.sigma
        Jc, _ = projection_jacobians(y, R[self.cam], K, weight)
        h, b = normal_blocks(Jc, error * weight, self.cam, len(R))
        H += h
        g += b


class InvalidRound(ValueError):
    """The current warp did not yield a usable geometric solution."""


def reference_points(refs, ids):
    """Unpack model-local point IDs and downweight poorly triangulated side points."""
    xyz = np.empty((len(ids), 3))
    weight = np.ones(len(ids))
    for index, ref in enumerate(refs):
        centers = {im.image_id: im.projection_center() for im in ref.images}
        for k in np.flatnonzero(ids % len(refs) == index):
            point = ref.model.points3D[int(ids[k] // len(refs))]
            xyz[k] = point.xyz
            if ref.name == "front":
                continue
            rays = np.array([centers[e.image_id] for e in point.track.elements]) - point.xyz
            rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-9)
            angle = np.arccos(np.clip((rays @ rays.T).min(), -1., 1.))
            parallax = min(1., angle / np.deg2rad(5.))
            weight[k] = min(1., len(rays)/3.) * parallax / (1. + (point.error/2.)**2)
    return xyz, weight


def associate(refs, cross, R, C, K, held_out=None):
    # Reference images are indexed in contiguous blocks of len(R) views.
    cam, ref = cross[:, :2].astype(int).T
    score = cross[:, 6]
    dist = np.full(len(cam), np.inf)
    pid = np.full(len(cam), -1, dtype=np.int64)
    for j in np.unique(ref):
        source, frame = divmod(j, len(R))
        image = refs[source].images[frame]
        obs = [p for p in image.points2D if p.has_point3D()]
        if not obs:
            continue
        tree = cKDTree(np.array([p.xy for p in obs]) - .5)
        ids = np.flatnonzero(ref == j)
        d, k = tree.query(cross[ids, 2:4])
        # COLMAP IDs are local to each model, including in the validation split.
        pid[ids] = np.array([p.point3D_id for p in obs], dtype=np.int64)[k] * len(refs) + source
        dist[ids] = d
    valid = (dist <= 5.) & (score >= .2)
    features = set()
    if held_out is not None:
        # The same landmark may reappear in a different reference view after rewarping.
        valid &= ~np.isin(pid, held_out.pid)
        features.update((i, *xy) for i, xy in zip(held_out.cam, held_out.xy))
    ids = np.flatnonzero(valid)
    # A side keypoint and a 3D landmark can each be used only once per image.
    selected, landmarks = [], set()
    for k in ids[np.argsort(dist[ids] - 2 * score[ids])]:
        mark = (cam[k], pid[k])
        key = (cam[k], *cross[k, 4:6])
        if mark not in landmarks and key not in features:
            selected.append(k)
            landmarks.add(mark)
            features.add(key)
    if not selected:
        raise InvalidRound("No matches close to a usable triangulated reference observation")
    xyz, weight = reference_points(refs, pid[selected])
    a = Anchors(cam[selected], xyz, cross[selected, 4:6], pid[selected], cross[selected], weight)
    e, y = a.residual(R, C, K)
    return a.subset((weight > 0) & (y[:, 2] > .15)
                    & (np.abs(e[:, 0]) < 140) & (np.abs(e[:, 1]) < 500))


def split_anchors(a):
    """Reserve observations once, before the first pose update."""
    unique, inverse = np.unique(a.pid, return_inverse=True)
    hold = (np.random.default_rng(2026).random(len(unique)) < .2)[inverse.ravel()]
    if min(hold.sum(), (~hold).sum()) < 30:
        raise InvalidRound(f"Only {len(unique)} distinct reference points, {(~hold).sum()} training "
                           f"and {hold.sum()} validation observations, need at least 30 each")
    return a.subset(~hold), a.subset(hold)


def initialize(R, C, U, K, anchors, temporal):
    # Start with exactly the CAD poses. Use a common six-DOF increment first.
    def fun(v):
        r = Rotation.from_rotvec(v[:3]).as_matrix() @ R
        c = C + U @ v[3:]
        e, _ = anchors.residual(r, c, K)
        weighted = np.sqrt(anchors.weight)[:, None] * e / anchors.sigma
        return np.r_[weighted.ravel(), temporal(r, c) / 2., v / Rig.scale]

    v = np.zeros(6)
    for scale in (4., 1.):
        result = least_squares(fun, v, loss="soft_l1", f_scale=scale,
                               bounds=(-.15, .15), max_nfev=50)
        if not result.success or np.any(result.active_mask):
            raise RuntimeError("Unstable shared pose initialization")
        v = result.x
    print("Shared initialization (deg, m):", np.r_[np.rad2deg(v[:3]), v[3:]], flush=True)
    return Rig(U, Rotation.from_rotvec(v[:3]).as_matrix(), v[3:])


def warp_transforms(r, c):
    """Convert per-frame world-to-camera rotations and world centers to [R | -RC]."""
    poses = np.tile(np.eye(4), (len(r), 1, 1))
    poses[:, :3, :3] = r
    poses[:, :3, 3] = -mv(r, c)
    return poses


def refine_round(state, rig, train, K, R, C, previous=None):
    # R and C are always the original CAD reference. The estimated rig correction
    # is carried forward and must not be applied to the updated poses twice.
    r, c, X, cam, point, xy = state
    for huber, gate in [(3., 6.), (1.5, 4.)]:
        anchors = train.inliers(r, c, K, gate)
        fresh_count = len(anchors.cam)
        if not fresh_count:
            raise InvalidRound("No new reference anchors after geometric filtering")
        if previous is not None:
            anchors = anchors.fill_missing_frames(previous.inliers(r, c, K, gate))
        if len(anchors.cam) < 50 or len(np.unique(anchors.cam)) < 3:
            raise InvalidRound("Insufficient reference anchors after geometric filtering")
        r, c, X, err, _, rig = bundle(r, c, X, cam, point, xy, K, R, C, .15, .002,
                                      huber, 20, rig=rig, anchors=anchors)
        try:
            X, cam, point, xy = prune(X, cam, point, xy, err < gate)
        except ValueError as exc:
            raise InvalidRound(str(exc)) from exc
        print("Shared correction (deg, m):", np.r_[np.rad2deg(rig.vector()[:3]), rig.offset])
    return (r, c, X, cam, point, xy), rig, anchors, fresh_count


def evaluate(stages, test, hold, cameras, pixels, K, reference_poses, Kf):
    validation = validate(stages, hold, cameras, pixels, K)
    reproj, sampson = {}, {}
    for name, (rot, center) in stages.items():
        err, depth = test.residual(rot, center, K)
        if np.any(depth[:, 2] <= 0) or not np.isfinite(err).all():
            raise InvalidRound("Invalid validation projection")
        reproj[name] = stats(np.linalg.norm(err, axis=1))
        sampson[name] = stats(test.epipolar(rot, center, K, reference_poses, Kf))
        print(f"Held-out reference landmark reprojection {name}: {reproj[name]}")

    def medians(name):
        return np.array([reproj[name]["median"], sampson[name]["median"],
                         validation[name]["pair_median_px"]["median"]])

    errors = medians("final")
    if not np.isfinite(errors).all():
        raise InvalidRound("Non-finite validation errors")
    metrics = dict(held_out_reprojection_px=reproj, held_out_temporal=validation,
                   held_out_cross_sampson_px=sampson)
    return metrics, errors, medians("initial")


def solve(scene, refs, matches, *, warp_rounds=1, rematch=None):
    if warp_rounds < 1 or (warp_rounds > 1 and rematch is None):
        raise ValueError("Expected a positive round count and a rematcher for multiple rounds")
    frames, K = scene.frames, scene.K
    front, side = scene.front, scene.side
    pixels, cameras, edges, cross = matches
    R = side[:, :3, :3]
    C = np.linalg.inv(side)[:, :3, 3]
    U = front[:, :3, :3].transpose(0, 2, 1)
    train, test = split_anchors(associate(refs, cross, R, C, K))
    for index, ref in enumerate(refs):
        if not np.any(train.pid % len(refs) == index) or not np.any(test.pid % len(refs) == index):
            raise InvalidRound(f"{ref.name}: missing training or validation landmarks")
    print(f"Reference anchor observations: {len(train.cam)} train, {len(test.cam)} held out", flush=True)
    ids, point, fit, hold = split_tracks(cameras, edges)
    temporal = epipolar_data(fit[::4], cameras, pixels, K)
    rig = initialize(R, C, U, K, train, temporal)
    r, c = rig.reference(R, C)
    state = (r, c, *triangulate_tracks(r, c, K, cameras, pixels, ids, point))
    stages = {"initial": (R, C), "shared": (r, c)}
    reference_poses = np.concatenate([ref.poses for ref in refs])
    Kf = np.concatenate([ref.K for ref in refs])
    history = []
    best = None
    best_anchors = None
    for number in range(1, warp_rounds + 1):
        print(f"Homography round {number}/{warp_rounds}", flush=True)
        if number > 1:
            r, c = state[:2]
            cross = rematch(number, warp_transforms(r, c))
        entry = dict(round=number, cross_matches=len(cross), accepted=False)
        history.append(entry)
        try:
            if number > 1:
                train = associate(refs, cross, r, c, K, held_out=test)
            candidate, next_rig, anchors, fresh_count = refine_round(
                state, rig, train, K, R, C, previous=best_anchors)
            entry["anchors_by_reference"] = {
                ref.name: int(np.sum(anchors.pid % len(refs) == i)) for i, ref in enumerate(refs)}
            if not all(entry["anchors_by_reference"].values()):
                raise InvalidRound("A requested reference has no surviving training constraints")
            metrics, errors, initial = evaluate(
                {**stages, "final": candidate[:2]}, test, hold, cameras, pixels, K, reference_poses, Kf)
        except InvalidRound as exc:
            if best is None:
                raise
            entry["reason"] = str(exc)
            print(f"Keeping round {best['round']}: {exc}", flush=True)
            break
        counts = np.bincount(anchors.cam, minlength=len(R))
        if number == 1:
            baseline = np.maximum(errors, 1e-12)
        score = float(np.mean(errors / baseline))
        entry.update(training_anchors=len(anchors.cam), reused_anchors=len(anchors.cam) - fresh_count,
                     frames_without_anchors=int((counts == 0).sum()),
                     reprojection_px=float(errors[0]), cross_sampson_px=float(errors[1]),
                     temporal_sampson_px=float(errors[2]), score=score)
        print(f"Round {number}: {len(anchors.cam)} anchors, {entry['frames_without_anchors']} "
              f"frames without anchors, relative error {score:.5f}", flush=True)
        if not np.all(errors < initial):
            entry["reason"] = "Not all three validation medians improved over CAD"
        elif best is not None and score >= best["score"]:
            entry["reason"] = "No reduction in normalized validation error"
        if "reason" in entry:
            if best is None:
                raise RuntimeError(entry["reason"])
            print(f"Keeping round {best['round']}: {entry['reason']}", flush=True)
            break
        entry["accepted"] = True
        best = entry
        state, rig = candidate, next_rig
        best_anchors, best_metrics = anchors, metrics

    r, c, X, cam, point, xy = state
    anchors = best_anchors
    counts = np.bincount(anchors.cam, minlength=len(R))
    observations = np.bincount(cam, minlength=len(R))
    report = dict(camera=scene.camera, cross_matches=best["cross_matches"], temporal_matches=len(edges),
                  requested_warp_rounds=warp_rounds, selected_round=best["round"], rounds=history,
                  training_anchors=len(anchors.cam), training_landmarks=len(np.unique(anchors.pid)),
                  validation_anchors=len(test.cam), validation_landmarks=len(np.unique(test.pid)),
                  **best_metrics,
                  frames_without_anchors=int((counts == 0).sum()),
                  temporal_points=len(X), temporal_observations=len(cam),
                  shared_rotation_correction_deg=np.rad2deg(rig.vector()[:3]).tolist(),
                  shared_center_offset_front_m=rig.offset.tolist(),
                  frames=[{"front": f["front_image_name"], scene.camera: p.name,
                           "anchors": int(n), "temporal_observations": int(o)}
                          for f, p, n, o in zip(frames, scene.paths, counts, observations, strict=True)])
    report[f"{scene.camera}_from_front"] = rig.transform(side[0] @ np.linalg.inv(front[0])).tolist()
    report["references"] = [ref.name for ref in refs]
    report["reference_metrics"] = {}
    for i, ref in enumerate(refs):
        tr = anchors.subset(anchors.pid % len(refs) == i)
        val = test.subset(test.pid % len(refs) == i)
        per_frame = np.bincount(tr.cam, minlength=len(frames))
        for record, count in zip(report["frames"], per_frame, strict=True):
            record[f"{ref.name}_anchors"] = int(count)
        info = dict(landmarks=ref.model.num_points3D(), training_anchors=len(tr.cam),
                    validation_anchors=len(val.cam), frames_with_anchors=int((per_frame > 0).sum()))
        for name, rr, cc in [("initial", R, C), ("final", r, c)]:
            info[name] = dict(reprojection_px=stats(np.linalg.norm(val.residual(rr, cc, K)[0], axis=1)),
                              sampson_px=stats(val.epipolar(rr, cc, K, reference_poses, Kf)))
        report["reference_metrics"][ref.name] = info
        print(f"{ref.name}: {len(tr.cam)} anchors in {info['frames_with_anchors']} frames", flush=True)
        for metric in ("reprojection_px", "sampson_px"):
            before = info["initial"][metric]["median"]
            after = info["final"][metric]["median"]
            if after > before:
                print(f"Warning: {ref.name} held-out {metric} increased from {before:.2f} "
                      f"to {after:.2f} despite overall improvement", flush=True)
    return state, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    add_camera_argument(parser)
    parser.add_argument("--poses", type=Path)
    parser.add_argument("--reference", nargs="+", choices=("front", "left", "right"),
                        help="Default: left right for mid, front for left/right")
    parser.add_argument("--reference-root", type=Path,
                        help="Parent of left/ and right/ exports (default: ROOT/output)")
    parser.add_argument("--output", type=Path, help="Default: ROOT/output/<camera>")
    parser.add_argument("--pairs", type=int, default=4, help="Maximum views per frame for --reference front")
    parser.add_argument("--warp-rounds", type=int, default=2,
                        help="Maximum matching and BA rounds including CAD initialization (default: 2)")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--refresh", action="store_true", help="Regenerate image matches")
    args = parser.parse_args()
    if args.pairs < 1 or args.warp_rounds < 1:
        parser.error("--pairs and --warp-rounds must be positive")
    if args.reference is None:
        args.reference = ["left", "right"] if args.camera == "mid" else ["front"]
    use_front = args.reference == ["front"]
    if not use_front and (args.camera != "mid" or set(args.reference) != {"left", "right"}
                          or len(args.reference) != 2):
        parser.error("Use --reference front or, for mid, --reference left right")
    args.output = args.output or args.root / "output" / args.camera
    poses = pose_path(args.root, args.poses)
    scene = load_camera(args.root, args.camera, poses)
    validate_output(args.root, args.output, poses, scene.paths)
    reference_root = args.reference_root or args.root / "output"
    if use_front:
        model, available = load_front_model(args.root, scene)
        refs = [side_references.front_reference(scene, model)]
    else:
        refs = [side_references.load_reference(scene, name, reference_root / name, args.output)
                for name in ("left", "right")]

    def cache_path(number):
        filename = "matches.npz" if number == 1 else f"matches_round_{number:02d}.npz"
        return args.output / filename

    def match_round(number, warp_poses=None):
        print(f"Matching with homographies for round {number}/{args.warp_rounds}", flush=True)
        options = dict(poses=poses, cache=cache_path(number), refresh=args.refresh,
                       device=args.device, warp_poses=warp_poses)
        if use_front:
            return measurements(scene, model, available, root=args.root, pairs=args.pairs, **options)
        return side_references.measurements(scene, refs, **options)

    first = match_round(1)
    recovery_reason = None
    if use_front and scene.camera == "mid":
        try:
            split_anchors(associate(refs, first[-1], scene.side[:, :3, :3],
                                    np.linalg.inv(scene.side)[:, :3, 3], scene.K))
        except InvalidRound as exc:
            recovery_reason = str(exc)
            print(f"{exc}. Trying bidirectional landmark patch matching.", flush=True)
            extra = supplement(scene, model, available, first[-1], scene.side, cache_path(1), args.refresh)
            first = (*first[:-1], np.vstack((first[-1], extra)))

    def rematch(number, warp_poses):
        cross, = match_round(number, warp_poses)
        if recovery_reason:
            extra = supplement(scene, model, available, cross, warp_poses, cache_path(number), args.refresh)
            cross = np.vstack((cross, extra))
        return cross

    result, report = solve(scene, refs, first, warp_rounds=args.warp_rounds, rematch=rematch)
    print(f"Selected homography round {report['selected_round']}", flush=True)
    report.update(poses_input=str(poses), method="ALIKED + LightGlue")
    if use_front:
        report.update(max_front_views=args.pairs, front_landmarks=model.num_points3D(),
                      missing_front_images=[f["front_image_name"] for f in scene.frames
                                            if not (args.root / "front_images" / f["front_image_name"]).is_file()])
        if recovery_reason:
            report["landmark_recovery_reason"] = recovery_reason
            report["method"] += " + bidirectional multi-scale ZNCC"
    else:
        report["reference_root"] = str(reference_root.resolve())
    report[f"{scene.camera}_frames"] = len(scene.paths)
    report[f"{scene.camera}_undistorted"] = scene.dist is not None
    report[f"{scene.camera}_horizontal_flip"] = scene.mirrored
    export_result(args.output, scene, result)
    (args.output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Frames without direct reference landmarks: {report['frames_without_anchors']}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
