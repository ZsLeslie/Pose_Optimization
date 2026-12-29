"""Export optimized world-to-camera poses in the project's camera.json schema."""
import json

import numpy as np

from camera_io import read_calibration, timestamp


CAMERAS = ("front", "left", "mid", "right")


def load_template(path, count):
    template = json.loads(path.read_text(encoding="utf-8-sig"))
    if template["num_frames"] != count or len(template["frames"]) != count:
        raise ValueError(f"{path}: expected {count} distance records, one per front frame")
    distances = np.array([f["distance"] for f in template["frames"]], dtype=float)
    if not np.isfinite(distances).all() or np.any(np.diff(distances) < 0):
        raise ValueError(f"{path}: expected finite distances in acquisition order")
    return template


def intrinsics(K, size, dist=None):
    return dict(width=size[0], height=size[1], fx=float(K[0, 0]), fy=float(K[1, 1]),
                cx=float(K[0, 2]), cy=float(K[1, 2]),
                distortion=[0.] * 5 if dist is None else dist.ravel().tolist())


def camera_parameters(root, *, model=None, scenes=None, right_distortion=False):
    """Reuse the solver's calibrations, or read them for an offline conversion."""
    from cross_matching import front_intrinsics

    if model is None:
        import pycolmap
        model = pycolmap.Reconstruction(str(root / "sparse_metric"))
    if len(model.cameras) != 1:
        raise ValueError("camera.json requires a single front calibration")
    front = next(iter(model.cameras.values()))
    params = {"front": intrinsics(front_intrinsics(front), (front.width, front.height))}
    for name in CAMERAS[1:]:
        if scenes is None:
            K, size, dist = read_calibration(root, name, use_distortion=right_distortion)
        else:
            scene = scenes[name]
            K, size, dist = scene.K, scene.size, scene.dist
        params[name] = intrinsics(K, size, dist)
    return params


def camera_document(template, result, params):
    # The template specifies the laser origin and axes in the front camera frame.
    rotation = np.asarray(template["laser_rotation"], dtype=float)
    offset = np.asarray(template["laser_offset_mm"], dtype=float) / 1000.
    if (rotation.shape != (3, 3) or offset.shape != (3,) or not np.isfinite(offset).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-6, rtol=0)):
        raise ValueError("Invalid laser extrinsics in camera template")
    laser_from_front = np.column_stack((rotation.T, -rotation.T @ offset))

    # The sample has no filenames. Its distance records follow acquisition order.
    ordered = sorted(result["frames"], key=lambda f: timestamp(f["front_image_name"]))
    frames = []
    for frame, record in zip(ordered, template["frames"], strict=True):
        cameras = {}
        for name in CAMERAS:
            pose = frame["poses"][name]
            H = np.asarray(pose["camera_from_world"], dtype=float)
            cameras[name] = dict(R=H[:3, :3].tolist(), t=H[:3, 3].tolist(),
                                 cam_pos=pose["camera_center_world"])
        H = laser_from_front @ np.asarray(frame["poses"]["front"]["camera_from_world"])
        R, t = H[:, :3], H[:, 3]
        cameras["laser"] = dict(R=R.tolist(), t=t.tolist(), cam_pos=(-R.T @ t).tolist())
        frames.append(dict(distance=record["distance"], cameras=cameras))
    return dict(coordinate_system=template["coordinate_system"], note=template["note"],
                laser_offset_mm=template["laser_offset_mm"], laser_rotation=template["laser_rotation"],
                num_frames=len(frames), cameras=params, frames=frames)
