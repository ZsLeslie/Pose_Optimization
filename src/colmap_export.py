"""Export the metric COLMAP model and the optimized poses in the input schema."""
import json
from copy import deepcopy

import cv2 as cv
import numpy as np
import pycolmap

from camera_io import read_image


def camera_pose(rotation, center):
    return pycolmap.Rigid3d(np.column_stack((rotation, -rotation @ center)))


def update_pose(target, pose):
    # PyCOLMAP exposes xyzw. Keep the input's wxyz convention and sign branch.
    q = np.roll(pose.rotation.quat, 1)
    if q @ target["qvec_wxyz"] < 0:
        q = -q
    forward = np.eye(4)
    forward[:3] = pose.matrix()
    inverse = np.eye(4)
    inverse[:3] = pose.inverse().matrix()
    target.update(qvec_wxyz=q.tolist(), tvec=forward[:3, 3].tolist(),
                  camera_center_world=inverse[:3, 3].tolist(),
                  camera_from_world=forward.tolist(), world_from_camera=inverse.tolist())


def write_poses(path, source, frames, images, model, camera="left"):
    """Map time-sorted side camera images back to the original JSON frame order."""
    names = {frame["front_image_name"]: image.stem + ".png"
             for frame, image in zip(frames, images, strict=True)}
    poses = {image.name: image.cam_from_world() for image in model.images.values()}
    if len(names) != len(source["frames"]) or set(names.values()) != set(poses):
        raise ValueError(f"Input frames and optimized {camera} images do not match")

    result = deepcopy(source)
    for frame in result["frames"]:
        pose = poses[names[frame["front_image_name"]]]
        target = frame["poses"][camera]
        update_pose(target, pose)

    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    print(f"Poses: {path.resolve()}")


def build_model(images, K, size, R, C, X, cam, point, xy, *, image_dir=None, dist=None, mirrored=False):
    """Build the fixed geometry for BA. Only disk exports need PNGs and point colors."""
    if len(images) != len(R) or len(images) != len(C):
        raise ValueError("Missing camera poses")
    if np.any(np.bincount(point, minlength=len(X)) < 2):
        raise ValueError("Each landmark must have at least two observations")

    # OpenCV pixel centers start at (0, 0), COLMAP centers start at (0.5, 0.5).
    # Shift the principal point and every measurement by the same amount.
    params = [K[0, 0], K[1, 1], K[0, 2] + .5, K[1, 2] + .5]
    camera = pycolmap.Camera(camera_id=1, model="PINHOLE", width=size[0],
                             height=size[1], params=params)
    model = pycolmap.Reconstruction()
    model.add_camera_with_trivial_rig(camera)
    maps = None
    if image_dir is not None and dist is not None:
        maps = cv.initUndistortRectifyMap(K, dist, None, K, size, cv.CV_32FC1)

    tracks = [[] for _ in X]
    rgb = np.zeros((len(X), 3)) if image_dir is not None else None
    for i, path in enumerate(images):
        ids = np.flatnonzero(cam == i)
        if len(np.unique(point[ids])) != len(ids):
            raise ValueError(f"Duplicate observations in {path.name}")
        if not len(ids):
            # The pose prior still constrains this frame. Never invent landmarks.
            print(f"Warning: {path.name} has no observations; using the shared rig pose prior", flush=True)
        name = path.name
        if image_dir is not None:
            image = read_image(path, size, color=True, mirrored=mirrored)
            if maps is not None:
                image = cv.remap(image, *maps, interpolation=cv.INTER_LINEAR)
            name = path.stem + ".png"
            if not cv.imwrite(str(image_dir / name), image, [cv.IMWRITE_PNG_COMPRESSION, 1]):
                raise IOError(f"Could not write {name}")
            x, y = np.clip(np.rint(xy[ids]).astype(int), 0, np.array(size) - 1).T
            rgb[point[ids]] += image[y, x, ::-1]

        image_id = i + 1
        frame = pycolmap.Image(name=name, image_id=image_id, camera_id=1, keypoints=xy[ids] + .5)
        pose = camera_pose(R[i], C[i])
        model.add_image_with_trivial_frame(frame, pose)
        # Use the actual BA measurements, never synthetic reprojections.
        for local, j in enumerate(point[ids]):
            tracks[j].append(pycolmap.TrackElement(image_id, local))
        if image_dir is not None and (image_id % 25 == 0 or image_id == len(images)):
            print(f"Exported {image_id}/{len(images)} images", flush=True)

    colors = (np.zeros((len(X), 3), dtype=np.uint8) if rgb is None else
              np.rint(rgb / np.bincount(point)[:, None]).astype(np.uint8))
    for xyz, track, color in zip(X, tracks, colors):
        model.add_point3D(xyz, pycolmap.Track(track), color)
    model.update_point_3d_errors()
    if not model.is_valid() or model.compute_num_observations() != len(xy):
        raise ValueError("Invalid COLMAP reconstruction")
    return model


def export(out, images, K, size, dist, mirrored, R, C, X, cam, point, xy):
    image_dir = out / "images"
    model_dir = out / "sparse" / "0"
    image_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(images, K, size, R, C, X, cam, point, xy,
                        image_dir=image_dir, dist=dist, mirrored=mirrored)
    model.write_binary(str(model_dir))
    check = pycolmap.Reconstruction(str(model_dir))
    if (not check.is_valid() or check.num_reg_images() != len(images)
            or check.num_points3D() != len(X) or check.compute_num_observations() != len(xy)):
        raise IOError("COLMAP model failed read-back validation")
    print(check.summary())
    print(f"Model: {model_dir.resolve()}\nImages: {image_dir.resolve()}")
    return check


def export_result(out, data, result):
    """Write poses from the verified COLMAP model for the selected camera."""
    model = export(out, data.paths, data.K, data.size, data.dist, data.mirrored, *result)
    write_poses(out / "poses.json", data.source, data.frames, data.paths, model, data.camera)
