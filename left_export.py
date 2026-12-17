"""Export one metric COLMAP sparse reconstruction with calibrated left images."""
import cv2 as cv
import numpy as np
import pycolmap


def export(out, images, K, size, dist, mirrored, R, C, X, cam, point, xy):
    image_dir = out / "images"
    model_dir = out / "sparse" / "0"
    image_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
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
    if dist is not None:
        maps = cv.initUndistortRectifyMap(K, dist, None, K, size, cv.CV_32FC1)

    tracks = [[] for _ in X]
    rgb = np.zeros((len(X), 3), dtype=np.float64)
    for i, path in enumerate(images):
        ids = np.flatnonzero(cam == i)
        if not len(ids) or len(np.unique(point[ids])) != len(ids):
            raise ValueError(f"Missing or duplicate observations in {path.name}")
        image = cv.imread(str(path), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
        if image is None or image.shape[:2][::-1] != size:
            raise ValueError(f"Invalid input image: {path}")
        if mirrored:
            image = cv.flip(image, 1)
        if maps is not None:
            image = cv.remap(image, *maps, interpolation=cv.INTER_LINEAR)
        name = path.stem + ".png"
        if not cv.imwrite(str(image_dir / name), image, [cv.IMWRITE_PNG_COMPRESSION, 1]):
            raise IOError(f"Could not write {name}")

        image_id = i + 1
        frame = pycolmap.Image(name=name, image_id=image_id, camera_id=1, keypoints=xy[ids] + .5)
        pose = pycolmap.Rigid3d(np.column_stack((R[i], -R[i] @ C[i])))
        model.add_image_with_trivial_frame(frame, pose)
        # Use the actual BA measurements, never synthetic reprojections.
        for local, j in enumerate(point[ids]):
            tracks[j].append(pycolmap.TrackElement(image_id, local))
        x, y = np.clip(np.rint(xy[ids]).astype(int), 0, np.array(size) - 1).T
        rgb[point[ids]] += image[y, x, ::-1]
        if image_id % 25 == 0 or image_id == len(images):
            print(f"Exported {image_id}/{len(images)} left images", flush=True)

    colors = np.rint(rgb / np.bincount(point)[:, None]).astype(np.uint8)
    for xyz, track, color in zip(X, tracks, colors):
        model.add_point3D(xyz, pycolmap.Track(track), color)
    model.update_point_3d_errors()
    if not model.is_valid() or model.compute_num_observations() != len(xy):
        raise ValueError("Invalid COLMAP reconstruction")
    model.write_binary(str(model_dir))
    check = pycolmap.Reconstruction(str(model_dir))
    if (not check.is_valid() or check.num_reg_images() != len(images)
            or check.num_points3D() != len(X) or check.compute_num_observations() != len(xy)):
        raise IOError("COLMAP model failed read-back validation")
    print(check.summary())
    print(f"Model: {model_dir.resolve()}\nImages: {image_dir.resolve()}")
