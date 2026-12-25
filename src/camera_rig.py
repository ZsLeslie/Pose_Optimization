"""Shared front-to-side camera extrinsics and their bundle adjustment prior."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


def rig_poses(frames, camera):
    """Read world-to-camera transforms and verify a rigid initial mount."""
    front, side = [np.array([f["poses"][name]["camera_from_world"] for f in frames])
                   for name in ("front", camera)]
    ext = side @ np.linalg.inv(front)
    if not np.allclose(ext, ext[0], atol=1e-6):
        raise ValueError(f"Expected a shared front-to-{camera} transform")
    centers = np.array([f["poses"][camera]["camera_center_world"] for f in frames])
    if not np.allclose((side[:, :3, :3] @ centers[..., None])[..., 0], -side[:, :3, 3], atol=1e-7):
        raise ValueError("Inconsistent input translations and camera centers")
    return front, side


@dataclass
class Rig:
    # D is a left-multiplied correction in side-camera coordinates.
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
