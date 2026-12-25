"""Metric bundle adjustment with sparse Schur elimination of point increments."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation


def mv(M, x):
    return (M @ x[..., None])[..., 0]


def skew(x):
    return np.cross(np.eye(3)[None], x[:, None])


def project(R, C, X, cam, point, K):
    Y = mv(R[cam], X[point] - C[cam])
    uv = (Y[:, :2] / Y[:, 2:]) * K.diagonal()[:2] + K[:2, 2]
    return uv, Y


def triangulate(R, C, K, cam, point, xy):
    # Intersect rays by minimizing the squared distances to the viewing lines.
    rays = mv(R[cam].transpose(0, 2, 1), np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(K).T)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    Q = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    n = point.max() + 1
    A = np.zeros((n, 3, 3))
    b = np.zeros((n, 3))
    np.add.at(A, point, Q)
    np.add.at(b, point, mv(Q, C[cam]))
    X = mv(np.linalg.inv(A + 1e-10 * np.eye(3)), b)
    # For two rays this eigenvalue ratio is sin^2(half the parallax angle).
    spread = np.linalg.eigvalsh(A)[:, 0] / np.bincount(point)
    uv, Y = project(R, C, X, cam, point, K)
    good = (Y[:, 2] > 0.05) & (np.linalg.norm(uv - xy, axis=1) < 40)
    valid = spread > np.sin(np.deg2rad(0.5)) ** 2
    np.logical_and.at(valid, point, good)
    return X, valid


def prune(X, cam, point, xy, good):
    # Only keep points with two or more independent camera observations.
    good = good & (np.bincount(point[good], minlength=len(X))[point] >= 2)
    kept, new = np.unique(point[good], return_inverse=True)
    if not len(kept):
        raise ValueError("No tracks survived geometric checks")
    return X[kept], cam[good], new.ravel(), xy[good]


def triangulate_tracks(R, C, K, cameras, pixels, ids, point):
    """Triangulate training tracks and compact their valid observations."""
    cam, xy = cameras[ids], pixels[ids]
    X, valid = triangulate(R, C, K, cam, point, xy)
    return prune(X, cam, point, xy, valid[point])


def projection_jacobians(y, rotations, K, weights):
    """Weighted camera and world-point Jacobians for 2D reprojection."""
    P = np.broadcast_to(np.eye(2, 3), (len(y), 2, 3)).copy()
    P[:, :, 2] = -y[:, :2] / y[:, 2:]
    P *= (weights * K.diagonal()[:2] / y[:, 2:])[:, :, None]
    Jp = P @ rotations
    return np.concatenate([-P @ skew(y), -Jp], axis=2), Jp


def normal_blocks(J, residual, index, count):
    H = np.zeros((count, J.shape[2], J.shape[2]))
    g = np.zeros(H.shape[:2])
    Jt = J.transpose(0, 2, 1)
    np.add.at(H, index, Jt @ J)
    np.add.at(g, index, mv(Jt, residual))
    return H, g


def block_diagonal(blocks):
    n, d, _ = blocks.shape
    return sparse.bsr_matrix((blocks, np.arange(n), np.arange(n + 1)), shape=(n*d, n*d))


def schur_step(Hc, gc, Hp, gp, B, damping, rig_blocks=None):
    # Camera increments are [left rotation vector, world-space center change].
    def damp(H):
        return H + damping * np.eye(H.shape[1]) * np.maximum(H, 1e-6)

    V = np.linalg.inv(damp(Hp))
    BV = B @ block_diagonal(V)
    S = block_diagonal(damp(Hc)) - BV @ B.T
    rhs = BV @ gp.ravel() - gc.ravel()
    # Keep the single shared rig block when eliminating the landmark blocks.
    if rig_blocks is not None:
        cross, H, g = rig_blocks
        S = sparse.bmat([[S, sparse.csr_matrix(cross)],
                         [sparse.csr_matrix(cross.T), sparse.csr_matrix(damp(H))]], format="csc")
        rhs = np.r_[rhs, -g]
    step = spsolve(S.tocsc(), rhs)
    dc = step[:gc.size]
    dp = -mv(V, gp + (B.T @ dc).reshape(-1, 3))
    return dc.reshape(-1, 6), dp, step[gc.size:]


def bundle(R, C, X, cam, point, xy, K, R0, C0, rot_sigma, pos_sigma,
           huber, max_iter, planes=None, rig=None, anchors=None):
    """Huber image cost in pixels, Gaussian priors on every metric camera pose."""
    n, m = len(R), len(X)
    sigma = np.repeat([np.deg2rad(rot_sigma), pos_sigma], 3)
    order = np.argsort(cam)
    ptr = np.r_[0, np.cumsum(np.bincount(cam, minlength=n))]
    if not m or not np.all(np.isfinite(X)):
        raise ValueError("No valid points for BA")

    def evaluate(r, c, x, rig_state):
        pred, y = project(r, c, x, cam, point, K)
        error = pred - xy
        norm = np.linalg.norm(error, axis=1)
        rp, cp = rig_state.reference(R0, C0) if rig_state is not None else (R0, C0)
        delta = Rotation.from_matrix(r @ rp.transpose(0, 2, 1)).as_rotvec()
        prior = np.c_[delta, c - cp]
        cost = np.sum(norm**2 - np.maximum(norm - huber, 0)**2) + np.sum((prior / sigma)**2)
        if rig_state is not None:
            cost += rig_state.cost()
        if planes is not None:
            cost += planes.cost(x)
        if anchors is not None:
            cost += anchors.cost(r, c, K)
        if np.any(y[:, 2] < 0.01) or not np.isfinite(cost):
            cost = np.inf
        return cost, error, y, norm, prior

    state = evaluate(R, C, X, rig)
    damping = 1e-3
    history = [float(state[0])]
    for _ in range(max_iter):
        cost, error, y, norm, prior = state
        w = np.sqrt(np.minimum(1., huber / np.maximum(norm, 1e-12)))
        Jc, Jp = projection_jacobians(y, R[cam], K, w[:, None])
        Hc, gc = normal_blocks(Jc, error * w[:, None], cam, n)
        if anchors is not None:
            anchors.accumulate(R, C, K, Hc, gc)
        Hp, gp = normal_blocks(Jp, error * w[:, None], point, m)
        if planes is not None:
            planes.accumulate(X, Hp, gp)
        # Isotropic SO(3) log prior has exact gradient delta/sigma^2.
        Hc += np.diag(1 / sigma**2)
        gc += prior / sigma**2
        rig_blocks = rig.blocks(prior, sigma) if rig is not None else None
        cross = Jc.transpose(0, 2, 1) @ Jp
        B = sparse.bsr_matrix((cross[order], point[order], ptr), shape=(6*n, 3*m))
        for _trial in range(10):
            dc, dp, ds = schur_step(Hc, gc, Hp, gp, B, damping, rig_blocks)
            new_R = Rotation.from_rotvec(dc[:, :3]).as_matrix() @ R
            new_C, new_X = C + dc[:, 3:], X + dp
            candidate = rig.updated(ds) if rig is not None else None
            trial = evaluate(new_R, new_C, new_X, candidate)
            if trial[0] < cost:
                R, C, X, state = new_R, new_C, new_X, trial
                rig = candidate
                damping = max(1e-10, damping * 0.3)
                history.append(float(state[0]))
                break
            damping *= 10
        else:
            break
        if cost - state[0] < 1e-6 * cost:
            break
    print(f"BA: {m} points, {len(xy)} observations, {len(history)-1} steps, "
          f"cost {history[0]:.2f} -> {history[-1]:.2f}", flush=True)
    return R, C, X, state[3], history, rig
