import numpy as np
from scipy.spatial import cKDTree

# Rotation by +90 deg about z, as a 3x3 matrix. dRz/dtheta = Rz(theta) @ Jz
Jz = np.array([[0.0, -1.0, 0.0],
               [1.0,  0.0, 0.0],
               [0.0,  0.0, 0.0]])

YAW_IDX = (2, 7)                     # entries of the 8-dim state that are angles


def rot3(a):
    """Rotation about z by angle a (3x3)."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0],
                     [s,  c, 0.0],
                     [0.0, 0.0, 1.0]])


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def voxel_downsample(pts, voxel):
    """Keep one point per voxel (pts: (N,3)), preserving scan order."""
    if len(pts) == 0:
        return pts
    cells = np.floor(pts / voxel).astype(np.int64)
    _, first = np.unique(cells, axis=0, return_index=True)
    return pts[np.sort(first)]


def point_to_plane_row(state, clone, p, n, m):
    """
    Single-point reference implementation (used to test the vectorised version).

    state = [x, y, yaw, b_g, b_enc]
    clone = [x_c, y_c, yaw_c]
    p     = 3D point in the current base frame
    n, m  = unit normal (3,) and a point (3,) of the matched plane,
            both in the previous base frame
    Returns residual r and an 8-wide Jacobian row.
    """
    t = np.array([state[0], state[1], 0.0])
    tc = np.array([clone[0], clone[1], 0.0])
    R, Rc = rot3(state[2]), rot3(clone[2])

    w = R @ p + t
    q = Rc.T @ (w - tc)
    r = n @ (q - m)

    a = Rc @ n                                   # = (n^T Rc^T)^T

    H = np.zeros(8)
    H[0:2] = a[0:2]
    H[2] = a @ (Jz @ R @ p)
    H[5:7] = -a[0:2]
    H[7] = -n @ Jz @ q
    return r, H


def fit_planes(prev_scan, tree, q, k, max_dist, plane_ratio):
    """
    Fit a plane to the k nearest neighbours of every query point.

    prev_scan : (M,3) previous scan, in its own base frame
    q         : (N,3) query points, already in the previous base frame
    Returns n (N,3) unit normals, m (N,3) points on the planes, good (N,) mask.
    """
    dist, idx = tree.query(q, k=k)               # (N,k)
    nbrs = prev_scan[idx]                        # (N,k,3)

    m = nbrs.mean(axis=1)                        # centroid = point on the plane
    c = nbrs - m[:, None, :]
    cov = np.einsum('nki,nkj->nij', c, c) / k    # (N,3,3)

    w, v = np.linalg.eigh(cov)                   # eigenvalues ascending
    n = v[:, :, 0]                               # smallest-eigenvalue direction = normal

    good = (
        (dist.max(axis=1) < max_dist)            # neighbours close enough
        & (w[:, 1] > 1e-9)                       # not a degenerate cluster
        & (w[:, 0] < plane_ratio * w[:, 1])      # neighbours actually form a plane
    )
    return n, m, good


class EKF:

    def __init__(self,
                 sigma_point=0.05,      # point-to-plane noise [m]
                 k=8,                   # neighbours per plane fit
                 max_iter=5,            # iterated-EKF iterations
                 eps=1e-4,              # convergence threshold on the step
                 max_nn_dist=0.5,       # max neighbour distance [m]
                 plane_ratio=0.05,      # smallest/middle eigenvalue limit
                 min_points=30,         # skip update if fewer informative residuals survive
                 max_points=300,        # subsample scan to keep S small
                 min_info=0.1,          # a row is informative if |H[:, :3]| > this
                 keyframe_dist=0.0,     # new reference only after moving this far [m]
                 keyframe_yaw=0.0,      # ... or turning this much [rad] (0 = every scan)
                 max_corr_pos=0.5,      # reject an update that moves the position more than this [m]
                 max_corr_yaw=0.2):     # ... or the yaw more than this [rad]

        # State: [px, py, yaw, gyro_bias, velocity_bias,  px_c, py_c, yaw_c]
        #        |------------- filter state ----------|  |---- clone ----|
        # The pose is planar (x, y, yaw), the points and planes are 3D.
        self.n = 5
        self.n_aug = 8

        self.x = np.zeros(self.n_aug)

        # Initial covariance (clone block is filled when the first scan arrives)
        self.P = np.zeros((self.n_aug, self.n_aug))
        self.P[:self.n, :self.n] = np.diag([
            0.1,    # px variance (m^2)
            0.1,    # py variance (m^2)
            0.1,    # yaw variance (rad^2)
            0.01,   # gyro bias variance
            0.1     # velocity bias variance
        ])

        # Continuous bias random-walk noise intensities
        self.Q_bias = np.diag([1e-6, 1e-5])

        # LiDAR tight-coupling parameters
        self.R_meas = sigma_point ** 2
        self.k = k
        self.max_iter = max_iter
        self.eps = eps
        self.max_nn_dist = max_nn_dist
        self.plane_ratio = plane_ratio
        self.min_points = min_points
        self.max_points = max_points
        self.min_info = min_info
        self.keyframe_dist = keyframe_dist
        self.keyframe_yaw = keyframe_yaw
        self.max_corr_pos = max_corr_pos
        self.max_corr_yaw = max_corr_yaw

        # Reference scan (previous scan, in its own base frame)
        self.prev_scan = None
        self.tree = None

        self.K = None
        self.updated = False        # did the last lidar_update correct the state?
        self.n_matches = 0          # informative residuals used in the last update
        self.diag = {}              # per-update diagnostics (see lidar_update)

    # --------------------------------------------------
    # MOTION MODEL
    # --------------------------------------------------

    def f(self, x, u, dt):

        px, py, psi, bg, bv = x
        v_enc, omega = u

        v = v_enc - bv
        omega_corrected = omega - bg

        x_pred = np.array([
            px + v * np.cos(psi) * dt,
            py + v * np.sin(psi) * dt,
            psi + omega_corrected * dt,
            bg,
            bv
        ])

        x_pred[2] = wrap(x_pred[2])

        return x_pred

    # --------------------------------------------------
    # MOTION MODEL JACOBIAN
    # --------------------------------------------------

    def f_jac(self, x, u, dt):

        _, _, psi, _, bv = x
        v_enc, _ = u

        v = v_enc - bv

        A = np.eye(self.n)

        A[0, 2] = -v * np.sin(psi) * dt
        A[0, 4] = -np.cos(psi) * dt

        A[1, 2] = v * np.cos(psi) * dt
        A[1, 4] = -np.sin(psi) * dt

        A[2, 3] = -dt

        return A

    # --------------------------------------------------
    # PREDICTION
    # --------------------------------------------------

    def predict(self, u, dt, Q_u):

        """
        u = [forward_velocity, angular_velocity]

        Q_u = covariance of [forward_velocity, angular_velocity]

        The clone does not move, so its state block is untouched and its
        cross-covariance with the filter state is propagated with A.
        """

        n = self.n

        x_prev = self.x[:n].copy()
        P_prev = self.P[:n, :n].copy()

        A = self.f_jac(x_prev, u, dt)
        x_pred = self.f(x_prev, u, dt)

        # Input-noise Jacobian
        _, _, psi, _, _ = x_prev

        G = np.zeros((n, 2))
        G[0, 0] = np.cos(psi) * dt
        G[1, 0] = np.sin(psi) * dt
        G[2, 1] = dt

        # Bias random-walk noise
        Qd = np.zeros((n, n))
        Qd[3, 3] = self.Q_bias[0, 0] * dt
        Qd[4, 4] = self.Q_bias[1, 1] * dt

        # Input uncertainty
        Qd += G @ Q_u @ G.T

        # Covariance prediction (filter block, then cross-covariance with clone)
        P_pred = A @ P_prev @ A.T + Qd

        self.x[:n] = x_pred
        self.P[:n, :n] = 0.5 * (P_pred + P_pred.T)
        self.P[:n, n:] = A @ self.P[:n, n:]
        self.P[n:, :n] = self.P[:n, n:].T

        return self.x[:n].copy(), self.P[:n, :n].copy()

    # --------------------------------------------------
    # CLONE / REFERENCE
    # --------------------------------------------------

    def _set_reference(self, points):
        """
        Overwrite the clone with the current pose and store the scan as the new
        reference. Overwriting = marginalise the old clone + augment a new one.
        """
        P = self.P
        P[5:8, 0:5] = P[0:3, 0:5]
        P[0:5, 5:8] = P[0:5, 0:3]
        P[5:8, 5:8] = P[0:3, 0:3]
        self.x[5:8] = self.x[0:3]

        self.prev_scan = points.copy()
        self.tree = cKDTree(self.prev_scan)

    # --------------------------------------------------
    # RESIDUALS AND JACOBIAN ROWS (all points at once)
    # --------------------------------------------------

    def _build(self, x_hat, points):

        t = np.array([x_hat[0], x_hat[1], 0.0])
        tc = np.array([x_hat[5], x_hat[6], 0.0])
        R, Rc = rot3(x_hat[2]), rot3(x_hat[7])

        Rp = points @ R.T                    # rows are R p
        w = Rp + t                           # world frame
        q = (w - tc) @ Rc                    # rows are Rc^T (w - tc): previous base frame

        n, m, good = fit_planes(self.prev_scan, self.tree, q,
                                self.k, self.max_nn_dist, self.plane_ratio)

        n, m, q, Rp = n[good], m[good], q[good], Rp[good]

        r = np.sum(n * (q - m), axis=1)      # point-to-plane distance

        a = n @ Rc.T                         # rows are (Rc n)^T, shape (N,3)
        JRp = Rp @ Jz.T                      # rows are Jz R p
        Jq = q @ Jz.T                        # rows are Jz q

        H = np.zeros((len(r), self.n_aug))
        H[:, 0:2] = a[:, 0:2]                # d r / d [x, y]
        H[:, 2] = np.sum(a * JRp, axis=1)    # d r / d yaw
        H[:, 5:7] = -a[:, 0:2]               # d r / d [x_c, y_c]
        H[:, 7] = -np.sum(n * Jq, axis=1)    # d r / d yaw_c
        # bias columns (3, 4) stay zero
        return r, H

    # --------------------------------------------------
    # TIGHTLY COUPLED SCAN-TO-SCAN UPDATE (iterated EKF)
    # --------------------------------------------------

    def lidar_update(self, points):

        """
        points : (N,3) scan in the filter's base frame (LiDAR extrinsics
                 already applied), ideally voxel-downsampled.

        There is no z_k: the point-to-plane residuals of the current scan
        against the previous scan are the measurement. The reference scan and
        the clone slide forward after every successful update.

        Returns the corrected filter state (5,) and covariance (5,5).
        """

        self.updated = False
        self.n_matches = 0
        self.diag = {'reason': 'first scan'}
        n = self.n

        # First scan (or reference too small): nothing to match against
        if self.prev_scan is None or len(self.prev_scan) < self.k:
            self._set_reference(points)
            return self.x[:n].copy(), self.P[:n, :n].copy()

        # Subsample to keep the N x N innovation matrix small
        if len(points) > self.max_points:
            stride = int(np.ceil(len(points) / self.max_points))
            used = points[::stride]
        else:
            used = points

        x_pred = self.x.copy()
        P_pred = self.P.copy()
        x_hat = x_pred.copy()

        K = H = None
        rms_first = None

        for it in range(self.max_iter):

            r, H = self._build(x_hat, used)
            n_plane = len(r)

            # Drop rows that cannot constrain x, y or yaw (e.g. floor points
            # have a vertical normal, so their Jacobian is zero)
            keep = np.linalg.norm(H[:, 0:3], axis=1) > self.min_info
            r, H = r[keep], H[keep]

            if len(r) < self.min_points:
                # Too few informative matches: keep old reference and clone
                self.diag = {
                    'reason': 'too few informative matches',
                    'points': len(used), 'planes': n_plane, 'informative': len(r),
                }
                return self.x[:n].copy(), self.P[:n, :n].copy()

            if rms_first is None:
                rms_first = float(np.sqrt(np.mean(r ** 2)))

            # How far the iterate has moved from the prediction
            d = x_hat - x_pred
            for i in YAW_IDX:
                d[i] = wrap(d[i])

            # Kalman gain from the Jacobian
            S = H @ P_pred @ H.T + self.R_meas * np.eye(len(r))
            PHt = P_pred @ H.T
            K = np.linalg.solve(S, PHt.T).T

            # Innovation is -r (the measured distance is zero)
            x_new = x_pred + K @ (-r + H @ d)
            for i in YAW_IDX:
                x_new[i] = wrap(x_new[i])

            step = x_new - x_hat
            for i in YAW_IDX:
                step[i] = wrap(step[i])

            x_hat = x_new
            self.n_matches = len(r)

            if np.linalg.norm(step) < self.eps:
                break

        # Plausibility gate: scan-to-scan has no absolute heading, so one bad
        # alignment would rotate the whole path for good. Reject big jumps.
        chk_pos = float(np.linalg.norm(x_hat[:2] - x_pred[:2]))
        chk_yaw = float(abs(wrap(x_hat[2] - x_pred[2])))
        if chk_pos > self.max_corr_pos or chk_yaw > self.max_corr_yaw:
            self.diag = {
                'reason': 'rejected: correction too large',
                'points': len(used), 'planes': n_plane, 'informative': len(r),
                'corr_pos': chk_pos, 'corr_yaw': chk_yaw,
            }
            return self.x[:n].copy(), self.P[:n, :n].copy()

        # Joseph-form posterior covariance
        I = np.eye(self.n_aug)
        M = I - K @ H
        P_post = M @ P_pred @ M.T + K @ (self.R_meas * np.eye(len(r))) @ K.T
        P_post = 0.5 * (P_post + P_post.T)

        self.diag = {
            'reason': 'updated',
            'points': len(used), 'planes': n_plane, 'informative': len(r),
            'rms_before': rms_first,                       # residual at the prediction [m]
            'rms_after': float(np.sqrt(np.mean(r ** 2))),  # residual at the last iterate [m]
            'iters': it + 1,
            'corr_pos': float(np.linalg.norm(x_hat[:2] - x_pred[:2])),   # [m]
            'corr_yaw': float(abs(wrap(x_hat[2] - x_pred[2]))),          # [rad]
        }

        self.x = x_hat
        self.P = P_post
        self.K = K
        self.updated = True

        # Keyframe logic: matching against an older reference gives a larger
        # baseline, so the relative motion stands out from the point noise.
        # The clone keeps its cross-covariance, so nothing else is needed.
        moved = float(np.linalg.norm(self.x[0:2] - self.x[5:7]))
        turned = float(abs(wrap(self.x[2] - self.x[7])))
        self.diag['baseline_m'] = moved
        self.diag['baseline_rad'] = turned

        if moved >= self.keyframe_dist or turned >= self.keyframe_yaw:
            # Slide the window: current scan and pose become the next reference
            self._set_reference(points)

        return self.x[:n].copy(), self.P[:n, :n].copy()

    # --------------------------------------------------
    # PREDICTION + UPDATE
    # --------------------------------------------------

    def run(self, u, points, dt, Q_u):

        self.predict(u, dt, Q_u)
        return self.lidar_update(points)