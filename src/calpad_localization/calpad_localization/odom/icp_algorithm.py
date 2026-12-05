import numpy as np
from scipy.spatial import cKDTree


class ICP_Algorithm:

    def __init__(
        self,
        max_iterations=50,
        tolerance=1e-6,
        max_correspondence_distance=0.5,
        error_threshold=1e-3,
        ground_z=-2.0,          # ground height in the lidar frame [m]
        ground_margin=0.3,
        voxel_size = 0.35,
    ):
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.max_correspondence_distance = max_correspondence_distance
        self.error_threshold = error_threshold
        self.ground_z = ground_z
        self.ground_margin = ground_margin
        self.voxel_size = voxel_size

        self.init_R = np.eye(3)
        self.init_t = np.zeros(3)
        self.transform_chain = []

    def remove_ground(self, pts):
        return pts[pts[:, 2] > self.ground_z + self.ground_margin]

    def find_correspondences(self, source, target, tree, R, t, max_distance=1.0):
        source_transformed = (R @ source.T).T + t
        # far points come back as inf, so no separate filtering is needed
        distances, indices = tree.query(
            source_transformed, k=1,
            distance_upper_bound=max_distance, workers=-1)
        valid = np.isfinite(distances)
        return source_transformed[valid], target[indices[valid]]

    def estimate_transformation(self, source_corr, target_corr):
        centroid_src = np.mean(source_corr, axis=0)
        centroid_tgt = np.mean(target_corr, axis=0)

        H = (source_corr - centroid_src).T @ (target_corr - centroid_tgt)
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T

        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

        t = centroid_tgt - R @ centroid_src
        return R, t

    def estimate_transformation_normal(self, source_corr, target_corr):
        centroid_src = np.mean(source_corr, axis=0)
        centroid_tgt = np.mean(target_corr, axis=0)

        H = (source_corr - centroid_src).T @ (target_corr - centroid_tgt)
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T

        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

        t = centroid_tgt - R @ centroid_src
        return R, t

    def compute_error(self, source_corr, target_corr):
        distances = np.linalg.norm(source_corr - target_corr, axis=1)
        rmse = np.sqrt(np.mean(distances ** 2))
        return rmse, distances

    def algo_step(self, points1, points2, tree, R, t):
        source_corr, target_corr = self.find_correspondences(
            points1, points2, tree, R, t,
            max_distance=self.max_correspondence_distance
        )
        n_corr = len(source_corr)
        if n_corr < 3:                       # nothing to fit
            return (np.inf, None), None, None, n_corr

        R_new, t_new = self.estimate_transformation(source_corr, target_corr)
        aligned_source = (R_new @ source_corr.T).T + t_new
        error = self.compute_error(aligned_source, target_corr)
        return error, R_new, t_new, n_corr

    def voxel_downsample(self, pts, voxel):
        keys = np.floor(pts / voxel).astype(np.int64)
        keys -= keys.min(axis=0)                       # make indices non-negative
        dims = keys.max(axis=0) + 1
        flat = keys[:, 0] + dims[0] * (keys[:, 1] + dims[1] * keys[:, 2])  # one int per voxel

        _, inv, counts = np.unique(flat, return_inverse=True, return_counts=True)
        inv = inv.ravel()

        out = np.empty((len(counts), 3))
        for d in range(3):
            out[:, d] = np.bincount(inv, weights=pts[:, d], minlength=len(counts))
        return out / counts[:, None]                   # centroid of each voxel

    def run_p2point(self, prev_scan, curr_scan, init_R=None, init_t=None,
            use_ground_removal=True):
        """Returns (R, t, rmse, inlier_ratio). (R, t) maps prev -> curr."""
        self.init_R = np.eye(3) if init_R is None else init_R.copy()
        self.init_t = np.zeros(3) if init_t is None else init_t.copy()

        src, tgt = prev_scan, curr_scan
        if use_ground_removal:
            src = self.remove_ground(src)
            tgt = self.remove_ground(tgt)

        if self.voxel_size is not None and len(src) > 0 and len(tgt) > 0:
            src = self.voxel_downsample(src, self.voxel_size)
            tgt = self.voxel_downsample(tgt, self.voxel_size)

        if len(src) < 3 or len(tgt) < 3:
            return self.init_R, self.init_t, float('inf'), 0.0

        tree = cKDTree(tgt)                  # built once per scan pair

        prev_error = float('inf')
        rmse = float('inf')
        inlier_ratio = 0.0

        for k in range(self.max_iterations):
            error, R_err, t_err, n_corr = self.algo_step(
                src, tgt, tree, self.init_R, self.init_t)

            if R_err is None:                # failed: keep the current estimate
                rmse = float('inf')
                inlier_ratio = 0.0
                break

            rmse = error[0]
            inlier_ratio = n_corr / len(src)

            self.init_R = R_err @ self.init_R
            self.init_t = R_err @ self.init_t + t_err

            if rmse < self.error_threshold or abs(prev_error - rmse) < self.tolerance:
                break
            prev_error = rmse

        self.transform_chain.append((self.init_R.copy(), self.init_t.copy()))
        return self.init_R, self.init_t, rmse, inlier_ratio


    def run_p2plane(self, prev_scan, curr_scan, init_R=None, init_t=None,
            use_ground_removal=True):
        """Returns (R, t, rmse, inlier_ratio). (R, t) maps prev -> curr."""
        self.init_R = np.eye(3) if init_R is None else init_R.copy()
        self.init_t = np.zeros(3) if init_t is None else init_t.copy()

        src, tgt = prev_scan, curr_scan
        if use_ground_removal:
            src = self.remove_ground(src)
            tgt = self.remove_ground(tgt)

        if self.voxel_size is not None and len(src) > 0 and len(tgt) > 0:
            src = self.voxel_downsample(src, self.voxel_size)
            tgt = self.voxel_downsample(tgt, self.voxel_size)

        if len(src) < 3 or len(tgt) < 3:
            return self.init_R, self.init_t, float('inf'), 0.0

        tree = cKDTree(tgt)                  # built once per scan pair

        prev_error = float('inf')
        rmse = float('inf')
        inlier_ratio = 0.0

        for k in range(self.max_iterations):
            error, R_err, t_err, n_corr = self.algo_step(
                src, tgt, tree, self.init_R, self.init_t)

            if R_err is None:                # failed: keep the current estimate
                rmse = float('inf')
                inlier_ratio = 0.0
                break

            rmse = error[0]
            inlier_ratio = n_corr / len(src)

            self.init_R = R_err @ self.init_R
            self.init_t = R_err @ self.init_t + t_err

            if rmse < self.error_threshold or abs(prev_error - rmse) < self.tolerance:
                break
            prev_error = rmse

        self.transform_chain.append((self.init_R.copy(), self.init_t.copy()))
        return self.init_R, self.init_t, rmse, inlier_ratio



    
    def run(self, prev_scan, curr_scan, init_R=None, init_t=None,
            use_ground_removal=True, icp_type = 'point_to_point'):
        """Returns (R, t, rmse, inlier_ratio). (R, t) maps prev -> curr."""
        if icp_type  == 'point_to_point':
            self.init_R, self.init_t, rmse, inlier_ratio = self.run_p2point(prev_scan, curr_scan, init_R=init_R, init_t=init_t, use_ground_removal=use_ground_removal)
        elif icp_type == 'point_to_plane':
            self.init_R, self.init_t, rmse, inlier_ratio = self.run_p2plane(prev_scan, curr_scan, init_R=init_R, init_t=init_t, use_ground_removal=use_ground_removal)

        return self.init_R, self.init_t, rmse, inlier_ratio