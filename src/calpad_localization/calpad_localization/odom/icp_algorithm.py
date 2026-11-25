import numpy as np
import numpy as np
from scipy.spatial import cKDTree


class ICP_Algorithm:

    def __init__(
        self,
        max_iterations=50,
        tolerance=1e-6,
        max_correspondence_distance=0.5,
        error_threshold=1e-3
    ):
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.max_correspondence_distance = max_correspondence_distance
        self.error_threshold = error_threshold

        self.initial_R = np.eye(3)
        self.initial_t = np.zeros(3)

        self.init_R = np.eye(3)
        self.init_t = np.zeros(3)


        self.transform_chain = []

    def find_correspondences(self, source, target, R, t, max_distance=1.0):

        source_transformed = (R @ source.T).T + t

        tree = cKDTree(target)

        distances, indices = tree.query(source_transformed, k=1)

        valid = distances < max_distance

        source_corr = source_transformed[valid]
        target_corr = target[indices[valid]]

        return source_corr, target_corr

    def estimate_transformation(self, source_corr, target_corr):

        centroid_src = np.mean(source_corr, axis=0)
        centroid_tgt = np.mean(target_corr, axis=0)

        src_centered = source_corr - centroid_src
        tgt_centered = target_corr - centroid_tgt

        H = src_centered.T @ tgt_centered

        U, S, Vt = np.linalg.svd(H)

        R = Vt.T @ U.T

        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

        t = centroid_tgt - R @ centroid_src

        return R, t

    def algo_step(self, points1, points2, R, t):

        

        source_corr, target_corr = self.find_correspondences(
            points1,
            points2,
            R,
            t,
            max_distance=self.max_correspondence_distance
        )

        R_new, t_new = self.estimate_transformation(
            source_corr, target_corr
        )

        aligned_source = (R_new @ source_corr.T).T + t_new

        error = self.compute_error(aligned_source, target_corr)

        return error, R_new, t_new

    def compute_error(self, source_corr, target_corr):

        # Residual vectors
        residuals = source_corr - target_corr

        # Euclidean distances
        distances = np.linalg.norm(residuals, axis=1)

        # RMSE
        rmse = np.sqrt(np.mean(distances**2))

        return rmse, distances


    def run(self, prev_scan, curr_scan):
        self.prev_scan = prev_scan
        self.curr_scan = curr_scan

        self.init_R = self.initial_R.copy()
        self.init_t = self.initial_t.copy()

        prev_error = float('inf')

        for k in range(self.max_iterations):

            error, R_err, t_err = self.algo_step(
                self.prev_scan,
                self.curr_scan,
                self.init_R,
                self.init_t
            )

            # print(f"Error: {error}")

            self.init_R = R_err @ self.init_R
            self.init_t = R_err @ self.init_t + t_err

            if error[0] < self.error_threshold or abs(prev_error - error[0]) < self.tolerance:
                self.transform_chain.append((self.init_R.copy(), self.init_t.copy()))
                return self.init_R, self.init_t

            prev_error = error[0]

        self.transform_chain.append((self.init_R.copy(), self.init_t.copy()))
        return self.init_R, self.init_t