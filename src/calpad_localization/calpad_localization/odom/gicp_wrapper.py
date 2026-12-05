import numpy as np
import small_gicp

class GICP_Registration:

    def __init__(self, registration_type='GICP', downsampling=0.25,
                 max_corr_dist=1.0, max_iterations=30, num_threads=4,
                 ground_z=-2.0, ground_margin=0.3):
        self.registration_type = registration_type   # 'ICP', 'PLANE_ICP', 'GICP'
        self.downsampling = downsampling
        self.max_corr_dist = max_corr_dist
        self.max_iterations = max_iterations
        self.num_threads = num_threads
        self.ground_z = ground_z
        self.ground_margin = ground_margin

    def run(self, prev_scan, curr_scan, init_R=None, init_t=None,
            use_ground_removal=False):
        """Returns (R, t, rmse, inlier_ratio). (R, t) maps prev -> curr."""
        src = np.ascontiguousarray(prev_scan, dtype=np.float64)
        tgt = np.ascontiguousarray(curr_scan, dtype=np.float64)
        if use_ground_removal:
            src = src[src[:, 2] > self.ground_z + self.ground_margin]
            tgt = tgt[tgt[:, 2] > self.ground_z + self.ground_margin]

        T0 = np.eye(4)
        if init_R is not None:
            T0[:3, :3] = init_R
            T0[:3, 3] = init_t

        res = small_gicp.align(
            tgt, src,
            init_T_target_source=T0,
            registration_type=self.registration_type,
            downsampling_resolution=self.downsampling,
            max_correspondence_distance=self.max_corr_dist,
            max_iterations=self.max_iterations,
            num_threads=self.num_threads)

        T = res.T_target_source
        n_in = max(res.num_inliers, 1)
        rmse = float(np.sqrt(res.error / n_in))               # approximate
        ratio = res.num_inliers / max(len(src) / 4.0, 1.0)    # rough
        return T[:3, :3], T[:3, 3], rmse, ratio