import numpy as np
from sklearn.cluster import DBSCAN
from scipy.spatial import cKDTree


class LOAMTransformEstimate():
    def __init__(self, max_iteration=10, use_ground=True):
        self.max_iteration = max_iteration
        self.use_ground = use_ground

    def run(self, src, tgt, R, t):

        if self.use_ground:
            src = remove_ground(src)
            tgt = remove_ground(tgt)

        # Extract features and retain DBSCAN labels
        walls_src, poles_src, labels_src = self.extract_features(src)
        walls_tgt, poles_tgt, labels_tgt = self.extract_features(tgt)


        for iteration in range(self.max_iteration):

            R_new, t_new = self.run_step(
                src, tgt,
                labels_src, labels_tgt,
                walls_src, poles_src,
                walls_tgt, poles_tgt,
                R, t
            )

            delta = np.linalg.norm(t_new - t) + np.linalg.norm(R_new - R)

            R, t = R_new, t_new

            if delta < 1e-5:
                break

        return R, t

    def run_step(self, src, tgt, labels_src, labels_tgt,
                 walls_src, poles_src, walls_tgt, poles_tgt,
                 R, t):

        # Transform source features into target frame
        walls_proj, poles_proj = transform_features(
            walls_src, poles_src, R, t
        )

        # Find feature correspondences
        walls_matches, poles_matches = self.find_correspondences(
            walls_proj, poles_proj,
            walls_tgt, poles_tgt
        )

        # Retrieve original points belonging to matched features
        feature_pairs = get_feature_points(
            src, labels_src,
            tgt, labels_tgt,
            walls_matches,
            poles_matches
        )

        # Estimate transformation
        R, t = feature_icp(
            feature_pairs,
            R_init=R,
            t_init=t,
            max_corr_dist=0.5,
            max_iterations=30
        )

        return R, t

    def extract_features(self, points):

        db = DBSCAN(eps=3, min_samples=5).fit(points)

        labels = db.labels_

        walls, poles = fit_clusters(points, labels)

        return walls, poles, labels

    def find_correspondences(self, walls_src, poles_src,
                             walls_tgt, poles_tgt):

        poles_corr = match_poles(poles_src, poles_tgt)
        walls_corr = match_walls(walls_src, walls_tgt)

        return walls_corr, poles_corr




def fit_clusters(P, labels, min_pts=15):
    walls, poles = [], []
    for k in range(labels.max() + 1):
        C = P[labels == k]
        if len(C) < min_pts:
            continue

        height = np.ptp(C[:, 2])
        c = C.mean(0)
        w, v = np.linalg.eigh(np.cov((C - c).T))      # ascending
        extent_xy = np.ptp(C[:, :2], axis=0).max()

        # --- pole: tall, thin ---
        if extent_xy < 0.8 and height > 1.5:
            poles.append(dict(id=k, xy=C[:, :2].mean(0),
                              zmin=C[:, 2].min(), zmax=C[:, 2].max(),
                              n=len(C)))
            continue

        # --- wall: fit a 2D line in xy, extend it vertically ---
        if extent_xy > 3 and height > 2:
            xy = C[:, :2]
            m = xy.mean(0)
            _, s, vt = np.linalg.svd(xy - m, full_matrices=False)
            u = vt[0]                                  # direction along the wall
            n2 = vt[1]                                 # in-plane normal (horizontal)
            rms = s[1] / np.sqrt(len(C))               # distance of points to the wall
            if rms > 0.3:                              # not planar: likely 2 walls or clutter
                print(f"cluster {k}: rms={rms:.2f}, needs splitting")
                continue
            n = np.array([n2[0], n2[1], 0.0])
            d = n[:2] @ m                              # plane: n . x = d
            along = (xy - m) @ u
            walls.append(dict(id=k, n=n, d=d, center=c,
                              width=np.ptp(along), height=height,
                              rms=rms, n_pts=len(C)))
    return walls, poles

def remove_ground(pts, ground_z = 2.0, margin=0.3):
    return pts[pts[:, 2] > ground_z + margin]

def transform_features(walls, poles, R, t):
    transformed_walls = []
    transformed_poles = []

    # -------------------------
    # Transform walls
    # -------------------------
    for wall in walls:

        w = wall.copy()

        # Transform centroid
        w["center"] = R @ wall["center"] + t

        # Transform normal
        w["n"] = R @ wall["n"]

        # Transform plane offset
        w["d"] = w["n"] @ w["center"]

        transformed_walls.append(w)

    # -------------------------
    # Transform poles
    # -------------------------
    for pole in poles:

        p = pole.copy()

        # Transform pole position (assuming ground-level XY)
        xyz = np.array([
            pole["xy"][0],
            pole["xy"][1],
            0.0
        ])

        xyz_transformed = R @ xyz + t

        p["xy"] = xyz_transformed[:2]

        # Transform vertical endpoints
        bottom = R @ np.array([*pole["xy"], pole["zmin"]]) + t
        top = R @ np.array([*pole["xy"], pole["zmax"]]) + t

        p["zmin"] = min(bottom[2], top[2])
        p["zmax"] = max(bottom[2], top[2])

        transformed_poles.append(p)

    return transformed_walls, transformed_poles

def match_poles(poles_A, poles_B, max_dist=0.5):

    if not poles_A or not poles_B:
        return []

    A = np.array([p["xy"] for p in poles_A])
    B = np.array([p["xy"] for p in poles_B])

    tree = cKDTree(A)

    distances, indices = tree.query(B, k=1)

    correspondences = []

    for j, (dist, i) in enumerate(zip(distances, indices)):

        if dist < max_dist:
            correspondences.append({
                "pole_A": poles_A[i]["id"],
                "pole_B": poles_B[j]["id"],
                "distance": dist
            })

    return correspondences

def match_walls(walls_A, walls_B,
                max_dist=1.0,
                max_angle=np.deg2rad(15),
                max_plane_dist=0.3):

    if not walls_A or not walls_B:
        return []

    A = np.array([w["center"] for w in walls_A])
    B = np.array([w["center"] for w in walls_B])

    tree = cKDTree(A)

    correspondences = []

    for j, wall_B in enumerate(walls_B):

        candidates = tree.query_ball_point(
            B[j], r=max_dist
        )

        for i in candidates:

            wall_A = walls_A[i]

            # Orientation similarity
            dot = abs(np.dot(wall_A["n"], wall_B["n"]))
            angle = np.arccos(np.clip(dot, -1.0, 1.0))

            if angle > max_angle:
                continue

            # Plane distance
            plane_dist = abs(
                np.dot(wall_A["n"], wall_B["center"]) - wall_A["d"]
            )

            if plane_dist > max_plane_dist:
                continue

            correspondences.append({
                "wall_A": wall_A["id"],
                "wall_B": wall_B["id"],
                "angle": angle,
                "plane_dist": plane_dist,
                "center_dist": np.linalg.norm(
                    wall_A["center"] - wall_B["center"]
                )
            })

    return correspondences

def get_feature_points(P_A, labels_A, P_B, labels_B,
                       wall_matches, pole_matches):
    feature_pairs = []

    for match in wall_matches:
        points_src = P_A[labels_A == match["wall_A"]]
        points_tgt = P_B[labels_B == match["wall_B"]]
        feature_pairs.append((points_tgt, points_src))   # (tree side, moving side)

    for match in pole_matches:
        points_src = P_A[labels_A == match["pole_A"]]
        points_tgt = P_B[labels_B == match["pole_B"]]
        feature_pairs.append((points_tgt, points_src))

    return feature_pairs

def feature_icp(feature_pairs, R_init=None, t_init=None,
                max_corr_dist=0.5, max_iterations=30,
                tolerance=1e-5, max_points_per_feature=300):

    R = np.eye(3) if R_init is None else R_init.copy()
    t = np.zeros(3) if t_init is None else t_init.copy()

    for iteration in range(max_iterations):

        all_A = []
        all_B = []

        # Find correspondences within each matched feature pair
        for A, B in feature_pairs:

            if len(A) < 3 or len(B) < 3:
                continue

            # Limit the number of source points per feature
            if len(B) > max_points_per_feature:
                idx = np.linspace(
                    0, len(B) - 1,
                    max_points_per_feature,
                    dtype=int
                )
                B = B[idx]

            tree = cKDTree(A)

            # Transform current points into previous frame
            B_transformed = (R @ B.T).T + t

            # Nearest neighbours
            distances, indices = tree.query(
                B_transformed, k=1
            )

            valid = distances < max_corr_dist

            if np.count_nonzero(valid) < 3:
                continue

            matched_A = A[indices[valid]]
            matched_B = B_transformed[valid]

            all_A.append(matched_A)
            all_B.append(matched_B)

        if not all_A:
            print("No valid correspondences.")
            break

        A_corr = np.vstack(all_A)
        B_corr = np.vstack(all_B)

        # Estimate incremental transformation
        dR, dt = estimate_rigid_transform(
            B_corr, A_corr
        )

        # Compose transformations
        R = dR @ R
        t = dR @ t + dt

        # Check convergence
        delta = np.linalg.norm(dt) + np.linalg.norm(dR - np.eye(3))

        print(
            f"Iteration {iteration}: "
            f"correspondences={len(A_corr)}, "
            f"delta={delta:.8f}"
        )

        if delta < tolerance:
            break

    return R, t

def estimate_rigid_transform(B, A):
    """
    Estimate R, t such that:

        A = R @ B + t

    B: source points (N,3)
    A: target points (N,3)
    """

    centroid_B = B.mean(axis=0)
    centroid_A = A.mean(axis=0)

    B_centered = B - centroid_B
    A_centered = A - centroid_A

    H = B_centered.T @ A_centered

    U, S, Vt = np.linalg.svd(H)

    R = Vt.T @ U.T

    # Ensure a proper rotation
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    t = centroid_A - R @ centroid_B

    return R, t

