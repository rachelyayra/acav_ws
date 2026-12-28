import numpy as np
# import open3d as o3d
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
import sys
from pathlib import Path
import cv2
import math

def map_match(maps, scene):
    scene_gray = cv2.cvtColor(scene, cv2.COLOR_RGB2GRAY)
    maps_gray = cv2.cvtColor(maps, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create()

    kpscene, desscene = sift.detectAndCompute(scene_gray, None)
    kpmap, desmap = sift.detectAndCompute(maps_gray, None)   # NEW: whole map, once
    scene_h, scene_w, _ = scene.shape

    min_centre = []
    min_match = math.inf
    min_rows = []

    if desscene is None or desmap is None or len(desmap) < 2:
        return min_centre, min_match, min_rows

    # NEW: FLANN is a faster, approximate version of BFMatcher
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    knn = flann.knnMatch(desscene, desmap, k=2)
    good = [m for m, n in knn if m.distance < 0.75 * n.distance]

    if len(good) >= 4:
        src = np.float32([kpscene[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kpmap[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        # NEW: find where the scene sits, ignoring bad matches
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)

        if H is not None:
            centre = np.float32([[[scene_w / 2, scene_h / 2]]])
            x, y = cv2.perspectiveTransform(centre, H)[0][0]

            inliers = [m for m, keep in zip(good, mask.ravel()) if keep]
            min_match = sum(m.distance for m in inliers) / len(inliers)
            min_centre = [int(x), int(y)]
            min_rows = [int(y) // scene_h, int(x) // scene_w]

    return min_centre, min_match, min_rows