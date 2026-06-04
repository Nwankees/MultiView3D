"""Run calibrated-geometry smoke checks on a real stereo photograph pair.

The skimage motorcycle stereo example is rectified and provides disparity,
but not the original 3x3 camera calibration here. We therefore use an
approximate focal length solely to exercise the reconstruction pipeline.
Do NOT interpret the resulting 3D point cloud as metrically accurate.
"""

import json

import cv2
import numpy as np
from skimage.data import stereo_motorcycle

from src.multiview3d.geometry import match_orb, reconstruct


def main():
    left_rgb, right_rgb, reference_disparity = stereo_motorcycle()
    left_bgr = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2BGR)
    right_bgr = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2BGR)

    first, second = match_orb(left_bgr, right_bgr)
    height, width = left_rgb.shape[:2]

    # Approximate focal length; the source sample does not include calibration.
    intrinsics = np.array([
        [700.0, 0.0, width / 2],
        [0.0, 700.0, height / 2],
        [0.0, 0.0, 1.0],
    ])

    result = reconstruct(first, second, intrinsics)

    if result.inlier_count < 30:
        raise AssertionError("Too few real-image triangulated matches.")
    if not np.isfinite(result.points).all():
        raise AssertionError("Nonfinite point-cloud coordinates.")

    # Rectified stereo offers a disparity-based correspondence sanity check.
    sampled = np.rint(first).astype(int)
    sampled[:, 0] = np.clip(sampled[:, 0], 0, width - 1)
    sampled[:, 1] = np.clip(sampled[:, 1], 0, height - 1)

    reference = reference_disparity[sampled[:, 1], sampled[:, 0]]
    observed = first[:, 0] - second[:, 0]
    valid = np.isfinite(reference) & (reference > 0)

    result_json = {
        "source": "scikit-image stereo_motorcycle real photograph pair",
        "approximate_calibration": True,
        "feature_matches": result.match_count,
        "triangulated_inliers": result.inlier_count,
        "median_reprojection_error_px": round(result.median_reprojection_error, 4),
        "matches_with_valid_reference_disparity": int(valid.sum()),
        "median_match_disparity_error_px": (
            round(float(np.median(np.abs(observed[valid] - reference[valid]))), 4)
            if valid.any() else None
        ),
        "metric_reconstruction_validated": False,
        "status": "passed",
    }

    print("MULTIVIEW_REAL_IMAGE=" + json.dumps(result_json, sort_keys=True))


if __name__ == "__main__":
    main()
