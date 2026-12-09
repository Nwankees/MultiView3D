"""Check two-view reconstruction against a known synthetic camera motion."""

import cv2
import numpy as np

from src.multiview3d.geometry import reconstruct


def project(points, intrinsics):
    projected = (intrinsics @ points.T).T
    return projected[:, :2] / projected[:, 2, None]


def test_synthetic_scene():
    rng = np.random.default_rng(7)

    points = np.column_stack(
        [
            rng.uniform(-1, 1, 160),
            rng.uniform(-0.7, 0.7, 160),
            rng.uniform(3, 7, 160),
        ]
    )

    intrinsics = np.array(
        [
            [680.0, 0.0, 320.0],
            [0.0, 680.0, 240.0],
            [0.0, 0.0, 1.0],
        ]
    )

    rotation, _ = cv2.Rodrigues(np.array([0.015, -0.07, 0.01]))
    translation = np.array([0.55, 0.02, 0.03])

    first_pixels = project(points, intrinsics)
    moved_points = (rotation @ points.T).T + translation
    second_pixels = project(moved_points, intrinsics)

    reconstruction = reconstruct(
        first_pixels,
        second_pixels,
        intrinsics,
        threshold_px=0.5,
    )

    direction_similarity = (
        reconstruction.translation.ravel() @ translation
        / np.linalg.norm(translation)
    )

    assert reconstruction.inlier_count >= 130
    assert reconstruction.first_observations.shape == (reconstruction.inlier_count, 2)
    assert reconstruction.second_observations.shape == (reconstruction.inlier_count, 2)
    assert reconstruction.median_reprojection_error < 0.05
    assert direction_similarity > 0.9
