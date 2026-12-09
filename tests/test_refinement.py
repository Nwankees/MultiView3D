"""Synthetic regression tests for camera and landmark refinement."""

import cv2
import numpy as np
import pytest

from src.multiview3d.refinement import refine_two_view


def project(points, intrinsics, rotation, translation):
    camera_points = (rotation @ points.T).T + translation
    homogeneous = (intrinsics @ camera_points.T).T
    return homogeneous[:, :2] / homogeneous[:, 2, None]


def test_refinement_reduces_noisy_reprojection_error():
    random = np.random.default_rng(5)
    intrinsics = np.array([
        [600.0, 0.0, 320.0],
        [0.0, 600.0, 240.0],
        [0.0, 0.0, 1.0],
    ])

    points = np.column_stack([
        random.uniform(-1.0, 1.0, 12),
        random.uniform(-0.8, 0.8, 12),
        random.uniform(3.0, 6.0, 12),
    ])
    rotation, _ = cv2.Rodrigues(np.array([0.02, -0.08, 0.015]))
    translation = np.array([1.0, 0.03, 0.02])

    first_pixels = project(
        points, intrinsics, np.eye(3), np.zeros(3)
    ) + random.normal(0.0, 0.35, (12, 2))

    second_pixels = project(
        points, intrinsics, rotation, translation
    ) + random.normal(0.0, 0.35, (12, 2))

    initial_rotation, _ = cv2.Rodrigues(np.array([0.028, -0.09, 0.02]))
    initial_points = points + random.normal(0.0, 0.08, points.shape)

    result = refine_two_view(
        first_pixels,
        second_pixels,
        intrinsics,
        initial_points,
        initial_rotation,
        translation,
        max_nfev=40,
    )

    assert result.final_rmse < result.initial_rmse
    assert np.isclose(np.linalg.norm(result.translation), 1.0)
    assert np.isfinite(result.points).all()


def test_zero_baseline_is_rejected():
    pixels = np.zeros((8, 2))
    points = np.zeros((8, 3))

    with pytest.raises(ValueError, match="translation"):
        refine_two_view(
            pixels, pixels, np.eye(3), points, np.eye(3), np.zeros(3)
        )
