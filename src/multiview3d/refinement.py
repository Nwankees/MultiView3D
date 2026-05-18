"""Optimize a two-view reconstruction by minimizing reprojection error.

The first camera is fixed at the world origin. Translation is constrained to
unit length because monocular geometry cannot determine absolute scale.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares


@dataclass
class RefinementResult:
    points: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    initial_rmse: float
    final_rmse: float
    success: bool


def project(points, intrinsics, rotation, translation):
    camera_points = (rotation @ points.T).T + translation
    projected = (intrinsics @ camera_points.T).T
    return projected[:, :2] / projected[:, 2, None]


def refine_two_view(first_pixels, second_pixels, intrinsics, points,
                    rotation, translation, max_nfev=100):
    """Refine two camera views and their shared 3D landmarks.

    This dense least-squares implementation is appropriate for small scenes.
    It does not replace sparse large-scale bundle adjustment.
    """
    first_pixels = np.asarray(first_pixels, dtype=np.float64)
    second_pixels = np.asarray(second_pixels, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    rotation = np.asarray(rotation, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64).reshape(3)

    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 8:
        raise ValueError("At least eight Nx3 points are required.")
    if first_pixels.shape != (len(points), 2) or second_pixels.shape != (len(points), 2):
        raise ValueError("Image observations must match the 3D points.")
    if intrinsics.shape != (3, 3) or rotation.shape != (3, 3):
        raise ValueError("Camera matrices have incorrect dimensions.")
    if not np.isfinite(points).all() or not np.isfinite(translation).all():
        raise ValueError("Initialization contains non-finite values.")

    translation_norm = np.linalg.norm(translation)
    if translation_norm < 1e-9:
        raise ValueError("Initial translation must be nonzero.")

    # Fix a scale gauge: the camera baseline has unit length.
    scaled_points = points / translation_norm
    direction = translation / translation_norm
    rotation_vector, _ = cv2.Rodrigues(rotation)

    initial = np.concatenate([
        rotation_vector.ravel(),
        direction,
        scaled_points.ravel(),
    ])

    def residuals(parameters):
        candidate_rotation, _ = cv2.Rodrigues(parameters[:3])
        candidate_translation = parameters[3:6].copy()
        candidate_translation /= max(np.linalg.norm(candidate_translation), 1e-12)
        candidate_points = parameters[6:].reshape(-1, 3)

        first_projection = project(
            candidate_points, intrinsics, np.eye(3), np.zeros(3)
        )
        second_projection = project(
            candidate_points, intrinsics, candidate_rotation, candidate_translation
        )

        return np.concatenate([
            (first_projection - first_pixels).ravel(),
            (second_projection - second_pixels).ravel(),
        ])

    initial_rmse = float(np.sqrt(np.mean(residuals(initial) ** 2)))
    fit = least_squares(
        residuals,
        initial,
        loss="soft_l1",
        f_scale=2.0,
        max_nfev=max_nfev,
    )

    fitted_rotation, _ = cv2.Rodrigues(fit.x[:3])
    fitted_translation = fit.x[3:6]
    fitted_translation /= np.linalg.norm(fitted_translation)
    fitted_points = fit.x[6:].reshape(-1, 3)

    return RefinementResult(
        points=fitted_points,
        rotation=fitted_rotation,
        translation=fitted_translation,
        initial_rmse=initial_rmse,
        final_rmse=float(np.sqrt(np.mean(residuals(fit.x) ** 2))),
        success=fit.success,
    )
