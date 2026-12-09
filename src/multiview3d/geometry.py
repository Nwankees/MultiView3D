"""Feature matching and calibrated two-view reconstruction.

The translation returned by two-view geometry has an unknown scale.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Reconstruction:
    points: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    match_count: int
    inlier_count: int
    median_reprojection_error: float
    first_observations: np.ndarray
    second_observations: np.ndarray


def match_orb(first_image, second_image):
    """Return pixel correspondences that pass an ORB ratio test."""
    if first_image is None or second_image is None:
        raise ValueError("Could not read one or both input images.")

    def grayscale(image):
        if image.ndim == 2:
            return image
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=3500)

    first_keypoints, first_descriptors = orb.detectAndCompute(
        grayscale(first_image), None
    )
    second_keypoints, second_descriptors = orb.detectAndCompute(
        grayscale(second_image), None
    )

    if first_descriptors is None or second_descriptors is None:
        raise ValueError("Not enough image texture to find ORB features.")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    candidate_pairs = matcher.knnMatch(
        first_descriptors, second_descriptors, k=2
    )

    good_matches = []
    for pair in candidate_pairs:
        if len(pair) != 2:
            continue

        best, second_best = pair
        if best.distance < 0.75 * second_best.distance:
            good_matches.append(best)

    if len(good_matches) < 8:
        raise ValueError("At least eight feature matches are required.")

    first_points = np.array(
        [first_keypoints[match.queryIdx].pt for match in good_matches],
        dtype=np.float64,
    )
    second_points = np.array(
        [second_keypoints[match.trainIdx].pt for match in good_matches],
        dtype=np.float64,
    )

    return first_points, second_points


def project_points(points, projection_matrix):
    """Project Nx3 Cartesian points into image pixel coordinates."""
    homogeneous = np.column_stack([points, np.ones(len(points))])
    projected = (projection_matrix @ homogeneous.T).T
    return projected[:, :2] / projected[:, 2, None]


def reconstruct(first_pixels, second_pixels, intrinsics, threshold_px=1.5):
    """Estimate relative pose and triangulate two calibrated views."""
    first_pixels = np.asarray(first_pixels, dtype=np.float64)
    second_pixels = np.asarray(second_pixels, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)

    if (
        first_pixels.shape != second_pixels.shape
        or first_pixels.ndim != 2
        or first_pixels.shape[1] != 2
        or len(first_pixels) < 8
    ):
        raise ValueError("Expected at least eight paired 2D points.")

    if intrinsics.shape != (3, 3):
        raise ValueError("Camera intrinsics must be a 3x3 matrix.")

    match_count = len(first_pixels)

    essential_matrix, inlier_mask = cv2.findEssentialMat(
        first_pixels,
        second_pixels,
        intrinsics,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=threshold_px,
    )

    if essential_matrix is None:
        raise ValueError("Essential matrix estimation failed.")

    _, rotation, translation, pose_mask = cv2.recoverPose(
        essential_matrix,
        first_pixels,
        second_pixels,
        intrinsics,
        mask=inlier_mask,
    )

    pose_inliers = pose_mask.ravel() != 0
    first_inliers = first_pixels[pose_inliers]
    second_inliers = second_pixels[pose_inliers]

    if len(first_inliers) < 8:
        raise ValueError("Too few inliers after pose recovery.")

    first_camera = np.column_stack([np.eye(3), np.zeros(3)])
    second_camera = np.column_stack([rotation, translation])
    first_projection = intrinsics @ first_camera
    second_projection = intrinsics @ second_camera

    homogeneous_points = cv2.triangulatePoints(
        first_projection,
        second_projection,
        first_inliers.T,
        second_inliers.T,
    )

    # Skip points too close to the homogeneous plane at infinity.
    finite = np.abs(homogeneous_points[3]) > 1e-10
    points = np.full((homogeneous_points.shape[1], 3), np.nan)
    points[finite] = (
        homogeneous_points[:3, finite] / homogeneous_points[3, finite]
    ).T

    second_view_points = (rotation @ points.T + translation).T
    valid = (
        finite
        & np.isfinite(points).all(axis=1)
        & (points[:, 2] > 0)
        & (second_view_points[:, 2] > 0)
    )

    points = points[valid]
    first_inliers = first_inliers[valid]
    second_inliers = second_inliers[valid]

    if len(points) < 8:
        raise ValueError("Too few valid triangulated points.")

    first_error = np.linalg.norm(
        project_points(points, first_projection) - first_inliers,
        axis=1,
    )
    second_error = np.linalg.norm(
        project_points(points, second_projection) - second_inliers,
        axis=1,
    )

    median_error = float(np.median(np.concatenate([first_error, second_error])))

    return Reconstruction(
        points=points,
        rotation=rotation,
        translation=translation,
        match_count=match_count,
        inlier_count=len(points),
        median_reprojection_error=median_error,
        first_observations=first_inliers,
        second_observations=second_inliers,
    )


def save_ply(path, points):
    """Save a simple ASCII point cloud that MeshLab or Open3D can open."""
    with open(path, "w", encoding="utf-8") as output:
        output.write("ply\n")
        output.write("format ascii 1.0\n")
        output.write(f"element vertex {len(points)}\n")
        output.write("property float x\n")
        output.write("property float y\n")
        output.write("property float z\n")
        output.write("end_header\n")

        for x, y, z in points:
            output.write(f"{x} {y} {z}\n")
