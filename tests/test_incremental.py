"""Synthetic tests for incremental reconstruction geometry."""

import cv2
import numpy as np

from src.multiview3d.incremental import estimate_pnp, triangulate_world


def test_pnp_recovers_known_camera_pose():
    rng = np.random.default_rng(2)
    intrinsics = np.array([
        [650.0, 0.0, 320.0],
        [0.0, 650.0, 240.0],
        [0.0, 0.0, 1.0],
    ])

    points = np.column_stack([
        rng.uniform(-1.0, 1.0, 50),
        rng.uniform(-1.0, 1.0, 50),
        rng.uniform(3.0, 6.0, 50),
    ])
    rotation, _ = cv2.Rodrigues(np.array([0.03, -0.05, 0.01]))
    translation = np.array([0.4, 0.08, 0.03])

    camera_points = (rotation @ points.T).T + translation
    homogeneous = (intrinsics @ camera_points.T).T
    pixels = homogeneous[:, :2] / homogeneous[:, 2, None]
    pixels += rng.normal(0.0, 0.15, pixels.shape)

    estimated_pose, inliers = estimate_pnp(points, pixels, intrinsics)

    assert len(inliers) > 40
    assert np.linalg.norm(estimated_pose[0] - rotation) < 0.02
    assert np.linalg.norm(estimated_pose[1] - translation) < 0.05


def test_triangulation_recovers_world_coordinates():
    intrinsics = np.array([
        [650.0, 0.0, 320.0],
        [0.0, 650.0, 240.0],
        [0.0, 0.0, 1.0],
    ])
    points = np.array([
        [0.0, 0.0, 4.0],
        [0.5, -0.2, 5.0],
        [-0.4, 0.1, 3.5],
    ])

    first_pose = (np.eye(3), np.zeros(3))
    second_pose = (np.eye(3), np.array([0.5, 0.0, 0.0]))

    def project(pose):
        camera_points = (pose[0] @ points.T).T + pose[1]
        homogeneous = (intrinsics @ camera_points.T).T
        return homogeneous[:, :2] / homogeneous[:, 2, None]

    recovered, valid = triangulate_world(
        project(first_pose),
        project(second_pose),
        intrinsics,
        first_pose,
        second_pose,
    )

    assert np.all(valid)
    np.testing.assert_allclose(recovered, points, atol=1e-4)
