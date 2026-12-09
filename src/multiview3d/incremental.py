"""Incremental structure-from-motion using calibrated ORB landmarks.

The first two cameras establish an arbitrary unit baseline. Subsequent
camera poses are estimated relative to that initial reconstruction.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ReconstructionSequence:
    points: np.ndarray
    camera_rotations: list
    camera_translations: list
    tracked_landmarks: list


def project(points, intrinsics, rotation, translation):
    camera_points = (rotation @ points.T).T + translation.reshape(1, 3)
    homogeneous = (intrinsics @ camera_points.T).T
    return homogeneous[:, :2] / homogeneous[:, 2, None]


def triangulate_world(first_pixels, second_pixels, intrinsics,
                      first_pose, second_pose, max_error_px=2.0):
    """Triangulate paired observations and filter invalid 3D points."""
    first_rotation, first_translation = first_pose
    second_rotation, second_translation = second_pose

    first_projection = intrinsics @ np.column_stack([
        first_rotation, first_translation.reshape(3)
    ])
    second_projection = intrinsics @ np.column_stack([
        second_rotation, second_translation.reshape(3)
    ])

    homogeneous = cv2.triangulatePoints(
        first_projection,
        second_projection,
        np.asarray(first_pixels).T,
        np.asarray(second_pixels).T,
    )

    finite = np.abs(homogeneous[3]) > 1e-10
    points = np.full((homogeneous.shape[1], 3), np.nan)

    points[finite] = (
        homogeneous[:3, finite] / homogeneous[3, finite]
    ).T

    first_depth = (
        first_rotation @ points.T + first_translation.reshape(3, 1)
    )[2]
    second_depth = (
        second_rotation @ points.T + second_translation.reshape(3, 1)
    )[2]

    valid = (
        finite
        & np.isfinite(points).all(axis=1)
        & (first_depth > 1e-6)
        & (second_depth > 1e-6)
    )

    valid_indices = np.flatnonzero(valid)
    reprojection_valid = np.zeros(len(points), dtype=bool)

    if len(valid_indices):
        first_prediction = project(
            points[valid_indices], intrinsics, first_rotation, first_translation
        )
        second_prediction = project(
            points[valid_indices], intrinsics, second_rotation, second_translation
        )

        first_error = np.linalg.norm(
            first_prediction - np.asarray(first_pixels)[valid_indices], axis=1
        )
        second_error = np.linalg.norm(
            second_prediction - np.asarray(second_pixels)[valid_indices], axis=1
        )

        reprojection_valid[valid_indices] = (
            (first_error < max_error_px)
            & (second_error < max_error_px)
        )

    return points, valid & reprojection_valid


def estimate_pnp(world_points, image_pixels, intrinsics, threshold_px=3.0):
    """Estimate world-to-camera rotation and translation using PnP RANSAC."""
    if len(world_points) < 6:
        raise ValueError("PnP requires at least six 3D-to-2D matches.")

    success, rotation_vector, translation, inliers = cv2.solvePnPRansac(
        np.asarray(world_points, dtype=np.float64),
        np.asarray(image_pixels, dtype=np.float64),
        intrinsics,
        None,
        iterationsCount=150,
        reprojectionError=threshold_px,
        confidence=0.999,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )

    if not success or inliers is None or len(inliers) < 6:
        raise ValueError("Not enough consistent landmarks for PnP.")

    rotation, _ = cv2.Rodrigues(rotation_vector)
    return (rotation, translation.reshape(3)), inliers.ravel()


def match_descriptors(first_descriptors, second_descriptors):
    """Ratio-filter ORB descriptor matches with unique target keypoints."""
    if first_descriptors is None or second_descriptors is None:
        raise ValueError("Image has no descriptors.")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    candidates = matcher.knnMatch(
        first_descriptors, second_descriptors, k=2
    )

    best_by_target = {}

    for pair in candidates:
        if len(pair) != 2:
            continue

        best, alternative = pair
        if best.distance >= 0.75 * alternative.distance:
            continue

        previous = best_by_target.get(best.trainIdx)
        if previous is None or best.distance < previous.distance:
            best_by_target[best.trainIdx] = best

    return list(best_by_target.values())


def reconstruct_sequence(image_paths, intrinsics, minimum_pnp_matches=8):
    """Build a sparse landmark map from ordered images.

    This is a small incremental SfM baseline without loop closure or
    global bundle adjustment. It can fail on low-overlap images.
    """
    image_paths = list(image_paths)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)

    if len(image_paths) < 2 or intrinsics.shape != (3, 3):
        raise ValueError("Provide at least two images and 3x3 intrinsics.")

    detector = cv2.ORB_create(nfeatures=5000)

    def extract(path):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not read image: {path}")

        keypoints, descriptors = detector.detectAndCompute(image, None)
        if descriptors is None or len(keypoints) < 8:
            raise ValueError(f"Too few features in image: {path}")

        pixels = np.asarray(
            [keypoint.pt for keypoint in keypoints],
            dtype=np.float64,
        )
        return pixels, descriptors

    first_pixels, first_descriptors = extract(image_paths[0])
    second_pixels, second_descriptors = extract(image_paths[1])
    initial_matches = match_descriptors(first_descriptors, second_descriptors)

    if len(initial_matches) < 8:
        raise ValueError("Not enough correspondences to initialize.")

    first_indices = np.array([m.queryIdx for m in initial_matches])
    second_indices = np.array([m.trainIdx for m in initial_matches])

    essential_matrix, mask = cv2.findEssentialMat(
        first_pixels[first_indices],
        second_pixels[second_indices],
        intrinsics,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.5,
    )

    if essential_matrix is None:
        raise ValueError("Could not estimate initial camera pose.")

    _, second_rotation, second_translation, pose_mask = cv2.recoverPose(
        essential_matrix,
        first_pixels[first_indices],
        second_pixels[second_indices],
        intrinsics,
        mask=mask,
    )

    inlier = pose_mask.ravel() != 0
    first_indices = first_indices[inlier]
    second_indices = second_indices[inlier]

    first_pose = (np.eye(3), np.zeros(3))
    second_pose = (second_rotation, second_translation.reshape(3))

    initial_points, accepted = triangulate_world(
        first_pixels[first_indices],
        second_pixels[second_indices],
        intrinsics,
        first_pose,
        second_pose,
    )

    if accepted.sum() < minimum_pnp_matches:
        raise ValueError("Initialization has too few valid landmarks.")

    world_points = []
    previous_landmarks = {}

    for second_index, point, valid in zip(
        second_indices, initial_points, accepted
    ):
        if valid:
            previous_landmarks[int(second_index)] = len(world_points)
            world_points.append(point)

    poses = [first_pose, second_pose]
    tracked_counts = [0, len(previous_landmarks)]
    previous_pixels = second_pixels
    previous_descriptors = second_descriptors

    for path in image_paths[2:]:
        current_pixels, current_descriptors = extract(path)
        matches = match_descriptors(previous_descriptors, current_descriptors)

        tracked_matches = [
            match for match in matches
            if match.queryIdx in previous_landmarks
        ]

        if len(tracked_matches) < minimum_pnp_matches:
            raise ValueError(f"Too few tracked landmarks in: {path}")

        world_observations = np.asarray([
            world_points[previous_landmarks[match.queryIdx]]
            for match in tracked_matches
        ])
        image_observations = np.asarray([
            current_pixels[match.trainIdx]
            for match in tracked_matches
        ])

        current_pose, pnp_inliers = estimate_pnp(
            world_observations, image_observations, intrinsics
        )

        current_landmarks = {}
        for match_index in pnp_inliers:
            match = tracked_matches[match_index]
            current_landmarks[match.trainIdx] = (
                previous_landmarks[match.queryIdx]
            )

        new_matches = [
            match for match in matches
            if match.queryIdx not in previous_landmarks
        ]

        if new_matches:
            previous_observations = np.asarray([
                previous_pixels[match.queryIdx] for match in new_matches
            ])
            current_observations = np.asarray([
                current_pixels[match.trainIdx] for match in new_matches
            ])

            new_points, valid_points = triangulate_world(
                previous_observations,
                current_observations,
                intrinsics,
                poses[-1],
                current_pose,
            )

            for match, point, accepted_point in zip(
                new_matches, new_points, valid_points
            ):
                if accepted_point and match.trainIdx not in current_landmarks:
                    current_landmarks[match.trainIdx] = len(world_points)
                    world_points.append(point)

        poses.append(current_pose)
        tracked_counts.append(len(current_landmarks))
        previous_pixels = current_pixels
        previous_descriptors = current_descriptors
        previous_landmarks = current_landmarks

    return ReconstructionSequence(
        points=np.asarray(world_points),
        camera_rotations=[rotation for rotation, _ in poses],
        camera_translations=[translation for _, translation in poses],
        tracked_landmarks=tracked_counts,
    )
