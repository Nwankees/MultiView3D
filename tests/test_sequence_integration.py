"""Integration test: reconstruct several synthetic textured camera views."""

import cv2
import numpy as np

from src.multiview3d.incremental import reconstruct_sequence


def test_reconstruction_from_four_textured_images(tmp_path):
    rng = np.random.default_rng(11)
    width, height = 640, 480

    intrinsics = np.array([
        [600.0, 0.0, width / 2],
        [0.0, 600.0, height / 2],
        [0.0, 0.0, 1.0],
    ])

    world_points = np.column_stack([
        rng.uniform(-1.5, 1.5, 300),
        rng.uniform(-0.9, 0.9, 300),
        rng.uniform(4.0, 8.0, 300),
    ])

    # Each landmark gets a reproducible binary texture patch.
    patches = rng.integers(
        0, 2, (300, 13, 13), dtype=np.uint8
    ) * 255

    image_paths = []

    for index, horizontal_shift in enumerate([0.0, 0.25, 0.5, 0.75]):
        image = np.full((height, width), 35, dtype=np.uint8)

        camera_points = world_points + np.array([
            horizontal_shift, 0.0, 0.0
        ])
        homogeneous = (intrinsics @ camera_points.T).T
        pixels = np.rint(
            homogeneous[:, :2] / homogeneous[:, 2, None]
        ).astype(int)

        for (x, y), patch in zip(pixels, patches):
            if x < 7 or y < 7 or x >= width - 7 or y >= height - 7:
                continue
            image[y - 6:y + 7, x - 6:x + 7] = patch

        path = tmp_path / f"frame_{index:03d}.png"
        assert cv2.imwrite(str(path), image)
        image_paths.append(path)

    result = reconstruct_sequence(image_paths, intrinsics)

    assert len(result.camera_rotations) == 4
    assert len(result.camera_translations) == 4
    assert len(result.points) > 20
