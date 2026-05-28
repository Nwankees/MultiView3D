"""Reconstruct a sparse 3D map from an ordered sequence of images."""

import argparse
from pathlib import Path

import numpy as np

from src.multiview3d.geometry import save_ply
from src.multiview3d.incremental import reconstruct_sequence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", help="Folder containing ordered image files")
    parser.add_argument("--output", default="sequence_cloud.ply")
    parser.add_argument("--poses", default="camera_poses.npz")

    for parameter in ("fx", "fy", "cx", "cy"):
        parser.add_argument(f"--{parameter}", type=float, required=True)

    args = parser.parse_args()

    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    image_paths = sorted(
        path for path in Path(args.images).iterdir()
        if path.suffix.lower() in extensions
    )

    intrinsics = np.array([
        [args.fx, 0.0, args.cx],
        [0.0, args.fy, args.cy],
        [0.0, 0.0, 1.0],
    ])

    result = reconstruct_sequence(image_paths, intrinsics)
    save_ply(args.output, result.points)

    np.savez(
        args.poses,
        rotations=np.stack(result.camera_rotations),
        translations=np.stack(result.camera_translations),
        landmark_counts=np.asarray(result.tracked_landmarks),
    )

    print(f"Frames processed: {len(image_paths)}")
    print(f"Triangulated landmarks: {len(result.points)}")
    print(f"Tracked landmarks per frame: {result.tracked_landmarks}")
    print(f"Sparse map: {args.output}")
    print(f"Camera poses: {args.poses}")
    print("Scale was fixed arbitrarily from the initial two-view baseline.")


if __name__ == "__main__":
    main()
