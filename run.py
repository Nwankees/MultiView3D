"""Reconstruct a sparse point cloud from two calibrated images."""

import argparse

import cv2
import numpy as np

from src.multiview3d.geometry import match_orb, reconstruct, save_ply


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", help="Path to the first image")
    parser.add_argument("second", help="Path to the second image")

    for parameter in ("fx", "fy", "cx", "cy"):
        parser.add_argument(f"--{parameter}", required=True, type=float)

    parser.add_argument("--output", default="cloud.ply")
    return parser.parse_args()


def main():
    args = parse_args()

    first_image = cv2.imread(args.first)
    second_image = cv2.imread(args.second)

    first_points, second_points = match_orb(first_image, second_image)

    intrinsics = np.array(
        [
            [args.fx, 0, args.cx],
            [0, args.fy, args.cy],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )

    result = reconstruct(first_points, second_points, intrinsics)
    save_ply(args.output, result.points)

    print(f"Matches: {result.match_count}")
    print(f"Triangulated inliers: {result.inlier_count}")
    print(f"Median reprojection error: {result.median_reprojection_error:.3f} px")
    print(f"Saved point cloud: {args.output}")
    print("Note: monocular reconstruction has unknown metric scale.")


if __name__ == "__main__":
    main()
