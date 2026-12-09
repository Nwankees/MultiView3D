"""Reconstruct a sparse 3D point cloud from two calibrated images."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.multiview3d.geometry import match_orb, reconstruct, save_ply
from src.multiview3d.refinement import refine_two_view


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", help="First image")
    parser.add_argument("second", help="Second image")

    for parameter in ("fx", "fy", "cx", "cy"):
        parser.add_argument(f"--{parameter}", required=True, type=float)

    parser.add_argument("--output", default="cloud.ply")
    parser.add_argument(
        "--refine",
        action="store_true",
        help="Refine a small subset of landmarks using bundle adjustment",
    )
    parser.add_argument(
        "--refine-points",
        type=int,
        default=24,
        help="Maximum landmarks in the small dense optimizer (default: 24)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.refine_points < 8 or args.refine_points > 50:
        raise ValueError("--refine-points must be between 8 and 50.")

    first_image = cv2.imread(args.first)
    second_image = cv2.imread(args.second)
    first_pixels, second_pixels = match_orb(first_image, second_image)

    intrinsics = np.array(
        [
            [args.fx, 0, args.cx],
            [0, args.fy, args.cy],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )

    result = reconstruct(first_pixels, second_pixels, intrinsics)
    save_ply(args.output, result.points)

    print(f"Matches: {result.match_count}")
    print(f"Triangulated inliers: {result.inlier_count}")
    print(f"Median reprojection error: {result.median_reprojection_error:.3f} px")
    print(f"Raw point cloud saved to: {args.output}")

    if args.refine:
        # Dense optimization is expensive; choose evenly spaced landmarks.
        count = min(args.refine_points, len(result.points))
        indices = np.linspace(
            0, len(result.points) - 1, count, dtype=int
        )

        refined = refine_two_view(
            result.first_observations[indices],
            result.second_observations[indices],
            intrinsics,
            result.points[indices],
            result.rotation,
            result.translation,
        )

        output_path = Path(args.output)
        refined_path = output_path.with_name(
            output_path.stem + "_refined" + output_path.suffix
        )
        save_ply(refined_path, refined.points)

        print(f"Refinement sample size: {count}")
        print(f"Initial coordinate RMSE: {refined.initial_rmse:.3f} px")
        print(f"Final coordinate RMSE: {refined.final_rmse:.3f} px")
        print(f"Solver converged: {refined.success}")
        print(f"Refined subset saved to: {refined_path}")

    print("Note: monocular coordinates have arbitrary scale.")


if __name__ == "__main__":
    main()
