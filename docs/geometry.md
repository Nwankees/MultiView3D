# Geometry notes

## Two-view calibration

Pixel coordinates are converted to normalized camera coordinates with the inverse intrinsic matrix:

`x = K^{-1} [u, v, 1]^T`.

For two calibrated views, corresponding normalized rays satisfy the epipolar constraint:

`x_2^T E x_1 = 0`, where `E = [t]_x R`.

RANSAC repeatedly fits an essential matrix to candidate correspondences and rejects matches that disagree with the epipolar geometry.

## Recovering a relative camera pose

An essential matrix determines relative rotation and translation **direction**, not baseline length. Multiple pose decompositions exist, so the implementation uses positive-depth (cheirality) checks to choose a physically consistent solution.

The resulting points have an arbitrary scale. Multiplying the baseline and all reconstructed depths by the same factor leaves the image projections unchanged.

## Triangulation

Given projection matrices `P_1` and `P_2`, triangulation estimates a 3D point whose projections agree with the observed pixels. The code discards points behind either camera and those with excessive reprojection error.

Reprojection error alone cannot prove metric accuracy: two incorrect cameras can still produce a self-consistent reconstruction.

## Incremental reconstruction

The first pair establishes an arbitrary world coordinate system. New views reuse tracked landmarks with PnP, which estimates a **world-to-camera** transform from known 3D points and observed 2D pixels. New correspondences can then be triangulated using two known camera poses.

Persistent errors accumulate without global optimization or loop closure. Low-parallax scenes, repeated textures, or moving objects can break matching and pose estimation.

## Bundle adjustment

For camera pose parameters and 3D points, the ideal objective minimizes the sum of image reprojection residuals:

`min sum_i || project(K, R_j, t_j, X_i) - x_ij ||^2`.

The included SciPy experiment uses a robust loss and fixes the first camera and unit baseline gauge, but its dense Jacobian is unsuitable for large-scale scenes.

## Follow-up experiments

- Compare matching and mapping on low-parallax versus wide-baseline sequences.
- Add outlier pruning after PnP and triangulation.
- Replace dense optimization with a sparse solver.
- Compare camera poses and sparse reconstruction against established SfM systems.
