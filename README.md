# MultiView3D

**Status: early classical two-view reconstruction prototype.** No pretrained foundation model, COLMAP comparison, or bundle adjustment is implemented yet.

## Setup
```bash
python -m pip install -r requirements.txt
python -m pytest -q
python run.py first.jpg second.jpg --fx 700 --fy 700 --cx 320 --cy 240 --output cloud.ply
```
The camera calibration values are examples, not defaults that work for all images.

## How it works
1. Detect ORB image features and ratio-filter descriptor matches.
2. Estimate essential matrix with calibrated camera intrinsics and RANSAC.
3. Recover relative pose and triangulate correspondences.
4. Remove negative-depth triangulations and export a sparse PLY point cloud.
5. Report median pixel reprojection error.

**Limitations:** No absolute scale for monocular geometry; no multi-image sequence pipeline, learned model comparison, bundle adjustment or ground-truth benchmark yet. Reprojection consistency is not the same as reconstruction accuracy.

## Next experiments
- Collect calibrated image sequences.
- Add multiview triangulation, a bundle-adjustment optimizer, and reference COLMAP results.
- Evaluate a pretrained geometric vision model only after the classical baseline is reliable.

## Interview study
Explain the essential vs fundamental matrix, RANSAC, cheirality, low parallax, and why translation has no metric scale.
