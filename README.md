# MultiView3D

Classical two-view 3D reconstruction, with a small-scene bundle-adjustment experiment.

## What works

- ORB descriptors and ratio-test correspondence filtering.
- Essential-matrix RANSAC, relative camera-pose recovery and triangulation.
- Cheirality filtering, reprojection-error reporting, and sparse PLY export.
- Small-scene robust bundle adjustment through both the CLI and Python API, with an explicitly fixed monocular scale gauge.
- Synthetic geometry and optimizer regression tests.

An experimental incremental multiview pipeline is also available. It tracks ORB landmarks and estimates later camera poses using PnP. Learned model comparisons, loop closure, and scalable global bundle adjustment are still future work.

## Install

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

## Two-image example

```bash
python run.py image_01.jpg image_02.jpg \
    --fx 700 --fy 700 --cx 320 --cy 240 --output cloud.ply
```

Intrinsics above are placeholders. Use measured focal lengths and principal point for your camera.

The sparse point cloud is not metric because monocular two-view geometry cannot recover baseline length.

To run the small-scene optimizer on a sampled set of landmarks:

```bash
python run.py image_01.jpg image_02.jpg \
    --fx 700 --fy 700 --cx 320 --cy 240 \
    --output cloud.ply --refine --refine-points 24
```

This produces a separate `cloud_refined.ply` containing the refined subset. It is **not** a complete optimized reconstruction.

## Ordered image sequences

```bash
python run_sequence.py frames/ \
    --fx 700 --fy 700 --cx 320 --cy 240 \
    --output sequence_cloud.ply --poses camera_poses.npz
```

Files are processed in filename order, so use zero-padded names such as `frame_0001.jpg`. The sequence algorithm initializes from two images, tracks 3D landmarks through descriptor matching, uses PnP to estimate subsequent poses, and triangulates new landmarks.

This is **experimental**: consecutive images must have reliable overlap and parallax, and the pipeline has not yet been validated against a real dataset.

## Optimization experiment

`src/multiview3d/refinement.py` provides `refine_two_view(...)`, which refines paired observations, camera rotation, translation direction, and landmarks with SciPy. The CLI intentionally limits dense optimization to at most 50 landmarks so the computation remains manageable.

## What's next

1. Validate incremental reconstruction on real calibrated image sequences.
2. Add outlier pruning and scalable bundle adjustment.
3. Compare against COLMAP on public scenes.
4. Introduce and evaluate learned geometry models.

## Interview notes

Be able to explain essential versus fundamental matrices, camera intrinsics, triangulation, cheirality, scale ambiguity, robust losses, and the difference between reprojection error and ground-truth reconstruction accuracy.
