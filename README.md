# MultiView3D

Classical two-view 3D reconstruction, with a small-scene bundle-adjustment experiment.

## What works

- ORB descriptors and ratio-test correspondence filtering.
- Essential-matrix RANSAC, relative camera-pose recovery and triangulation.
- Cheirality filtering, reprojection-error reporting, and sparse PLY export.
- Small-scene robust bundle adjustment through both the CLI and Python API, with an explicitly fixed monocular scale gauge.
- Synthetic geometry and optimizer regression tests.

This is not yet a general multiview reconstruction system. VGGT, DUSt3R, COLMAP evaluation, multi-camera tracks, and scalable sparse optimization are still future work.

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

## Optimization experiment

`src/multiview3d/refinement.py` provides `refine_two_view(...)`, which refines paired observations, camera rotation, translation direction, and landmarks with SciPy. The CLI intentionally limits dense optimization to at most 50 landmarks so the computation remains manageable.

## What's next

1. Support calibrated image sequences and consistent landmark IDs.
2. Add sparse bundle adjustment with the appropriate gauge constraints.
3. Compare against COLMAP on public scenes.
4. Introduce and evaluate learned geometry models.

## Interview notes

Be able to explain essential versus fundamental matrices, camera intrinsics, triangulation, cheirality, scale ambiguity, robust losses, and the difference between reprojection error and ground-truth reconstruction accuracy.
