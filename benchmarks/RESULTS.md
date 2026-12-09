# Real-image reconstruction smoke test

## Dataset and method

The test uses `skimage.data.stereo_motorcycle()`, which provides two **real, rectified stereo photographs** and a reference disparity map.

Run:

```bash
python -m pip install "scikit-image>=0.22"
python -m benchmarks.real_stereo_smoke
```

The camera intrinsics are **approximated** (`fx = fy = 700`, principal point at image center), so the generated 3D point cloud does **not** support metric accuracy claims.

## Recorded result — December 9, 2026

Measured using the `real-stereo` GitHub Actions job:

| Quantity | Observed value |
| --- | ---: |
| ORB correspondence matches | 963 |
| Recovered/triangulated positive-depth inliers | 899 |
| Matches with valid reference disparity | 818 |
| Median matched-disparity absolute difference | 0.5777 px |

The stereo photographs were rectified, so nearly zero reprojection residual in a two-camera reconstruction does not establish accurate 3D geometry; that number is intentionally **not** presented as a reconstruction accuracy metric.

## Evidence and limitations

- Code: `benchmarks/real_stereo_smoke.py`
- CI workflow: `.github/workflows/real-image.yml`
- This is a **single-pair smoke test**, not a generalization study.
- Descriptor matches are sampled at integer coordinates in the reference disparity map.
- Camera calibration is approximate, and translation scale is undetermined.
- Real multiview sequence accuracy and COLMAP comparisons remain outstanding.

**Resume-appropriate interpretation:** the pipeline recovered 899 positive-depth matches on one real stereo pair and achieved a 0.58 px median correspondence/disparity difference on the reference data. Do not interpret that as verified 3D position accuracy or SLAM performance.
