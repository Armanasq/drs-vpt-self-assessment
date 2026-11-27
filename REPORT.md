# Does DRS-VPT know when it is wrong?

Self-assessment signals of an image-to-LiDAR localiser, tested on KITTI raw. Independent study, 27 Nov 2026.
Code: `run.py` (instrumented inference), `analyse.py` (all numbers below). The analysis was fixed in
`PREREGISTRATION.md` before the full run; the failure-detection section was added afterwards and is marked as exploratory.

## Setup

- **Model.** DRS-VPT ([ori-drs/drs-vpt](https://github.com/ori-drs/drs-vpt) @ `a13d571`, weights `fulkast/drs_vpt` @ `23ca4da`), unmodified.
  It runs a transformer coarse pose, then 3 coarse-to-fine levels × 5 Levenberg-Marquardt steps on learned features,
  weighted by a robust loss × map confidence × image confidence. No pose covariance or failure flag is returned.
- **Instrumentation.** I wrap `aligner.run_optimization`, the same pattern as the repo's own `calibration_record`.
  At the final pose of the finest level I re-evaluate the aligner's own normal equations, giving the Laplace covariance
  Σ = σ²(Σᵢ wᵢJᵢᵀJᵢ)⁻¹ in its left-perturbation tangent [δt, δω]. The true error ε is expressed in the same tangent.
  To first order |δt| equals the camera-centre error, so NEES_t = ε_tᵀΣ_tt⁻¹ε_t is directly testable.
- **Data.** KITTI raw 2011_09_26, drive 0052 (all 78 frames) and drive 0009 (every 2nd frame, 222 frames).
  Camera image_02 against the same timestamp's Velodyne sweep, under the paper's protocol: the scan is moved by a
  random rigid transform and no prior is given. GT is the factory calibration.
- **Conditions.** `full` (whole scan); `sparse` (5 % of points); `occl` (a 40° azimuth wedge inside the camera view
  removed: the map no longer explains part of the image).
- **Repeatability.** Re-running 20 frames gives a median |Δerror| of 0.1–2 mm, rank ρ ≥ 0.96, and no
  success/failure flips (`results/determinism_0052_first20.json`).

## Results

Accuracy (camera-centre error, median / max; recall = error < 2 m and < 5°):

| drive | full | sparse | occl |
|---|---|---|---|
| 0052 | 0.035 m / 0.14 m, 100 % | 0.094 m / 10.1 m, 96 % | 0.41 m / 21.7 m, 55 % |
| 0009 | 0.066 m / 0.24 m, 100 % | 0.109 m / 8.7 m, 99 % | 0.15 m / 13.2 m, 89 % |

**H1, ranking: refuted as pre-registered.** No signal reaches Spearman ρ ≥ 0.3 in all six drive × condition cells.
- Laplace σ_t comes closest: 0.33–0.50 in five cells, 0.18 [0.03, 0.32] on 0009/full.
- On clean scans the error range is narrow (p90 7–12 cm, close to what the factory calibration can resolve), and every
  signal is weak.
- The earlier finding that `cloud_conf` does not predict error replicates on clean scans (ρ = 0.01 and −0.12), but it
  does not generalise. Under occlusion, `cloud_conf` gives ρ = −0.62 and −0.48.

**H2, covariance calibration: refuted.** The raw Laplace covariance is mis-scaled, in opposite directions depending
on whether the solution is right.
- Successful frames: median NEES_t 0.11–0.28, against 2.37 for a calibrated χ²₃. The covariance is several times too large.
- Failed frames: median NEES_t 10–38. The covariance is far too small.
- A single variance-inflation factor fitted on one drive and tested on the other gives 95 %-ellipsoid coverage of
  47–100 %, never inside the pre-registered [85, 99] % band. The fitted factors differ by up to 10× between drives
  under the same condition.

**Exploratory: failure detection** (failure = > 0.5 m or > 2°, stressed frames only; AUROC, 0.5 = chance):

| signal | 0052 (54/156 failures) | 0009 (55/444 failures) |
|---|---|---|
| `cloud_conf` (coarse head) | **0.94** | 0.87 |
| final weighted feature cost | 0.90 | 0.86 |
| coarse-to-fine disagreement | 0.82 | **0.88** |
| mean alignment weight | 0.84 | 0.80 |
| Laplace σ_t | 0.67 | 0.61 |

On failures, the median Laplace σ_t is 0.73 m and 0.46 m while the median error is 1.31 m and 1.68 m. On successes
it is 0.55 m and 0.38 m. The local curvature barely changes when the optimiser has converged in the wrong basin.

**H3, common offset.** On clean scans a shared offset explains 18 % (0052) and 32 % (0009) of the squared error
(mean ε_t of a few cm). This is consistent with a factory-calibration or model bias. It is a floor on what any
per-frame signal can explain, not a dominant term.

## What this means

DRS-VPT holds two different kinds of self-knowledge, and only one of them is exposed by the obvious estimator.
- The Gauss-Newton Hessian describes how sharply the cost curves around the converged pose. It is conservative when
  the pose is right and blind when the pose is wrong.
- Whether the pose is right at all is predicted far better (AUROC 0.86–0.94) by quantities the pipeline already
  computes: the coarse cloud confidence, the final weighted cost, and coarse-to-fine disagreement.

A downstream consumer, such as a change detector deciding whether a missing object moved or the frame was
mislocalised, therefore needs a two-part model: a learned validity gate and a separately calibrated local covariance.
A Laplace covariance alone does not provide that.

## Limits

- Two drives of one city dataset; the stress conditions are synthetic.
- The factory calibration is the reference, so errors of a few cm are near the measurement floor.
- The 40° wedge is a crude stand-in for real scene change.
- Σ uses the aligner's weights as if they were inverse variances; a different noise model would rescale it, but would
  not change rank-based results or the failure/success asymmetry.
- The failure threshold (0.5 m / 2°) was chosen after seeing the data. At the paper's own recall threshold
  (2 m / 5°: 38/156 and 26/444 failures) the ordering holds and sharpens:
  - `cloud_conf`: 0.95 and 0.96
  - final cost: 0.94 and 0.95
  - Laplace σ_t: 0.70 and 0.61
