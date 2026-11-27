# Pre-registration 2: a failure gate plus a conformal error bound (written before running `calibrate.py`)

Context: study 1 (`REPORT.md`) showed that the Laplace covariance cannot be fixed by one scale factor, and
(exploratory) that `cloud_conf`, the final cost and coarse-to-fine disagreement separate failures well. Those
per-frame values have therefore been seen. What has NOT been computed is any model fitted on one drive and evaluated
on the other. This file fixes that test.

Data: the existing per-frame results `results/kitti_0052.json` (234 frames) and `results/kitti_0009.json` (666 frames).
All three conditions are pooled, because a deployment does not know its condition. Both directions are evaluated:
fit on 0052 / test on 0009, and fit on 0009 / test on 0052. Nothing is tuned on the test drive.

Failure: camera-centre error >= 2 m or rotation error >= 5 deg (the DRS-VPT recall threshold).

Method (no new inference, numpy/scipy only):
1. Gate. Logistic regression on three standardised features: log(final cost), cloud_conf mean, and
   log(coarse-to-fine disagreement in m). It is fitted on the fit drive. The reject threshold is the largest score
   threshold that still rejects >= 95 % of the fit drive's failures.
2. Bound. On fit-drive frames that pass the gate, the nonconformity score is s = error_t / sigma_t (Laplace).
   The bound for a new frame is q * sigma_t, with q the conformal (1 - alpha) quantile, alpha = 0.10:
   the ceil((n + 1)(1 - alpha))-th smallest s.
3. Baseline. Laplace sigma_t with one scalar inflation k fitted on all fit-drive frames so that 90 % have
   error_t <= k * sigma_t. No gate.

Pass criteria, all four required in BOTH directions:
- G1: the gate rejects >= 90 % of test-drive failures.
- G2: the gate rejects <= 10 % of test-drive non-failures.
- C1: among test-drive frames that pass the gate, coverage of error_t <= bound is in [85, 95] %. The target is 90 %.
  Exchangeability across drives is not guaranteed, which is the point of the test.
- C2: the baseline's test-drive coverage is outside [85, 95] % in at least one direction, or its median bound is at
  least 1.5x wider than the gated bound. Otherwise the gate adds nothing.

Reported regardless of outcome: all four numbers per direction; the median bound (m) for gated and baseline; and
failures that leak through the gate, with their errors.
