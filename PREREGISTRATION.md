# Pre-registration (written 2026-11-27, after a 2-frame smoke test, before the full run)

Question: does DRS-VPT (ori-drs/drs-vpt @ a13d571, weights fulkast/drs_vpt @ 23ca4da) hold an internal signal that
predicts its own pose error, and is its Gauss-Newton Hessian usable as a pose covariance?

Data: KITTI raw 2011_09_26 drive 0052 (all 78 frames) and drive 0009 (stride 2, 224 frames), image_02 vs own Velodyne
sweep, paper perturbation protocol, three conditions (full / sparse 5 % / 40 deg occlusion wedge). GT = factory
camera-LiDAR calibration (its own error is unknown and is a floor on what can be measured).

Smoke test seen before writing this: frame 0 of 0052 only, Laplace sigma_t 0.24-0.62 m vs errors 0.02-0.13 m.

H1 (ranking). Within each condition (never pooled, because condition alone moves both error and point counts),
at least one finest-level signal (Laplace sigma_t, weight mass, cost, coarse-fine disagreement) has Spearman
rho >= 0.3 with camera-centre error on both drives. Refuted if every signal has |rho| < 0.2 within condition.
Control: cloud_conf (previous null result, expected |rho| < 0.2).

H2 (calibration). The raw Laplace covariance is mis-scaled. After one scalar inflation k fitted on drive 0052
(median NEES_t = chi2_3 median), coverage of the 95 % translation ellipsoid on drive 0009 is within [85, 99] %.
Refuted if outside that band in any condition.

H3 (bias). If the per-frame error vectors eps_t share a non-zero mean much larger than their spread, the measured
"error" is dominated by a common offset (factory calibration or model bias), and H1 can only explain the residual.
Reported, not tested.

Analysis decided in advance: Spearman with 1000x bootstrap 95 % CI per drive x condition; NEES_t and 6-dof NEES;
coverage at 68/95 %; bias = |mean(eps_t)| vs per-axis std.
