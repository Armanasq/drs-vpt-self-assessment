"""Analysis fixed in PREREGISTRATION.md. Usage: python analyse.py results/kitti_0052.json results/kitti_0009.json
Writes results/summary.json, figs/*.png and prints the tables used in REPORT.md. Needs numpy, scipy, matplotlib."""
import sys, json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, chi2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = Path(__file__).parent
drives = {Path(p).stem.split("_")[-1]: json.load(open(p))["rows"] for p in sys.argv[1:]}
CONDS = ["full", "sparse", "occl"]
COL = {"0052": "#2a78d6", "0009": "#eb6834"}  # categorical slots 1-2 (dataviz reference palette), fixed per drive

def sig(r):
    S = np.array(r["Sigma"])
    return dict(sigma_t=np.sqrt(np.trace(S[:3, :3])), sigma_r=np.rad2deg(np.sqrt(np.trace(S[3:, 3:]))),
                cost=r["cost"], w_mean=r["w_mean_valid"], wunc_mean=r["wunc_mean_valid"], n_valid=r["n_valid"],
                dis_cf=r["dis_coarse_fine_m"], dis_l12=r["dis_l1_l2_m"], cloud_conf=r["cloud_conf_mean"])
SIGNALS = list(sig(drives[next(iter(drives))][0]))

def boot_rho(x, y, n=1000, seed=0):
    rng = np.random.default_rng(seed); k = len(x)
    bs = [spearmanr(x[i], y[i])[0] for i in (rng.integers(0, k, k) for _ in range(n))]
    return float(spearmanr(x, y)[0]), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))

def sel(d, c): return [r for r in drives[d] if r["cond"] == c]
def nees_t(r): S = np.array(r["Sigma"])[:3, :3]; e = np.array(r["eps"])[:3]; return float(e @ np.linalg.solve(S, e))

out = dict(errors={}, spearman={}, bias={}, calibration={})
print("\n## Error per drive x condition (camera-centre m, rotation deg)")
for d in drives:
    for c in CONDS:
        rs = sel(d, c); t = np.array([r["rte"] for r in rs]); a = np.array([r["rre"] for r in rs])
        ok = (t < 2) & (a < 5)
        out["errors"][f"{d}/{c}"] = dict(n=len(rs), recall=float(ok.mean()), rte_med=float(np.median(t)), rte_p90=float(np.percentile(t, 90)),
                                        rte_max=float(t.max()), rre_med=float(np.median(a)), sigma_t_med=float(np.median([sig(r)["sigma_t"] for r in rs])))
        print(f"{d} {c:6s} n={len(rs):3d} recall={100 * ok.mean():5.1f}%  rte med {np.median(t):.3f} p90 {np.percentile(t, 90):.3f} max {t.max():.2f}"
              f"  rre med {np.median(a):.2f}  Laplace sigma_t med {out['errors'][f'{d}/{c}']['sigma_t_med']:.3f}")

print("\n## H1: Spearman rho(signal, camera-centre error) within condition [95% bootstrap CI]")
print("signal".ljust(11) + "".join(f"{d}/{c}".rjust(22) for d in drives for c in CONDS))
for s in SIGNALS:
    line = s.ljust(11)
    for d in drives:
        for c in CONDS:
            rs = sel(d, c); x = np.array([sig(r)[s] for r in rs]); y = np.array([r["rte"] for r in rs])
            rho = boot_rho(x, y); out["spearman"][f"{s}|{d}/{c}"] = rho
            line += f"{rho[0]:+.2f} [{rho[1]:+.2f},{rho[2]:+.2f}]".rjust(22)
    print(line)
def h1_pass(s): return all(out["spearman"][f"{s}|{d}/{c}"][0] >= 0.3 for d in drives for c in CONDS)
def h1_null(s): return all(abs(out["spearman"][f"{s}|{d}/{c}"][0]) < 0.2 for d in drives for c in CONDS)
out["H1"] = dict(signals_meeting_rho_0p3_everywhere=[s for s in SIGNALS if h1_pass(s) and s != "cloud_conf"],
                 signals_null_everywhere=[s for s in SIGNALS if h1_null(s)])
print("H1 signals with rho>=0.3 in every drive x condition:", out["H1"]["signals_meeting_rho_0p3_everywhere"])
print("signals with |rho|<0.2 everywhere:", out["H1"]["signals_null_everywhere"])

print("\n## H3: common offset of eps_t (camera axes x right, y down, z fwd; mm)")
for d in drives:
    for c in CONDS:
        E = np.array([r["eps"][:3] for r in sel(d, c)]) * 1e3
        m, sd = E.mean(0), E.std(0)
        out["bias"][f"{d}/{c}"] = dict(mean_mm=m.tolist(), std_mm=sd.tolist(), rms_mm=float(np.sqrt((E ** 2).sum(1).mean())),
                                      bias_share=float((m ** 2).sum() / (E ** 2).sum(1).mean()))
        print(f"{d} {c:6s} mean {np.round(m, 1)}  std {np.round(sd, 1)}  share of MSE from common offset {out['bias'][f'{d}/{c}']['bias_share']:.2f}")

print("\n## H2: Laplace translation covariance calibration (NEES_t ~ chi2_3 if calibrated)")
q68, q95, med3 = chi2.ppf(0.68, 3), chi2.ppf(0.95, 3), chi2.ppf(0.5, 3)
for fit, test in (("0052", "0009"), ("0009", "0052")):
    if fit not in drives or test not in drives: continue
    for c in CONDS:
        nf = np.array([nees_t(r) for r in sel(fit, c)]); nt = np.array([nees_t(r) for r in sel(test, c)])
        k = float(np.median(nf) / med3)  # one scalar variance inflation, fitted on the other drive
        cov = dict(raw_median_nees=float(np.median(nt)), raw_cov95=float((nt < q95).mean()), k=k,
                   cov68=float((nt / k < q68).mean()), cov95=float((nt / k < q95).mean()))
        cov["H2_pass"] = 0.85 <= cov["cov95"] <= 0.99
        out["calibration"][f"fit{fit}->test{test}/{c}"] = cov
        print(f"fit {fit} -> test {test} {c:6s}: raw median NEES {cov['raw_median_nees']:.3f} (calibrated 2.37), raw 95% cov {100 * cov['raw_cov95']:.0f}%;"
              f"  k={k:.3g} (sigma x{np.sqrt(k):.2f}) -> cov68 {100 * cov['cov68']:.0f}%  cov95 {100 * cov['cov95']:.0f}%  H2 {'pass' if cov['H2_pass'] else 'FAIL'}")

print("\n## EXPLORATORY (not pre-registered): failure detection, failure = rte > 0.5 m or rre > 2 deg")
def auroc(score, pos):  # Mann-Whitney U / (n_pos n_neg), ties counted half
    from scipy.stats import rankdata
    r = rankdata(score); n1 = pos.sum(); n0 = len(pos) - n1
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")
out["failure_auroc"] = {}
for d in drives:
    rs = [r for r in drives[d] if r["cond"] != "full"]  # stressed frames only; 'full' has no failures
    pos = np.array([(r["rte"] > 0.5) or (r["rre"] > 2) for r in rs])
    line = f"{d} sparse+occl: {pos.sum()}/{len(pos)} failures |"
    for s in SIGNALS:
        x = np.array([sig(r)[s] for r in rs]); x = -x if s in ("w_mean", "wunc_mean", "cloud_conf") else x  # higher = worse
        out["failure_auroc"][f"{s}|{d}"] = auroc(x, pos); line += f" {s} {out['failure_auroc'][f'{s}|{d}']:.2f}"
    print(line)
    fail = [r for r, p in zip(rs, pos) if p]; ok = [r for r, p in zip(rs, pos) if not p]
    st = lambda R: np.median([sig(r)["sigma_t"] for r in R]); nt = lambda R: np.median([nees_t(r) for r in R])
    out["failure_auroc"][f"laplace_{d}"] = dict(sigma_t_med_fail=float(st(fail)), sigma_t_med_ok=float(st(ok)),
                                                 rte_med_fail=float(np.median([r["rte"] for r in fail])), nees_med_fail=float(nt(fail)), nees_med_ok=float(nt(ok)))
    print(f"   Laplace on failures: median sigma_t {st(fail):.2f} m vs median error {np.median([r['rte'] for r in fail]):.2f} m, median NEES_t {nt(fail):.1f}"
          f"  | on successes: sigma_t {st(ok):.2f} m, NEES_t {nt(ok):.2f}")

json.dump(out, open(HERE / "results/summary.json", "w"), indent=1)

# ---- figures: one row, one panel per condition; drives as fixed categorical colours; log-log, y = x reference
(HERE / "figs").mkdir(exist_ok=True)
def panel_fig(xkey, xlabel, fname, diag):
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True, constrained_layout=True)
    for ax, c in zip(axs, CONDS):
        for d in drives:
            rs = sel(d, c); x = np.array([sig(r)[xkey] for r in rs]); y = np.array([r["rte"] for r in rs])
            rho = spearmanr(x, y)[0]
            ax.scatter(x, y, s=14, c=COL[d], alpha=0.75, edgecolors="#fcfcfb", linewidths=0.5, label=f"drive {d}  ρ={rho:+.2f}")
        if diag:
            lo, hi = 1e-3, 10; ax.plot([lo, hi], [lo, hi], color="#888", lw=1, ls="--"); ax.text(0.012, 0.0145, "error = σ", color="#666", fontsize=8, rotation=38)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(c, fontsize=10, loc="left")
        ax.grid(True, which="major", color="#e6e6e3", lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.set_xlabel(xlabel, fontsize=9); ax.legend(fontsize=8, frameon=False, loc="upper left")
    axs[0].set_ylabel("camera-centre error (m)", fontsize=9)
    fig.savefig(HERE / "figs" / fname, dpi=160, facecolor="#fcfcfb"); plt.close(fig)
panel_fig("sigma_t", "Laplace σ_t from the finest-level Hessian (m)", "fig1_laplace_sigma_vs_error.png", True)
panel_fig("cloud_conf", "mean coarse cloud_conf (control)", "fig2_cloudconf_vs_error.png", False)
panel_fig("dis_cf", "coarse-to-fine disagreement (m)", "fig3_coarse_fine_disagreement_vs_error.png", True)
print("\nwrote results/summary.json and figs/")
