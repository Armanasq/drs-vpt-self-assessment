"""Pre-registration 2: failure gate + split-conformal error bound, fitted on one drive and tested on the other.
usage: python calibrate.py results/kitti_0052.json results/kitti_0009.json   (numpy, scipy, matplotlib)
Writes results/calibration.json and figs/fig4_gate_and_bound.png."""
import sys, json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).parent
D = {Path(p).stem.split("_")[-1]: json.load(open(p))["rows"] for p in sys.argv[1:3]}
ALPHA, FAIL_REJECT = 0.10, 0.95

def table(rows):
    f = lambda k: np.array([r[k] for r in rows], float)
    sig = np.array([np.sqrt(np.trace(np.array(r["Sigma"])[:3, :3])) for r in rows])
    X = np.c_[np.log(f("cost")), f("cloud_conf_mean"), np.log(f("dis_coarse_fine_m") + 1e-4)]
    fail = (f("rte") >= 2) | (f("rre") >= 5)
    return X, f("rte"), sig, fail, np.array([r["cond"] for r in rows])

def fit_logistic(X, y):  # L2 (1e-3) logistic regression; returns standardisation + weights
    mu, sd = X.mean(0), X.std(0); Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    nll = lambda w: np.sum(np.logaddexp(0, Z @ w) - y * (Z @ w)) + 1e-3 * w[1:] @ w[1:]
    w = minimize(nll, np.zeros(Z.shape[1]), method="BFGS").x
    return lambda Xn: np.c_[np.ones(len(Xn)), (Xn - mu) / sd] @ w, w

def conformal_q(s, alpha):
    s = np.sort(s); k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return s[min(k, len(s)) - 1]

out = {}
for A, B in (("0052", "0009"), ("0009", "0052")):
    XA, eA, sA, fA, _ = table(D[A]); XB, eB, sB, fB, cB = table(D[B])
    score, w = fit_logistic(XA, fA.astype(float))
    thr = np.quantile(score(XA)[fA], 1 - FAIL_REJECT)  # reject score >= thr: catches >= 95 % of fit-drive failures
    passA, passB = score(XA) < thr, score(XB) < thr
    q = conformal_q(eA[passA] / sA[passA], ALPHA)
    k = np.quantile(eA / sA, 1 - ALPHA)  # baseline: one inflation of the Laplace sigma, no gate
    covB = float(np.mean(eB[passB] <= q * sB[passB])); covB_base = float(np.mean(eB <= k * sB))
    leak = [dict(cond=str(c), rte=float(e)) for c, e, p, f in zip(cB, eB, passB, fB) if p and f]
    r = dict(fit=A, test=B, n_test=int(len(eB)), n_fail_test=int(fB.sum()), logistic_w=w.tolist(), threshold=float(thr),
             G1_fail_rejected=float(np.mean(~passB[fB])), G2_good_rejected=float(np.mean(~passB[~fB])),
             q=float(q), C1_cov_gated=covB, bound_median_gated_m=float(np.median(q * sB[passB])),
             k=float(k), cov_baseline=covB_base, bound_median_baseline_m=float(np.median(k * sB)),
             cov_baseline_on_pass=float(np.mean(eB[passB] <= k * sB[passB])), leaked_failures=leak,
             per_condition={c: dict(n_pass=int((passB & (cB == c)).sum()), cov=float(np.mean(eB[passB & (cB == c)] <= q * sB[passB & (cB == c)])))
                            for c in ("full", "sparse", "occl")})
    r["pass"] = dict(G1=r["G1_fail_rejected"] >= 0.90, G2=r["G2_good_rejected"] <= 0.10, C1=0.85 <= covB <= 0.95)
    out[f"{A}->{B}"] = r
    print(f"fit {A} -> test {B}: failures {r['n_fail_test']}/{r['n_test']} | G1 rejected {100 * r['G1_fail_rejected']:.0f}% of failures"
          f" | G2 rejected {100 * r['G2_good_rejected']:.1f}% of good | C1 gated coverage {100 * covB:.1f}% (median bound {r['bound_median_gated_m']:.3f} m)"
          f" | baseline coverage {100 * covB_base:.1f}% (median bound {r['bound_median_baseline_m']:.3f} m) | leaked {len(leak)}")
    print("   per condition (gated):", {c: f"{100 * v['cov']:.0f}% of {v['n_pass']}" for c, v in r["per_condition"].items()})
bases = [out[d] for d in out]
C2 = any(not (0.85 <= b["cov_baseline"] <= 0.95) for b in bases) or any(b["bound_median_baseline_m"] >= 1.5 * b["bound_median_gated_m"] for b in bases)
out["verdict"] = dict(all_G1=all(b["pass"]["G1"] for b in bases), all_G2=all(b["pass"]["G2"] for b in bases),
                      all_C1=all(b["pass"]["C1"] for b in bases), C2=bool(C2))
out["verdict"]["passed"] = all(out["verdict"].values())
print("verdict:", out["verdict"])
json.dump(out, open(HERE / "results/calibration.json", "w"), indent=1, default=bool)

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
for ax, (key, r) in zip(axs, (kv for kv in out.items() if "->" in kv[0])):
    XB, eB, sB, fB, _ = table(D[r["test"]]); s, _ = fit_logistic(*(lambda t: (t[0], t[3].astype(float)))(table(D[r["fit"]])))
    p = s(XB) < r["threshold"]
    ax.scatter(r["q"] * sB[p], eB[p], s=12, c="#2a78d6", alpha=.75, edgecolors="#fcfcfb", linewidths=.4, label=f"accepted ({p.sum()}): {100 * r['C1_cov_gated']:.0f}% under bound")
    ax.scatter(r["q"] * sB[~p], eB[~p], s=14, c="#eb6834", marker="x", label=f"rejected by gate ({(~p).sum()})")
    ax.plot([1e-2, 30], [1e-2, 30], color="#888", lw=1, ls="--"); ax.text(0.05, 0.06, "error = bound", color="#666", fontsize=8, rotation=33)
    ax.axhline(2, color="#bbb", lw=.8); ax.text(0.011, 2.3, "failure (2 m)", color="#666", fontsize=8)
    ax.set(xscale="log", yscale="log", xlabel="conformal 90 % bound q·σ_t (m)", title=f"fit on {r['fit']}, tested on {r['test']}")
    ax.title.set_fontsize(10); ax.title.set_ha("left"); ax.title.set_x(0)
    ax.grid(True, color="#e6e6e3", lw=.6); [ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.legend(fontsize=8, frameon=False, loc="upper left")
axs[0].set_ylabel("camera-centre error (m)")
fig.savefig(HERE / "figs/fig4_gate_and_bound.png", dpi=160, facecolor="#fcfcfb")
