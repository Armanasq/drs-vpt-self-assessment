"""Does DRS-VPT know when it is wrong? Instrumented re-run on KITTI raw (image_02 vs its own Velodyne sweep).

For every frame and stress condition it records the pose error against the factory calibration and every candidate
self-assessment signal the pipeline holds internally:
  cloud_conf   coarse cloud-head confidence (what an earlier test used; found rho ~ 0)
  w_*          the weights the finest Levenberg-Marquardt level actually uses (robust-loss x map conf x image conf)
  cost         weighted robust feature cost at the final pose
  Sigma        Laplace / Gauss-Newton covariance sigma^2 (sum_i w_i J_i^T J_i)^-1 at the final pose, in the
               aligner's own left-perturbation tangent [dt (3, camera frame, m), dw (3, rad)]
  dis_*        coarse-to-fine self-consistency (coarse vs final, level 1 vs level 2) and last-step size
Error vector eps (same tangent): T_gt = exp(eps) T_est, so NEES = eps^T Sigma^-1 eps is directly testable.
To first order the camera-centre error equals |eps_t| (c = -R^T t), so Sigma_tt is the centre covariance in camera axes.

Conditions (all use the paper protocol: scan moved by a seeded random rigid transform, no pose prior):
  full   whole sweep
  sparse 5 % of the points kept (seeded)
  occl   all points inside a 40 deg azimuth wedge inside the camera view removed (seeded centre within +-30 deg):
         a crude stand-in for a map that no longer matches part of the image
Run with slam_eval/.venv_drsvpt/bin/python run.py <drive_dir> <calib_dir> <out_json> [--stride N] [--limit N]
"""
import sys, json, glob, time, argparse, platform, subprocess, datetime
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from drs_vpt.hub import load_model
from drs_vpt.inference import encode_map, localize, read_image

ap = argparse.ArgumentParser()
ap.add_argument("drive"); ap.add_argument("calib"); ap.add_argument("out")
ap.add_argument("--stride", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--conditions", default="full,sparse,occl")
a = ap.parse_args(); drive, calib = Path(a.drive), Path(a.calib)
CONDS = a.conditions.split(",")

# ---- calibration (identical derivation to slam_eval/run_drsvpt.py and drs-vpt scripts/export_demo_sample.py)
def calib_file(p):
    d = {}
    for l in open(p):
        k, _, v = l.partition(":")
        try: d[k] = np.array([float(x) for x in v.split()])
        except ValueError: pass
    return d
c2c, v2c = calib_file(calib / "calib_cam_to_cam.txt"), calib_file(calib / "calib_velo_to_cam.txt")
P = c2c["P_rect_02"].reshape(3, 4); K = P[:, :3]
T_c0_v = np.eye(4); T_c0_v[:3, :3], T_c0_v[:3, 3] = v2c["R"].reshape(3, 3), v2c["T"]
Rr = np.eye(4); Rr[:3, :3] = c2c["R_rect_00"].reshape(3, 3)
T_c2_c0 = np.eye(4); T_c2_c0[:3, 3] = np.linalg.solve(K, P[:, 3])
T_c_v = T_c2_c0 @ Rr @ T_c0_v  # x_cam2 = T_c_v @ x_velo

def err(T, Tg):  # rotation (deg), camera-centre (m): same formulas as drs_vpt.viz.pose_error
    R, t, Rg, tg = T[:3, :3], T[:3, 3], Tg[:3, :3], Tg[:3, 3]
    return float(np.rad2deg(Rotation.from_matrix(R @ Rg.T).magnitude())), float(np.linalg.norm(-(R.T @ t) + Rg.T @ tg))

def eps_vec(T_est, T_gt):  # T_gt = (exp(dw), dt) @ T_est, the aligner's update convention (Pose.from_aa(dw, dt) @ T)
    dR = T_gt[:3, :3] @ T_est[:3, :3].T
    return np.r_[T_gt[:3, 3] - dR @ T_est[:3, 3], Rotation.from_matrix(dR).as_rotvec()]

def perturb(idx):  # identical to slam_eval/run_drsvpt.py
    r = np.random.default_rng(idx); T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", r.uniform(-np.pi, np.pi)).as_matrix(); T[:2, 3] = r.uniform(-10, 10, 2)
    return T

def stress(pts, cond, idx):
    r = np.random.default_rng(10_000 + idx)
    if cond == "full": return pts
    if cond == "sparse": return pts[r.random(len(pts)) < 0.05]
    if cond == "occl":  # velodyne x forward, y left; camera looks along +x
        az, c = np.rad2deg(np.arctan2(pts[:, 1], pts[:, 0])), r.uniform(-30, 30)
        return pts[np.abs(az - c) > 20]
    raise ValueError(cond)

def sweep(idx): return np.fromfile(drive / "velodyne_points/data" / f"{idx:010d}.bin", np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
def M(pose): return np.r_[np.c_[pose.R[0].double().cpu().numpy(), pose.t[0].double().cpu().numpy()], [[0, 0, 0, 1]]]

model = load_model(device="cuda"); aligner = model.aligner
levels = []
_orig = aligner.run_optimization
def spy(**kw):  # same capture pattern as drs_vpt.inference.calibration_record, plus the returned pose
    T, failed = _orig(**kw); levels.append(dict(kw=kw, T=T, failed=bool(failed.any()))); return T, failed
aligner.run_optimization = spy

@torch.inference_mode()
def finest_level_stats(lv):
    """Re-evaluate the finest level's normal equations at its final pose, in fp32/fp64, exactly as run_optimization does."""
    kw = lv["kw"]; f = lambda x: x.float()
    F_ref = torch.nn.functional.normalize(f(kw["F_ref"]), dim=-1)
    Wr, Wq = kw["W_ref_query"]
    res, valid, w_unc, _, J = aligner.cost_fn.residual_jacobian(lv["T"].float(), kw["camera"].float(), f(kw["p3D"]),
                                                                F_ref, f(kw["F_query"]), (f(Wr), f(Wq)))
    if kw.get("mask") is not None: valid &= kw["mask"]
    rho, w_loss, _ = aligner.loss_fn((res ** 2).sum(-1))
    w = w_loss * valid.float() * w_unc
    Wsum, D = w.sum().double(), res.shape[-1]
    Hs = torch.einsum("n,nij,nik->jk", w[0].double(), J[0].double(), J[0].double())  # sum_i w_i J_i^T J_i
    s2 = (w[0].double() * (res[0].double() ** 2).sum(-1)).sum() / (D * Wsum - 6).clamp_min(1)
    Sigma = s2 * torch.linalg.inv(Hs)
    v = valid[0]
    return dict(n_in=int(kw["p3D"].shape[1]), n_valid=int(v.sum()), w_sum=float(Wsum),
                w_mean_valid=float(w[0][v].mean()), wunc_mean_valid=float(w_unc[0][v].mean()),
                wloss_mean_valid=float(w_loss[0][v].mean()), cost=float((rho * w).sum() / Wsum),
                s2=float(s2), Sigma=Sigma.cpu().numpy().tolist(), cond_H=float(torch.linalg.cond(Hs)), failed=lv["failed"])

ids = sorted(int(Path(f).stem) for f in glob.glob(str(drive / "velodyne_points/data/*.bin")))[::a.stride]
if a.limit: ids = ids[:a.limit]
rows, t_start = [], time.time()
ckpt = Path(a.out + ".partial")  # resume after a crash (the GPU is shared; OOM happens)
if ckpt.exists(): rows = json.load(open(ckpt)); print("resuming with", len(rows), "rows")
done = {(r["idx"], r["cond"]) for r in rows}

def one(idx, cond, img, pts_all):
    pts = stress(pts_all, cond, idx); Tp = perturb(idx)
    cloud = pts @ Tp[:3, :3].T + Tp[:3, 3]; cen = cloud.mean(0); cloud = cloud - cen
    T_shift = np.eye(4); T_shift[:3, 3] = -cen
    T_gt = T_c_v @ np.linalg.inv(T_shift @ Tp)  # world (= model input cloud frame) -> cam2
    levels.clear()
    out = localize(model, img, encode_map(model, cloud.astype(np.float32), 0.02), K)
    assert len(levels) == 3, len(levels)
    T_f, T_co = out["T_w2c"].astype(np.float64), out["T_w2c_coarse"].astype(np.float64)
    Tl = [M(l["T"]) for l in levels]
    assert np.allclose(Tl[2], T_f, atol=1e-3), "spy pose != reported final pose"
    r, t = err(T_f, T_gt); rc, tc = err(T_co, T_gt)
    cc = out["raw"]["cloud"]["cloud_conf"].float(); vm = out["raw"]["cloud"]["valid_cloud_mask"]
    cc = cc.reshape(-1)[vm.reshape(-1)] if vm.numel() == cc.numel() else cc.reshape(-1)
    st = finest_level_stats(levels[2])
    return dict(idx=idx, cond=cond, n_pts=len(pts), rre=r, rte=t, rre_coarse=rc, rte_coarse=tc,
                eps=eps_vec(T_f, T_gt).tolist(),
                dis_coarse_fine_m=err(T_co, T_f)[1], dis_coarse_fine_deg=err(T_co, T_f)[0],
                dis_l1_l2_m=err(Tl[1], Tl[2])[1], dis_l1_l2_deg=err(Tl[1], Tl[2])[0],
                cloud_conf_mean=float(cc.mean()), cloud_conf_median=float(cc.median()), **st)

def run_one(*args):  # the GPU is shared with other sessions: wait out OOM instead of losing the run
    for attempt in range(40):
        try: return one(*args)
        except torch.OutOfMemoryError:
            levels.clear(); torch.cuda.empty_cache(); print(f"OOM {args[:2]}, retry {attempt + 1} in 30 s", flush=True); time.sleep(30)
    raise RuntimeError("GPU never freed")

for n, idx in enumerate(ids):
    todo = [c for c in CONDS if (idx, c) not in done]
    if not todo: continue
    img = read_image(drive / "image_02/data" / f"{idx:010d}.png"); pts_all = sweep(idx)
    for cond in todo: rows.append(run_one(idx, cond, img, pts_all))
    if n % 10 == 0:
        json.dump(rows, open(ckpt, "w"))
        print(f"[{n + 1}/{len(ids)}] {time.time() - t_start:.0f}s idx {idx} " +
              " | ".join(f"{x['cond']}: {x['rre']:.2f}deg {x['rte']:.3f}m sig_t {np.sqrt(np.trace(np.array(x['Sigma'])[:3, :3])) * 1e3:.1f}mm"
                         for x in rows[-len(todo):]), flush=True)

def sh(c, cwd):
    try: return subprocess.check_output(c, cwd=cwd, shell=True, text=True).strip()
    except Exception as e: return f"n/a ({e})"
import drs_vpt; repo = Path(drs_vpt.__file__).resolve().parents[1]  # the installed DRS-VPT checkout
prov = dict(argv=sys.argv, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), host=platform.node(),
            python=platform.python_version(), torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
            drs_vpt_commit=sh("git rev-parse HEAD", repo), drs_vpt_dirty=sh("git status --short | wc -l", repo),
            weights_snapshot=sh("ls ~/.cache/huggingface/hub/models--fulkast--drs_vpt/snapshots", repo),
            T_c_v=T_c_v.tolist(), wall_s=time.time() - t_start,
            note="GPU shared with other sessions: timings not meaningful")
json.dump(dict(provenance=prov, rows=rows), open(a.out, "w"), indent=1)
ckpt.unlink(missing_ok=True); print("wrote", a.out, len(rows), "rows")
