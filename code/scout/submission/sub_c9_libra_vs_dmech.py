"""Libra against ML(D-hat_mech) at d = 3 on the held-out halves (post hoc, descriptive; no decoding). Answers the referee's request for
Libra's d = 3 gap to ML under the best refitted prior found.
Adapted from code/scout/willow_libra_vs_mlD.py (same estimators; D-hat is replaced by D-hat_mech, the template-level label fit with ridge
lambda = 4, whose held-out decisions are stored in results/decoder/willow/round2/mech/.../mech_data.npz key Dm_pred, test_idx, obs_test).
On the 54 leaves of Libra's rounds {10, 30, 50} (9 patches x 2 bases x 3; 18 series), 25,000 held-out shots per leaf:
  1. checks: obs[test_idx] = obs_test, Dm_pred = (Dm_llr > 0), the ML(D-hat_mech) error count equals eval_mech.json's;
  2. count ratios pooled over leaves (Libra / ML(D-hat_mech), Libra / ML(RL), ML(RL) / ML(D-hat_mech)), with a stratified delta-method SE;
  3. per-cycle paired gaps (the paired estimator of PP section 4 with entry 7's SE, Birge factors) pooled over the 18 series, as g = mean(delta) / mean(eps_ref).
Inputs (read only): results/decoder/willow/decode/ (Libra's and ML(RL)'s per-shot outputs) and results/decoder/willow/round2/mech/.
Usage: OMP_NUM_THREADS=1 nice -n 10 python3 -I sub_c9_libra_vs_dmech.py <experimental-root>/ <out.json>

"""
import json, math, os, sys
sys.dont_write_bytecode = True
import numpy as np
from scipy import stats

root, out = sys.argv[1], sys.argv[2]
DEC = root + "results/decoder/willow/decode/google_105Q_surface_code_d3_d5_d7/"
MECH = root + "results/decoder/willow/round2/mech/google_105Q_surface_code_d3_d5_d7/"
P3 = ["q10_7", "q2_7", "q4_5", "q4_9", "q6_11", "q6_3", "q6_7", "q8_5", "q8_9"]
ROUNDS = [10, 30, 50]
Z95 = stats.norm.ppf(0.975)
PAIRS = [("libra", "mlDm"), ("libra", "mlRL"), ("mlRL", "mlDm")]


def load_leaf(patch, basis, r):
    base = "%sd3_at_%s/%s/r%02d/" % (DEC, patch, basis, r)
    fb = "%sd3_at_%s/%s/r%02d/" % (MECH, patch, basis, r)
    sh = np.load(base + "rl/shots.npz", allow_pickle=False); ml = np.load(base + "rl/ml_exact.npz", allow_pickle=False)
    dd = np.load(fb + "mech_data.npz", allow_pickle=False); ev = json.load(open(fb + "eval_mech.json"))
    names = list(sh["shipped_names"]); li = [i for i, s in enumerate(names) if "libra_decoder_with_rl_optimized_prior" in s]
    assert len(li) == 1
    obs = sh["obs"].astype(np.uint8); pm = ml["pred"][:, 0].astype(np.uint8); pl = sh["shipped"][li[0]].astype(np.uint8)
    t = dd["test_idx"].astype(np.int64); ot = dd["obs_test"].astype(np.uint8); pd = dd["Dm_pred"].astype(np.uint8)
    w = {"libra": pl[t] != ot, "mlRL": pm[t] != ot, "mlDm": pd != ot}
    c = ev["cells_RL_vs_Dm"]; a, b = w["mlRL"], w["mlDm"]
    checks = {"obs_test_matches": bool(np.array_equal(obs[t], ot)), "Dm_pred_is_sign_of_llr": bool(np.array_equal(pd, (dd["Dm_llr"] > 0).astype(np.uint8))),
              "errors_Dm_match": int(b.sum()) == int(ev["errors"]["Dm"]), "errors_RL_match": int(a.sum()) == int(ev["errors"]["RL"]),
              "cells_match": int((a & ~b).sum()) == c["n10"] and int((~a & b).sum()) == c["n01"] and int((a & b).sum()) == c["n11"],
              "converged": bool(ev["converged"]["Dm"]), "n_test": int(t.size) == int(ev["n_test"])}
    return {"patch": patch, "basis": basis, "r": r, "n": int(t.size), "w": w, "checks": checks}


def count_ratio(leaves, A, B):
    sx = sum(int(L["w"][A].sum()) for L in leaves); sy = sum(int(L["w"][B].sum()) for L in leaves); R = sx / sy; ss = 0.0
    for L in leaves:
        u = L["w"][A].astype(float) - R * L["w"][B].astype(float); ss += float(np.sum((u - u.mean()) ** 2))
    se = math.sqrt(ss) / sy
    return {"errors_A": sx, "errors_B": sy, "rel": R - 1, "se": se, "ci95": [R - 1 - Z95 * se, R - 1 + Z95 * se], "z": (R - 1) / se, "leaves": len(leaves),
            "shots": sum(L["n"] for L in leaves)}


def wls(x, y, var):
    x, y, w = np.asarray(x, float), np.asarray(y, float), 1.0 / np.asarray(var, float)
    X = np.column_stack([np.ones_like(x), x]); M = np.linalg.inv(X.T @ (w[:, None] * X)); coef = M @ (X.T @ (w * y)); a = (M @ (X * w[:, None]).T)[1]
    dof = len(x) - 2; chi2 = float(np.sum(w * (y - X @ coef) ** 2))
    return coef[1], a, math.sqrt(M[1, 1]), (math.sqrt(max(1.0, chi2 / dof)) if dof > 0 else 1.0)


def series_fit(L, A, B):
    r = np.array([x["r"] for x in L], float); n = np.array([x["n"] for x in L], float)
    EA = np.array([x["w"][A].sum() for x in L]) / n; EB = np.array([x["w"][B].sum() for x in L]) / n
    p11 = np.array([(x["w"][A] & x["w"][B]).sum() for x in L]) / n
    yA, yB = np.log(1 - 2 * EA), np.log(1 - 2 * EB); gA, gB = -2 / (1 - 2 * EA), -2 / (1 - 2 * EB)
    VA, VB, C = EA * (1 - EA) / n, EB * (1 - EB) / n, (p11 - EA * EB) / n
    var_yB = gB ** 2 * VB; var_z = gA ** 2 * VA + gB ** 2 * VB - 2 * gA * gB * C; cov_z_yB = gA * gB * C - gB ** 2 * VB
    bB, c, se_bB, BB = wls(r, yB, var_yB); beta, a, se_beta, Bz = wls(r, yA - yB, var_z)
    V_bB, V_beta = (se_bB * BB) ** 2, (se_beta * Bz) ** 2; C_bb = float(np.sum(a * c * cov_z_yB)) * BB * Bz
    eB, eA = (1 - math.exp(bB)) / 2, (1 - math.exp(bB + beta)) / 2
    Jd = np.array([(math.exp(bB) - math.exp(bB + beta)) / 2, -math.exp(bB + beta) / 2]); Je = np.array([-math.exp(bB) / 2, 0.0])
    S = np.array([[V_bB, C_bb], [C_bb, V_beta]])
    return {"eps_ref": eB, "eps_A": eA, "delta": eA - eB, "var_delta": float(Jd @ S @ Jd), "var_eps_ref": float(Je @ S @ Je), "cov_delta_eps": float(Jd @ S @ Je), "rel": (eA - eB) / eB}


def pooled(fits):
    S = len(fits); D = np.mean([f["delta"] for f in fits]); E = np.mean([f["eps_ref"] for f in fits]); g = D / E
    vD = sum(f["var_delta"] for f in fits) / S ** 2; vE = sum(f["var_eps_ref"] for f in fits) / S ** 2; cDE = sum(f["cov_delta_eps"] for f in fits) / S ** 2
    se = math.sqrt(vD - 2 * g * cDE + g * g * vE) / E
    u = np.array([f["delta"] - g * f["eps_ref"] for f in fits]); se_cl = math.sqrt(S / (S - 1) * np.sum(u ** 2)) / (S * E); t = stats.t.ppf(0.975, S - 1)
    rel = np.array([f["rel"] for f in fits])
    return {"g": g, "se_entry7": se, "ci95_entry7": [g - Z95 * se, g + Z95 * se], "se_cluster": se_cl, "ci95_cluster_t": [g - t * se_cl, g + t * se_cl],
            "series": S, "series_above_zero": int(np.sum(rel > 0)), "series_rel_median": float(np.median(rel))}


leaves = [load_leaf(p, b, r) for p in P3 for b in ("X", "Z") for r in ROUNDS]
bad = [(L["patch"], L["basis"], L["r"], k) for L in leaves for k, v in L["checks"].items() if not v]
res = {"label": "post hoc, descriptive; no decoding", "leaves": len(leaves), "series": 18, "rounds": ROUNDS, "check_failures": bad, "count_ratio": {}, "per_cycle": {}}
for A, B in PAIRS:
    k = "%s_vs_%s" % (A, B)
    res["count_ratio"][k] = count_ratio(leaves, A, B)
    res["per_cycle"][k] = pooled([series_fit([L for L in leaves if L["patch"] == p and L["basis"] == b], A, B) for p in P3 for b in ("X", "Z")])
json.dump(res, open(out, "w"), indent=1, default=float)
print("check failures:", bad)
for k, v in res["count_ratio"].items():
    print("count", k, "%+.3f%% [%.3f, %.3f] A %d B %d" % (100 * v["rel"], 100 * v["ci95"][0], 100 * v["ci95"][1], v["errors_A"], v["errors_B"]))
for k, v in res["per_cycle"].items():
    print("per-cycle", k, "%+.3f%% +- %.3f (entry 7) +- %.3f (cluster); series>0 %d/18" % (100 * v["g"], 100 * v["se_entry7"], 100 * v["se_cluster"], v["series_above_zero"]))
