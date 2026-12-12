#!/usr/bin/env python3
"""Patch-clustered interval of Libra's paired Lambda ratio with small-sample methods (post hoc, descriptive; nothing is decoded).

Question.  The text's patch-clustered interval, [0.919, 0.989], uses a CR1 cluster-robust SE with 9 d = 3 patches and 4 d = 5 patches and
Welch t degrees of freedom (3.2). CR1 under-covers with so few clusters. This script gives, from the same series-level inputs:
  (a) the CR1 interval, reproduced as a check (it must equal 0.9186, 0.9890);
  (b) CR2 (Bell-McCaffrey) with Satterthwaite degrees of freedom: for the ratio estimator g = sum(d) / sum(e) (weighted least squares of d on e
      with weights 1/e) each cluster's score U_c = sum_{s in c}(d_s - g e_s) is multiplied by (1 - e_c / sum(e))^(-1/2), which is the
      (I - H_cc)^(-1/2) adjustment in closed form; the degrees of freedom are (tr G)^2 / tr(G^2) of the working-model Gram matrix of the
      cluster scores, G_cc' = k_c k_c' (delta_cc' e_c - e_c e_c' / sum(e)) / sum(e)^2. The two distances' degrees of freedom are combined by
      Welch-Satterthwaite, as in the CR1 interval;
  (c) a wild cluster bootstrap-t with Webb six-point weights (+-sqrt(3/2), +-1, +-sqrt(1/2)), unrestricted residuals, B = 20,000,
      studentised by CR2 (and, for comparison, CR1), for Delta = ln(1 + g5) - ln(1 + g3), equal-tailed interval; the Lambda ratio is exp(-Delta);
  (d) the leave-one-patch-out range of the paired ratio at d = 5 (d = 3 kept whole), recomputed.
Inputs (read only): results/reservoir/willow_revision/r3_patch.json, decoders.libra.<rule>.per_series (25 series under rule A: 18 at d = 3,
7 at d = 5; 26 with no exclusion), with eps_a_paired - eps_ml as d and eps_ml as e (series-level inputs of the CR1 interval).
Usage: OMP_NUM_THREADS=1 nice -n 10 python3 -I sub_b12_patch_cluster.py <experimental-root>/ <out.json>

"""
import json
import math
import os
import sys

sys.dont_write_bytecode = True
import numpy as np
from scipy import stats

root, out = sys.argv[1], sys.argv[2]
SEED, B = 20261212, 20000
WEBB = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)])


def load(rule):
    d = json.load(open(root + "results/reservoir/willow_revision/r3_patch.json"))
    ser = d["decoders"]["libra"][rule]["per_series"]
    res = {}
    for dist in (3, 5):
        S = [s for s in ser if s["d"] == dist]
        res[dist] = {"patch": [s["patch"] for s in S], "d": np.array([s["eps_a_paired"] - s["eps_ml"] for s in S]),
                     "e": np.array([s["eps_ml"] for s in S])}
    return res


def cluster_ids(patch):
    u = sorted(set(patch))
    return np.array([u.index(p) for p in patch]), len(u)


def est(d, e, ids, C, how):
    """g, SE (how = 'cr1' or 'cr2'), df (CR2: Satterthwaite; CR1: C - 1)."""
    S = e.sum(); g = d.sum() / S
    r = d - g * e
    U = np.bincount(ids, weights=r, minlength=C)
    ec = np.bincount(ids, weights=e, minlength=C)
    if how == "cr1":
        return g, math.sqrt(C / (C - 1) * np.sum(U ** 2)) / S, C - 1
    k = 1.0 / np.sqrt(1.0 - ec / S)
    se = math.sqrt(np.sum((k * U) ** 2)) / S
    G = (np.outer(k, k) * (np.diag(ec) - np.outer(ec, ec) / S)) / S ** 2
    df = np.trace(G) ** 2 / np.sum(G ** 2)
    return g, se, df


def growth(g3, s3, df3, g5, s5, df5):
    D = math.log1p(g5) - math.log1p(g3)
    a, b = s3 / (1 + g3), s5 / (1 + g5)
    se = math.hypot(a, b)
    df = se ** 4 / (a ** 4 / df3 + b ** 4 / df5)
    t = stats.t.ppf(0.975, df)
    return {"Delta": D, "se": se, "df": df, "t975": t, "lambda_ratio": math.exp(-D),
            "lambda_ratio_ci95": [math.exp(-D - t * se), math.exp(-D + t * se)],
            "p_two_sided_t": 2 * stats.t.sf(abs(D / se), df), "g3": g3, "g3_se": s3, "g3_df": df3, "g5": g5, "g5_se": s5, "g5_df": df5}


def wild(inp, how, rng):
    ids3, C3 = cluster_ids(inp[3]["patch"]); ids5, C5 = cluster_ids(inp[5]["patch"])
    g3, s3, f3 = est(inp[3]["d"], inp[3]["e"], ids3, C3, how)
    g5, s5, f5 = est(inp[5]["d"], inp[5]["e"], ids5, C5, how)
    D0 = math.log1p(g5) - math.log1p(g3)
    se0 = math.hypot(s3 / (1 + g3), s5 / (1 + g5))
    tt = np.empty(B); Ds = np.empty(B)
    for i in range(B):
        D, a2 = [], []
        for dist, ids, C, g in ((3, ids3, C3, g3), (5, ids5, C5, g5)):
            e = inp[dist]["e"]; d = inp[dist]["d"]
            w = WEBB[rng.integers(0, 6, size=C)][ids]
            ds = g * e + w * (d - g * e)
            gs, ss, _ = est(ds, e, ids, C, how)
            D.append(math.log1p(gs)); a2.append((ss / (1 + gs)) ** 2)
        Ds[i] = D[1] - D[0]
        tt[i] = (Ds[i] - D0) / math.sqrt(a2[0] + a2[1])
    lo, hi = np.quantile(tt, [0.025, 0.975])
    sym = np.quantile(np.abs(tt), 0.95)
    return {"studentised_by": how, "B": B, "seed": SEED, "Delta": D0, "se": se0,
            "t_q025_q975": [float(lo), float(hi)], "Delta_ci95_equal_tailed": [D0 - hi * se0, D0 - lo * se0],
            "lambda_ratio_ci95_equal_tailed": [math.exp(-(D0 - lo * se0)), math.exp(-(D0 - hi * se0))],
            "abs_t_q95": float(sym), "lambda_ratio_ci95_symmetric": [math.exp(-D0 - sym * se0), math.exp(-D0 + sym * se0)],
            "Delta_percentile_ci95_unstudentised": [float(x) for x in np.quantile(Ds, [0.025, 0.975])],
            "distinct_sign_patterns_d5": 6 ** C5, "distinct_sign_patterns_d3": 6 ** C3}


def lopo(inp):
    ids5, C5 = cluster_ids(inp[5]["patch"]); ids3, C3 = cluster_ids(inp[3]["patch"])
    g3 = inp[3]["d"].sum() / inp[3]["e"].sum()
    rows = []
    pats = sorted(set(inp[5]["patch"]))
    for p in pats:
        m = np.array([q != p for q in inp[5]["patch"]])
        g5 = inp[5]["d"][m].sum() / inp[5]["e"][m].sum()
        rows.append({"left_out": p, "series5": int(m.sum()), "g5": g5, "lambda_ratio": (1 + g3) / (1 + g5), "Delta": math.log1p(g5) - math.log1p(g3)})
    rr = [r["lambda_ratio"] for r in rows]
    return {"rows": rows, "lambda_ratio_range": [min(rr), max(rr)], "Delta_range": [min(r["Delta"] for r in rows), max(r["Delta"] for r in rows)]}


def main():
    rng = np.random.default_rng(SEED)
    res = {"label": "post hoc, descriptive; series-level inputs of the CR1 interval; small-sample patch-clustered intervals of the paired Lambda ratio",
           "source": "results/reservoir/willow_revision/r3_patch.json decoders.libra.<rule>.per_series", "rules": {}}
    for rule in ("ruleA", "no_exclusion"):
        inp = load(rule)
        ids3, C3 = cluster_ids(inp[3]["patch"]); ids5, C5 = cluster_ids(inp[5]["patch"])
        R = {"clusters": {"d3": C3, "d5": C5}, "series": {"d3": len(inp[3]["d"]), "d5": len(inp[5]["d"])}}
        for how in ("cr1", "cr2"):
            g3, s3, f3 = est(inp[3]["d"], inp[3]["e"], ids3, C3, how)
            g5, s5, f5 = est(inp[5]["d"], inp[5]["e"], ids5, C5, how)
            R[how] = growth(g3, s3, f3, g5, s5, f5)
            R[how]["g5_ci95_t"] = [g5 - stats.t.ppf(0.975, f5) * s5, g5 + stats.t.ppf(0.975, f5) * s5]
        R["wild_webb_studentised_cr2"] = wild(inp, "cr2", rng)
        R["wild_webb_studentised_cr1"] = wild(inp, "cr1", rng)
        R["leave_one_patch_out_d5"] = lopo(inp)
        res["rules"][rule] = R
    json.dump(res, open(out, "w"), indent=1, default=float)
    for rule, R in res["rules"].items():
        print(rule, R["clusters"], R["series"])
        for k in ("cr1", "cr2"):
            x = R[k]
            print("  %s ratio %.4f [%.4f, %.4f] df %.2f  se_D %.4f  g5 se %.4f df5 %.2f  p %.4f" % (
                k, x["lambda_ratio"], *x["lambda_ratio_ci95"], x["df"], x["se"], x["g5_se"], x["g5_df"], x["p_two_sided_t"]))
        for k in ("wild_webb_studentised_cr2", "wild_webb_studentised_cr1"):
            x = R[k]
            print("  %s ratio eq-tailed [%.4f, %.4f] symmetric [%.4f, %.4f]  t q [%.2f, %.2f]" % (
                k, *x["lambda_ratio_ci95_equal_tailed"], *x["lambda_ratio_ci95_symmetric"], *x["t_q025_q975"]))
        L = R["leave_one_patch_out_d5"]
        print("  LOPO ratio range %.4f-%.4f" % tuple(L["lambda_ratio_range"]))


main()
