#!/usr/bin/env python3
"""Summaries of the independent boundary-MPS contraction's posterior draws (post hoc, descriptive; nothing is decoded).

Reads the draws stored by sub_d1_posterior.py (a patched copy of rev_d1_analyze.py that changes only the number of draws, the prior's
parameter and the storing of the draws; at 2,000 draws and Beta(1/2, 1/2) it reproduces results/decoder/willow/revision/d1_mps/extension/
analysis/d1_results.json exactly) and gives, for rule A (and, in the json, for no exclusion), rates per cell and pooled:
  B4  corrected g5 (with shot noise), the correction (corrected g5 without shot noise minus the paper's +6.66%), the paired growth
      Delta = ln(1 + g5) - ln(1 + g3) at g3's estimate, and the count gap, each as a central 95% and 97.5% interval (2.5/97.5 and 1.25/98.75
      percentiles) and the median, from 100,000 draws under Beta(1/2, 1/2) and under Beta(1, 1); the Monte Carlo SE of every interval end
      (20 batches of 5,000 draws; SE = SD of the batch quantiles / sqrt(20)); the check of the 2,000-draw values against the 100,000-draw
      ones in units of the 2,000-draw MC SE (= the 100,000-draw SE x sqrt(50)); the posterior probability that the correction is <= 0.
  B2  Libra's paired Lambda ratio (1 + g3) / (1 + g5) = exp(-Delta), median and 95% interval, in two ways:
        (i)  g3 held at its estimate: the draws' posterior uncertainty in the flip rates and the shot noise of the corrected g5 (its entry-7
             SE with Birge factors, drawn as in the original script), nothing else;
        (ii) the same plus g3's sampling uncertainty, by simulation: g3* ~ Normal(g3, SE) with entry 7's SE (0.2310 points), independent of
             the draws (one g3* per draw; seed 20261212); a second row uses the patch-clustered SE with t(8) (0.2372 points; the series are
             not shared with d = 5's, but the patches overlap, so independence is an assumption).
      Neither includes uncertainty in which decoder-ML reference was used at d = 3 (exact), the choice of rule A, or the dependence of
      flip rates on the round count beyond the per-cell reading.
Inputs (read only): results/scout/submission/d1_rerun/draws*.npz; g3 = 0.016633203, SE 0.00230992 (results/scout/revision/willow_v2d3_derived.json
g3_W5), patch-clustered SE 0.00237246, df 8 (results/reservoir/willow_revision/r3_patch.json decoders.libra.ruleA.patch_cluster.g3).
Usage: OMP_NUM_THREADS=1 nice -n 10 python3 -I sub_b2_b4_summary.py <experimental-root>/ <out.json>
"""
import json
import math
import os
import sys

sys.dont_write_bytecode = True
import numpy as np
from scipy import stats

root, out = sys.argv[1], sys.argv[2]
D = root + "results/scout/submission/d1_rerun/"
G3, SE3, SE3P, DF3P = 0.016633203045079446, 0.002309920727419999, 0.0023724589889840618, 8
SEED = 20261212
LEVELS = (("95%", 2.5, 97.5), ("97.5%", 1.25, 98.75))
NB = 20


def qs(x, p):
    return np.nanquantile(x, np.array(p) / 100.0)


def interval_block(x):
    """Median and the two central intervals, with MC SEs of every quantile (batch means)."""
    x = np.asarray(x, float)
    ok = np.isfinite(x); x = x[ok]
    n = (len(x) // NB) * NB
    B = x[:n].reshape(NB, -1)
    res = {"n_draws": int(len(x)), "n_nonfinite": int((~ok).sum())}
    for name, p in (("q1.25", 1.25), ("q2.5", 2.5), ("q50", 50), ("q97.5", 97.5), ("q98.75", 98.75)):
        v = float(np.quantile(x, p / 100)); bq = np.quantile(B, p / 100, axis=1)
        res[name] = v; res[name + "_mcse"] = float(np.std(bq, ddof=1) / math.sqrt(NB))
    return res


def main():
    res = {"label": "post hoc, descriptive", "g3": G3, "g3_se_entry7": SE3, "g3_se_patch_cluster": SE3P, "runs": {}}
    z = {k: np.load(D + k + ".npz") for k in ("draws100000_a0.5", "draws100000_a1.0", "draws2000_a0.5")}
    rng = np.random.default_rng(SEED)
    for rule in ("A", "none"):
        for lvl in ("cells", "pooled"):
            for key, zz in z.items():
                tag = "%s|%s|%s" % (rule, lvl, key)
                paper = float(zz["%s|%s|paper_g5" % (rule, lvl)][0])
                dgn = zz["%s|%s|g5_noise" % (rule, lvl)]; dg = zz["%s|%s|g5" % (rule, lvl)]; cg = zz["%s|%s|count_gap" % (rule, lvl)]
                dl = np.log1p(dgn) - math.log1p(G3)
                lam1 = np.exp(-dl)
                g3s = G3 + SE3 * rng.standard_normal(len(dgn))
                lam2 = (1 + g3s) / (1 + dgn)
                g3p = G3 + SE3P * rng.standard_t(DF3P, size=len(dgn))
                lam3 = (1 + g3p) / (1 + dgn)
                blocks = {"g5_with_shot_noise": dgn, "correction": dg - paper, "g5_correction_only": dg, "Delta_g3_fixed": dl,
                          "lambda_ratio_g3_fixed": lam1, "lambda_ratio_g3_entry7": lam2, "lambda_ratio_g3_patch_t": lam3,
                          "Delta_g3_entry7": np.log1p(dgn) - np.log1p(g3s), "count_gap_errors": cg}
                R = {"paper_g5": paper, "P_correction_le_0": float(np.mean((dg - paper) <= 0)),
                     "P_g5_noise_le_g3_upper2.12": float(np.mean(dgn <= 0.021160564477965223)), "P_g5_noise_le_0": float(np.mean(dgn <= 0)),
                     "P_Delta_g3_fixed_le_0": float(np.mean(dl <= 0)), "P_Delta_g3_entry7_le_0": float(np.mean(blocks["Delta_g3_entry7"] <= 0)),
                     "P_lambda_g3_fixed_ge_1": float(np.mean(lam1 >= 1)), "P_lambda_g3_entry7_ge_1": float(np.mean(lam2 >= 1))}
                for name, v in blocks.items():
                    R[name] = interval_block(v)
                res["runs"][tag] = R
    # headline printout and the 2,000-draw reproduction check
    def line(tag, name, lo="q2.5", hi="q97.5", f=100, nd=2):
        b = res["runs"][tag][name]
        return "%.*f [%.*f, %.*f] (MCSE %.*f, %.*f)" % (nd, f * b["q50"], nd, f * b[lo], nd, f * b[hi], nd, f * b[lo + "_mcse"], nd, f * b[hi + "_mcse"])
    chk = {}
    for rule in ("A", "none"):
        for lvl in ("cells", "pooled"):
            big = res["runs"]["%s|%s|draws100000_a0.5" % (rule, lvl)]; small = res["runs"]["%s|%s|draws2000_a0.5" % (rule, lvl)]
            for name in ("g5_with_shot_noise", "correction", "Delta_g3_fixed", "count_gap_errors"):
                for q in ("q2.5", "q50", "q97.5"):
                    se2000 = big[name][q + "_mcse"] * math.sqrt(100000 / 2000)
                    chk["%s|%s|%s|%s" % (rule, lvl, name, q)] = {"q2000": small[name][q], "q100000": big[name][q], "z_in_2000draw_mcse": (small[name][q] - big[name][q]) / se2000}
    res["reproduction_2000_vs_100000"] = chk
    res["reproduction_max_abs_z"] = float(max(abs(v["z_in_2000draw_mcse"]) for v in chk.values()))
    json.dump(res, open(out, "w"), indent=1, default=float)
    for rule in ("A",):
        for lvl in ("cells", "pooled"):
            for pr in ("a0.5", "a1.0"):
                tag = "%s|%s|draws100000_%s" % (rule, lvl, pr)
                print(tag)
                for name, f in (("g5_with_shot_noise", 100), ("correction", 100), ("Delta_g3_fixed", 1), ("lambda_ratio_g3_fixed", 1), ("lambda_ratio_g3_entry7", 1), ("lambda_ratio_g3_patch_t", 1), ("count_gap_errors", 1)):
                    nd = 3 if f == 1 else 2
                    if name == "count_gap_errors": nd = 0
                    print("  %-24s 95%%: %s | 97.5%%: %s" % (name, line(tag, name, f=f, nd=nd), line(tag, name, "q1.25", "q98.75", f=f, nd=nd)))
                r = res["runs"][tag]
                print("  P(corr<=0) %.4f  P(Delta<=0|g3 fixed) %.4f  P(Delta<=0|g3 sim) %.4f" % (r["P_correction_le_0"], r["P_Delta_g3_fixed_le_0"], r["P_Delta_g3_entry7_le_0"]))
    print("reproduction: max |z| over %d quantiles = %.2f" % (len(chk), res["reproduction_max_abs_z"]))


main()
