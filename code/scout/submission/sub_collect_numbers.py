"""Collects the submission's new numbers into results/scout/submission/new_numbers.json and new_numbers.md (rows for the ledger).
Reads only the json outputs of sub_b2_b4_summary.py, sub_b12_patch_cluster.py, sub_c4_p1_series_cluster.py, sub_c9_libra_vs_dmech.py and the
figure files' md5s. Usage: python3 -I sub_collect_numbers.py <experimental-root>/
"""
import hashlib, json, math, os, sys
root = sys.argv[1]; Rr = root + "results/scout/submission/"; F = root + "manuscript/willow/submission/figs/"
S = "code/scout/submission/"
b4 = json.load(open(Rr + "b2_b4_posterior_summary.json")); b12 = json.load(open(Rr + "b12_patch_cluster.json"))
c4 = json.load(open(Rr + "c4_p1_series_cluster.json")); c9 = json.load(open(Rr + "c9_libra_vs_dmech.json"))
rows = []
def add(id, q, val, unit, incl, src, script, status="post hoc, descriptive"):
    rows.append(dict(id=id, quantity=q, value=val, unit=unit, includes=incl, source=src, script=script, status=status))
def iv(b, a="q2.5", c="q97.5", f=1, nd=3): return "%.*f [%.*f, %.*f]" % (nd, f * b["q50"], nd, f * b[a], nd, f * b[c])
def mc(b, a="q2.5", c="q97.5", f=1, nd=3): return "%.*f, %.*f" % (nd, f * b[a + "_mcse"], nd, f * b[c + "_mcse"])
D = "results/scout/submission/b2_b4_posterior_summary.json"
for lvl, ln in (("cells", "rates per cell (primary)"), ("pooled", "rates pooled over round counts")):
    for pr, pn in (("a0.5", "Beta(1/2, 1/2)"), ("a1.0", "Beta(1, 1)")):
        r = b4["runs"]["A|%s|draws100000_%s" % (lvl, pr)]
        tag = "%s, %s, 1e5 draws" % (ln, pn)
        for nm, key, f, u, nd in (("corrected g5 with shot noise", "g5_with_shot_noise", 100, "%", 2), ("correction (g5 without shot noise minus 6.66)", "correction", 100, "percentage points", 2),
                                  ("Delta at g3's estimate", "Delta_g3_fixed", 1, "", 4), ("count gap", "count_gap_errors", 1, "errors", 0)):
            b = r[key]
            add("B4.%s.%s.%s" % (lvl, pr, key), "%s, %s: median [95%% interval]; 97.5%% interval; MC SE of the 95%% ends" % (nm, tag),
                "%s ; 97.5%%: [%.*f, %.*f] ; MCSE 95%%: %s" % (iv(b, f=f, nd=nd), nd, f * b["q1.25"], nd, f * b["q98.75"], mc(b, f=f, nd=nd)), u,
                "posterior of the flip rates (Beta, per cell and side) and, for g5 and Delta and the count gap, the shot noise of the d = 5 fit; census part fixed; rule A; g3 fixed at its estimate for Delta",
                D + " runs.A|%s|draws100000_%s.%s" % (lvl, pr, key), S + "sub_d1_posterior.py, sub_b2_b4_summary.py")
        add("B4.%s.%s.P_corr_le_0" % (lvl, pr), "posterior probability that the correction is <= 0 (%s)" % tag, "%.4f" % r["P_correction_le_0"], "", "as above", D, S + "sub_b2_b4_summary.py")
add("B4.reproduction", "2,000-draw values of the text against 1e5 draws: largest |z| over 48 quantiles, z in the 2,000-draw MC SE", "%.2f" % b4["reproduction_max_abs_z"], "",
    "g5, correction, Delta and count gap at 2.5/50/97.5%, rules A and none, both levels; z>2 only for rule A per-cell count gap (median 2.32, upper end 2.13)", D + " reproduction_2000_vs_100000", S + "sub_b2_b4_summary.py")
add("B4.copy_check", "the patched copy at 2,000 draws and Beta(1/2, 1/2) reproduces d1_results.json's four posterior blocks exactly", "identical", "", "rules A and none, cells and pooled",
    "results/scout/submission/d1_rerun/draws2000_a0.5/d1_results.json vs results/decoder/willow/revision/d1_mps/extension/analysis/d1_results.json", S + "sub_d1_posterior.py")
for pr, pn in (("a0.5", "Beta(1/2, 1/2)"), ("a1.0", "Beta(1, 1)")):
    r = b4["runs"]["A|cells|draws100000_%s" % pr]
    for key, nm in (("lambda_ratio_g3_fixed", "(i) g3 held at its estimate"), ("lambda_ratio_g3_entry7", "(ii) g3 simulated, entry 7's SE 0.231 points, independent"), ("lambda_ratio_g3_patch_t", "(ii') g3 simulated, patch-clustered SE 0.237 points with t(8)")):
        b = r[key]
        add("B2.cells.%s.%s" % (pr, key), "Libra paired Lambda ratio (1+g3)/(1+g5) = exp(-Delta), %s, per-cell contraction posterior, %s: median [95%% interval]" % (nm, pn),
            "%s ; P(ratio >= 1) = %.4f" % (iv(b), r["P_lambda_g3_fixed_ge_1" if "fixed" in key else "P_lambda_g3_entry7_ge_1"]), "ratio",
            "flip-rate posterior + shot noise of g5" + ("" if "fixed" in key else " + g3's sampling uncertainty"), D + " runs.A|cells|draws100000_%s.%s" % (pr, key), S + "sub_b2_b4_summary.py")
r = b4["runs"]["A|pooled|draws100000_a0.5"]
add("B2.pooled.fixed", "Libra paired Lambda ratio, g3 at its estimate, pooled contraction posterior, Beta(1/2, 1/2): median [95% interval]", iv(r["lambda_ratio_g3_fixed"]), "ratio", "as above, rates pooled", D, S + "sub_b2_b4_summary.py")
add("B2.referee_check", "referee's 0.91-1.005 from Table 4's Delta (-0.005, 0.096) with g3 at 1.66%: exact transform (1.0166/1.1187, 1.0166/1.0114)", "0.9087 to 1.0052", "ratio", "the text's 2,000-draw interval, transformed; confirmed", "d1_labels.json labels.A|cells.corrected_g5_ci95_with_shot_noise", S + "sub_fig1_gaps.py (printout)")
for k, nm in (("cr1", "CR1 (reproduces the text)"), ("cr2", "CR2 (Bell-McCaffrey) with Satterthwaite df")):
    x = b12["rules"]["ruleA"][k]
    add("B12.%s" % k, "patch-clustered Lambda ratio, rule A, %s: ratio [95%% interval]; df; Delta SE; p" % nm, "%.4f [%.4f, %.4f]; df %.2f; SE %.4f; p %.4f" % (x["lambda_ratio"], *x["lambda_ratio_ci95"], x["df"], x["se"], x["p_two_sided_t"]), "ratio",
        "9 d=3 and 4 d=5 patches as clusters; series-level d and eps", "results/scout/submission/b12_patch_cluster.json rules.ruleA.%s" % k, S + "sub_b12_patch_cluster.py")
for k, nm in (("wild_webb_studentised_cr2", "CR2-studentised"), ("wild_webb_studentised_cr1", "CR1-studentised")):
    x = b12["rules"]["ruleA"][k]
    add("B12.%s" % k, "wild cluster bootstrap-t, Webb six-point weights, B = 20,000, %s, rule A: Lambda ratio equal-tailed 95%%" % nm, "[%.4f, %.4f]; |t| q95 %.2f" % (*x["lambda_ratio_ci95_equal_tailed"], x["abs_t_q95"]), "ratio",
        "unrestricted residuals; 6^4 = 1,296 distinct sign patterns at d = 5", "results/scout/submission/b12_patch_cluster.json rules.ruleA.%s" % k, S + "sub_b12_patch_cluster.py")
l = b12["rules"]["ruleA"]["leave_one_patch_out_d5"]
add("B12.lopo", "leave-one-patch-out range of the paired ratio, rule A (recomputed; text 0.947-0.963)", "%.4f to %.4f" % tuple(l["lambda_ratio_range"]), "ratio", "g3 whole, d = 5 without one patch", "b12_patch_cluster.json rules.ruleA.leave_one_patch_out_d5", S + "sub_b12_patch_cluster.py")
x = b12["rules"]["no_exclusion"]
add("B12.noexcl", "no exclusion: CR1 / CR2 / wild(CR2) ratio intervals", "[%.4f, %.4f] / [%.4f, %.4f] / [%.4f, %.4f]" % (*x["cr1"]["lambda_ratio_ci95"], *x["cr2"]["lambda_ratio_ci95"], *x["wild_webb_studentised_cr2"]["lambda_ratio_ci95_equal_tailed"]), "ratio", "8 d = 5 series", "b12_patch_cluster.json rules.no_exclusion", S + "sub_b12_patch_cluster.py")
f = c4["fixed_effect"]; a = c4["series_cluster_cr1"]; b = c4["series_cluster_cr2"]; re = c4["random_effects"]
add("C4.fixed", "P1 fixed-effect g3 and p (rebuilt; equals the stored value)", "%.3f%%, SE %.3f points, p = %.2e" % (100 * f["g"], 100 * f["se"], f["p_two_sided_normal"]), "", "entry 7's SE", "results/scout/submission/c4_p1_series_cluster.json fixed_effect", S + "sub_c4_p1_series_cluster.py")
add("C4.cr1", "P1 g3 clustered by series (CR1, t on 17 df)", "SE %.3f points; t = %.2f; p = %.1e; CI [%.2f, %.2f]%%" % (100 * a["se"], a["t"], a["p_two_sided"], 100 * a["ci95"][0], 100 * a["ci95"][1]), "", "18 series as clusters, 13 round counts each", "c4_p1_series_cluster.json series_cluster_cr1", S + "sub_c4_p1_series_cluster.py")
add("C4.cr2", "P1 g3 clustered by series (CR2, Satterthwaite df)", "SE %.3f points; df %.1f; p = %.1e; CI [%.2f, %.2f]%%" % (100 * b["se"], b["df"], b["p_two_sided"], 100 * b["ci95"][0], 100 * b["ci95"][1]), "", "as above", "c4_p1_series_cluster.json series_cluster_cr2", S + "sub_c4_p1_series_cluster.py")
add("C4.re", "P1 random effects over series (DerSimonian-Laird, HKSJ t on 17 df)", "mu %.2f%% [%.2f, %.2f]; p(HKSJ) = %.1e; p(normal, DL) = %.1e; tau %.2f points; I2 %.0f%%; Q = %.1f on 17 df" % (100 * re["mu_re"], 100 * re["ci95_hksj_t"][0], 100 * re["ci95_hksj_t"][1], re["p_two_sided_hksj_t"], re["p_two_sided_normal"], 100 * re["tau"], 100 * re["I2"], re["Q"]), "",
    "relative gaps rel_s with entry-7 variances; NOTE Q = 86.5 here against the text's 92 (different variance weights; the text's Q is scout's on [PG3])", "c4_p1_series_cluster.json random_effects", S + "sub_c4_p1_series_cluster.py")
for k, nm in (("libra_vs_mlDm", "Libra against ML(D-hat_mech)"), ("libra_vs_mlRL", "Libra against ML(RL)"), ("mlRL_vs_mlDm", "ML(RL) against ML(D-hat_mech)")):
    v = c9["count_ratio"][k]; p = c9["per_cycle"][k]
    add("C9.%s" % k, "%s at d = 3, held-out halves, 54 leaves of rounds {10, 30, 50}: count excess [95%% CI]; per-cycle gap (entry 7 SE)" % nm,
        "%+.2f%% [%+.2f, %+.2f] (%d vs %d errors); per cycle %+.2f%% +- %.2f (cluster +- %.2f; %d of 18 series > 0)" % (100 * v["rel"], 100 * v["ci95"][0], 100 * v["ci95"][1], v["errors_A"], v["errors_B"], 100 * p["g"], 100 * p["se_entry7"], 100 * p["se_cluster"], p["series_above_zero"]), "",
        "1.35e6 held-out shots; D-hat_mech fitted on the other half of each leaf (within-dataset)", "results/scout/submission/c9_libra_vs_dmech.json count_ratio, per_cycle", S + "sub_c9_libra_vs_dmech.py")
figs = {}
for n in ("fig1_gaps", "fig2_forest_d5", "fig3_calibration", "fig4_calibration_vs_accuracy", "figS4_lambda_d3d5", "figS5_decomposition", "figS1_r10", "figS2_syndrome_ll", "figS3_eps_d3"):
    for e in ("pdf", "png"):
        p = F + n + "." + e
        if os.path.exists(p): figs[n + "." + e] = hashlib.md5(open(p, "rb").read()).hexdigest()
json.dump({"rows": rows, "figures_md5": figs}, open(Rr + "new_numbers.json", "w"), indent=1)
L = ["# New numbers for the submission (post hoc, descriptive)", "", "Made by `%ssub_collect_numbers.py` from the stored outputs named in each row. Rows will become ledger rows. Statistics use scipy 1.18.1; figures 1-4, S4 and S5 are drawn with `%ssub_plotlib.py` (reportlab), S1-S3 with matplotlib 3.11.2. Figs. 1 and 2 use the 1e5-draw contraction intervals (per cell g5 6.36 [0.95, 11.83]%%)." % (S, S), "",
     "| id | quantity | value | unit | what it includes | source (file, key) | script | status |", "|---|---|---|---|---|---|---|---|"]
for r in rows:
    L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (r["id"], r["quantity"], r["value"], r["unit"] or "—", r["includes"], r["source"], r["script"], r["status"]))
L += ["", "## Figures (md5)", ""] + ["- `%s`: %s" % (k, v) for k, v in figs.items()]
open(Rr + "new_numbers.md", "w").write("\n".join(L) + "\n")
print(len(rows), "rows;", len(figs), "figure files")
