#!/usr/bin/env python3
"""willow_reproduce.py -- the reproducibility entry point of the Willow paper (the submitted version; draft 9.3 with --draft).

Run it from the workspace root, the folder that holds code/, results/, notes/, board/ and manuscript/ (the deposit's root
has the same layout; its reproduce.py sets the thread variables and calls this file):

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
        nice -n 10 python3 -I -B code/scout/willow_reproduce.py [--out reproduce_out/] [--skip L1,L2,...]
        [--draft DIR] [--texts DIR] [--ledger FILE] [--table-map "ID=Table N.;..."] [--profile submission|draft93]

Defaults: --draft manuscript/willow/submission/ (the folder of the submitted version: its figs/, its numbers.md and, in
--texts, its manuscript.md and supplement.md); --texts is the folder that holds the two assembled texts (default: <draft>/final/ if it
holds them, else --draft; an earlier check build: manuscript/willow/submission/build_check/); --ledger is <draft>/numbers.md.
--draft manuscript/willow/v2.0_draft/ runs draft 9.3 exactly as before (profile draft93, chosen from the folder's name or
with --profile).

It runs no decoder. From the stored result files alone it re-derives what the text reports, in four layers:

  L1  re-runs scout's eight derivation scripts (code/scout/willow_*.py) on the stored result files and compares
      each new output, key by key, with the stored output in results/scout/ (floats to a relative 1e-9; the keys
      'made' and 'seconds' and the spelling of input paths are ignored). Profile submission: also the submission's
      analysis scripts (code/scout/submission/sub_*.py): the boundary-MPS contraction's posterior at 2,000 and 100,000 draws
      (sub_d1_posterior.py, three runs: its json, report and every stored draw), the summaries of the draws, the patch
      clustering, P1's series clustering and Libra against ML under D-hat_mech (the b2_b4, b12, c4 and c9 scripts) and
      the collection of the new numbers (sub_collect_numbers.py, run on a copy of the paths so that it writes under --out);
      they draw random numbers from fixed seeds, so every comparison is as exact as the existing ones. The L1 outputs are
      the inputs of the later scripts and of L3 and L4.
  L2  profile draft93: redraws Figs. 1, 2 and S1 with scout's figure scripts (Fig. 2 from the L1 output) and Figs. 3, 4, S2
      and S3 with decoder's figures() (code/decoder/analyze_willow.py, imported read-only) from the stored analysis, and
      compares each with the draft's PNG pixel by pixel and byte by byte (the shared folder's caBX chunk removed).
      Profile submission: redraws Figs. 1-4 and S1-S5 with code/scout/submission/sub_fig*.py from the stored result files
      and compares each PNG with <draft>/figs pixel by pixel (decoded pixels, as above) and each PDF through its
      rendered page (pypdfium2, 150 dpi); the PDFs carry creation times, so their md5 is only recorded.
  L3  regenerates the numbers of the main text's tables and of the supplement's tables: every number in a table cell must
      equal, at the precision printed, a value under the result-file keys that the row's specification names. Profile
      draft93: Tables 2-5 and S7, S8, S20-S22 and S24. Profile submission: Tables 2-4 (draft 9.3's Tables 3, 5 and 2, with
      the floor column and the posterior rows) and, until the SI editor's renumbering, the supplement's tables as they
      are in the texts; --table-map renames a specification's table when the numbers change (and says where draft 9.3's
      Table 4, which moves to the SI, now is; until then it is reported as PENDING).
  L4  checks every number of the ledger (numbers.md) against the file and key that its row cites, in the L1
      outputs (scout's derived files) or in the stored result files (decoder's and reservoir's).

Output, one line per number, then a summary:
  PASS        the number equals a regenerated or stored value at its printed precision (L3: under the row's keys;
              L4: 'key' at the cited key, 'file' elsewhere in a cited file, 'text' in a cited report or note,
              '|x|' up to sign, '1-x' as one minus a cited value, 'computed' as a sum, difference or ratio of
              cited values that the script registers by row: DERIVED for L4, the COMPUTED, RATIO, CI95 and MINMAX
              specifications for L3)
  NEAR        within one unit of the last printed digit but not equal by rounding (to review)
  FAIL        L1/L2: an output differs; L3: no value under the row's keys gives the number
  UNRESOLVED  L4: no cited value gives the number (a derivation the entry point does not redo, or an error)
  NOT COVERED L4: a reported, assumed or rule value, or a row whose sources are not result files
Small integers (below 100, without decimals: counts of series, round counts, levels) are context, counted but not
checked, as are dates, times, section numbers, md5 fragments and identifiers.
INPUT lines compare the md5 of each data file named in the ledger's key tables with the md5 the ledger lists
(PASS or DIFFERS; notes and boards change by design and are not held to theirs).

Writes into --out: the regenerated files, reproduce_report.json, reproduce_log.txt and reproduce_inputs.md (every
input file read under the root, with its size and md5; code files listed separately). MANIFEST lines say, for each
script the entry point ran, whether its record of the files it read is complete (FAIL: an open that the audit hook
could not record, so the manifest may miss a file). Exit status 1 if L1, L2, L3 or MANIFEST has a FAIL, else 0.
Needs Python 3.10+, numpy, scipy, matplotlib and Pillow (made with 3.13, numpy 2.5.3, scipy
1.18.1, matplotlib 3.11.2, Pillow 12.3.0; figures are byte-identical only with the same matplotlib and fonts).
Scout, 2026-10-13; post hoc tooling, no new analysis. Draft 9 (2026-10-24): D1's analysis files ([D1R], [D1L],
[D1B] and their reports) and Tables S20 and S21 added; the supplement's Tables S20 and S22 of draft 8.1 are now
S22 and S24; the audit hooks no longer call os.getcwd() on each open, and the MANIFEST check is new. Draft 9.1
(2026-10-24): decoder's D1-8 projection ([DPJ], [DPJM]) added; L3 checks Table 4's pooled median and Table S20's
posterior medians; L4 registers the arithmetic of ledger rows V97, V98 and V100-V102. Draft 9.1, corrected
(9.1b): decoder's D1-8c to D1-8f ([DPD], [DPDM], [DPR], [DPRM]) and scout's compute record ([SCPU], [SCPUM])
added; L4 registers the arithmetic of rows V107-V109 and of S11's new total (V93, V94). Draft 9.2
(2026-10-24): decoder's D1-9, the one-off extension of D1 ([D1XR], [D1XL], [D1XM], [D1XS], [D1XD]), added; L3
checks Table 4's and Table S20's rows for D1 u D1-9 beside D1's; L4 registers the arithmetic of rows V110-V119.
Draft 9.3 (2026-10-24): scout's compute record to draft 9.3's completion ([SCPU2], [SCPU2M]) added; L3 tries
the ends of Table S20's correction intervals in points before the other values of their keys (FIXED), and L4
V117's (DERIVED_FIRST), where the plain match had met the upper end 0.0374 for the lower end's +0.04 points;
L4 registers the arithmetic of rows V120-V122, and a computed-value key no longer applies to a row whose id
continues its digits (V12's values are not V120's).
Submission (2026-12-12): default draft folder, ledger and texts are the submission's; L1 adds the submission's analysis scripts
(code/scout/submission/sub_*.py) and L2 its figures (Figs. 1-4, S1-S5; PDFs by rendered page); L3 checks the submission's
Tables 2-4 and takes a table-number mapping (--table-map, --texts); L4 reads the submission's ledger (draft 9.3's rows unchanged,
and section 27's rows for the new numbers); footnote marks c and h after a number are ignored; draft 9.3 runs with --draft.
Submission, final texts (2026-12-12): the default texts are <draft>/final/ (manuscript.md, supplement.md); L3's supplement
specifications carry the submission's table numbers (S6, S7, S20, S21, S23, S25 for draft 9.3's S7, S8, S21, S20, S22, S24; S8
for draft 9.3's main-text Table 4) and a new one for Table S22 (the 10^5-draw posterior); L2 names the figures by their numbers in
the submitted version; L4 registers the sums of Q11 (M20's items, with Q10's 9.65).
"""
import argparse
import csv
import fnmatch
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import time

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

# The absolute root the scripts were first run from; a script that names it is run with it replaced by "./".
ORIGINAL_ROOT = "/mnt/project-files/tensor-networks/deep-dives/experimental/"
W = "results/decoder/willow/"
DRAFT = "manuscript/willow/submission/"
DRAFT_93 = "manuscript/willow/v2.0_draft/"
THIS = os.path.abspath(__file__)

# ------------------------------------------------------------------------------------------------ child mode

def _absolute(p, cwd0):
    """The absolute path of p, from the working directory the process started in (the scripts do not change it).
    os.path.abspath calls os.getcwd() on every open, and on the shared folder that call can fail for a while: in the
    first run on draft 9 the record of the V2D3 rerun stopped partway, most likely so, and the manifest missed 269
    of its files. A failure to record is now kept in the record, and the parent reports it as a manifest FAIL."""
    return os.path.normpath(p if os.path.isabs(p) else os.path.join(cwd0, p))


def _child_record_hook(rec):
    cwd0 = os.getcwd()

    def hook(event, args):
        try:
            if event == "open":
                path, mode, flags = args
                if isinstance(path, int) or path is None:
                    return
                p = os.fsdecode(path)
                if isinstance(mode, str):
                    w = any(c in mode for c in "wax+")
                else:
                    w = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)) if isinstance(flags, int) else False
                rec["write" if w else "read"].add(_absolute(p, cwd0))
            elif event in ("os.listdir", "os.scandir"):
                p = args[0] if args else "."
                if isinstance(p, (str, bytes, os.PathLike)):
                    rec["listdir"].add(_absolute(os.fsdecode(p), cwd0))
        except Exception as e:  # recorded, so that the parent can report an incomplete record
            try:
                rec["errors"].add("%s %r: %r" % (event, args[0] if args else None, e))
            except Exception:
                pass
    return hook


def child_main(argv):
    """--child RECORD SCRIPT ARGS... | --child-decoder-figs RECORD ANALYSIS_JSON REPORTED_JSON OUTDIR"""
    mode, record = argv[0], argv[1]
    rec = {"read": set(), "write": set(), "listdir": set(), "errors": set()}
    sys.addaudithook(_child_record_hook(rec))

    def dump():
        with open(record, "w") as f:
            json.dump({k: sorted(v) for k, v in rec.items()}, f, indent=0)

    import atexit
    atexit.register(dump)
    if mode == "--child":
        script, args = argv[2], argv[3:]
        src = open(script, encoding="utf-8").read()
        if ORIGINAL_ROOT in src:
            src = src.replace(ORIGINAL_ROOT, "./")
        sys.argv = [script] + list(args)
        sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
        g = {"__name__": "__main__", "__file__": script, "__builtins__": __builtins__}
        exec(compile(src, script, "exec"), g)
    else:
        import importlib.util
        fa, rep, outdir = argv[2], argv[3], argv[4]
        os.makedirs(outdir, exist_ok=True)
        spec = importlib.util.spec_from_file_location("analyze_willow_ro", "code/decoder/analyze_willow.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        made = mod.figures(json.load(open(fa)), outdir, json.load(open(rep)))
        print("decoder figures:", made)


# ------------------------------------------------------------------------------------------------ utilities

LOG = []


def say(line=""):
    print(line, flush=True)
    LOG.append(line)


def md5_file(p, cache={}):
    if p not in cache:
        h = hashlib.md5()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        cache[p] = h.hexdigest()
    return cache[p]


def png_core(raw):
    """PNG bytes without caBX (C2PA) chunks, which the shared folder adds to stored PNGs."""
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        return raw
    out, i = [raw[:8]], 8
    while i < len(raw):
        n = struct.unpack(">I", raw[i:i + 4])[0]
        if raw[i + 4:i + 8] != b"caBX":
            out.append(raw[i:i + 12 + n])
        i += 12 + n
    return b"".join(out)


def relpath(p, root):
    a = os.path.abspath(p)
    return os.path.relpath(a, root) if a.startswith(root.rstrip("/") + "/") else a


def norm_str(s):
    if ORIGINAL_ROOT in s:
        s = s.replace(ORIGINAL_ROOT, "")
    while s.startswith("./"):
        s = s[2:]
    return s


IGNORE_KEYS = {"made", "seconds"}


def deep_compare(a, b, path="", diffs=None, stats=None, ignore=()):
    """Compare two JSON trees; floats to rel 1e-9 / abs 1e-12; strings with input paths normalised."""
    if diffs is None:
        diffs, stats = [], {"numbers": 0, "max_rel": 0.0}
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in IGNORE_KEYS or k in ignore:
                continue
            if k not in a or k not in b:
                diffs.append("%s.%s: key only in %s" % (path, k, "stored" if k in a else "regenerated"))
                continue
            deep_compare(a[k], b[k], path + "." + str(k), diffs, stats, ignore)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append("%s: list length %d against %d" % (path, len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            deep_compare(x, y, "%s[%d]" % (path, i), diffs, stats, ignore)
    elif isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            diffs.append("%s: %r against %r" % (path, a, b))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        stats["numbers"] += 1
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
            return diffs, stats
        if a != b:
            d = abs(a - b)
            rel = d / max(abs(a), abs(b))
            stats["max_rel"] = max(stats["max_rel"], rel)
            if not (rel <= 1e-9 or d <= 1e-12):
                diffs.append("%s: %r against %r" % (path, a, b))
    elif isinstance(a, str) and isinstance(b, str):
        if norm_str(a) != norm_str(b):
            diffs.append("%s: %r against %r" % (path, a[:80], b[:80]))
    elif a != b:
        diffs.append("%s: %r against %r" % (path, str(a)[:80], str(b)[:80]))
    return diffs, stats


# ------------------------------------------------------------------------------------------------ numbers in text

SUPMAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
NUM_RE = re.compile(r"(?P<sign>[+−-])?(?P<int>\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?P<frac>\.\d+)?"
                    r"(?:\((?P<se>\d+)\))?(?:[eE](?P<epow>[+−-]?\d+))?"
                    r"(?P<exp>\s?×\s?10(?P<pow>[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))?")
STRIP_RES = [re.compile(p) for p in (
    r"\bSecs?\.\s?\d[\d.]*(?:(?:,|\sand|\s?–)\s?\d[\d.]*)*",                      # "Sec. 4.2", "Secs. 4.4, 5.1"
    r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?Z?)?",              # dates
    r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s?[–-]\s?\d{1,2}:\d{2}(?::\d{2})?)?\s?Z?",  # times
    r"\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{6,32}\b…?",          # md5 fragments
    r"arXiv:\S+", r"\b\d{4}\.\d{4,5}(?:v\d+)?\b",                         # arXiv ids
    r"§\s?[\dA-Z][\w.]*(?:\s?[–-]\s?§?[\d.]+)?",                          # sections
    r"¶\s?\d+(?:\s?[–-]\s?¶?\d+)?",
    r"\blines?\s\d+(?:\s?[–-]\s?\d+)?(?:(?:,|\sand)\s\d+(?:\s?[–-]\s?\d+)?)*",
    r"\b20[12]\d\b(?![,.]\d)",                                             # years
    r"\[\d+(?:,\s?\d+)*\]",                                                # citations [1], [9]
)]
CONTEXT_BEFORE = re.compile(r"(?:\b[rdχBkτ]\s?(?:=|≤|≥|<|>|∈)\s?|\{\s?|\bk_max\s?=\s?)$")


class Tok:
    __slots__ = ("text", "value", "half", "kind", "pos")

    def __init__(self, text, value, half, kind, pos):
        self.text, self.value, self.half, self.kind, self.pos = text, value, half, kind, pos

    def __repr__(self):
        return "Tok(%s=%r±%g,%s)" % (self.text, self.value, self.half, self.kind)


def tokens(text):
    """Numbers in a text cell: Tok with kind 'num', 'se' (the SE of a(b) notation) or 'context'."""
    t = re.sub("[ᵖᵗˡʷᵃᶜʰⁿ‡†]", " ", text.replace("\\|", "|"))
    for r in STRIP_RES:
        t = r.sub(lambda m: " " * len(m.group(0)), t)
    out = []
    for m in NUM_RE.finditer(t):
        s, e = m.start("int"), m.end()
        before = t[s - 1] if s > 0 else " "
        sign = m.group("sign")
        if sign and m.start() > 0 and (t[m.start() - 1].isalnum() or t[m.start() - 1] in ")]_"):
            sign = None  # a binary minus or hyphen, not a sign
        after = t[e] if e < len(t) else " "
        after2 = t[e + 1] if e + 1 < len(t) else " "
        if before.isalnum() or before in "_.§¶" or (before == "-" and s > 1 and t[s - 2].isalnum()):
            continue
        if after.isalnum() or after == "_" or (after == "." and after2.isdigit()) or after in "⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹":
            continue
        ip, fr = m.group("int").replace(",", ""), m.group("frac") or ""
        k = len(fr) - 1 if fr else 0
        mant = float(ip + fr)
        p10 = 0
        if m.group("pow"):
            p10 = int(m.group("pow").translate(SUPMAP))
        elif m.group("epow"):
            p10 = int(m.group("epow").replace("−", "-"))
        neg = sign in ("-", "−")
        val = (-mant if neg else mant) * 10.0 ** p10
        half = 0.5 * 10.0 ** (-k) * 10.0 ** p10
        is_int = not fr and not m.group("pow") and not m.group("epow") and not m.group("se")
        kind = "num"
        if is_int and mant < 100:
            kind = "context"
        elif CONTEXT_BEFORE.search(t[max(0, m.start() - 8):m.start()]):
            kind = "context"
        out.append(Tok(m.group(0).strip(), val, half, kind, m.start()))
        if m.group("se"):
            se = int(m.group("se")) * 10.0 ** (-k) * 10.0 ** p10
            out.append(Tok("(" + m.group("se") + ")", se, half, "se", m.start()))
    return out


# ------------------------------------------------------------------------------------------------ sources

KEYMAP = {
    # decoder (folder results/decoder/willow/)
    "FR": [W + "final_round1/final_round1.json"], "FRM": [W + "final_round1/final_round1.md"],
    "FPR": [W + "final_round1/analysis/prereg_results.json"], "FRR": [W + "final_round1/analysis/report.md"],
    "FA": [W + "final_round1/analysis/analysis.json"], "FCL": [W + "final_round1/analysis/calibration_leaves.csv"],
    "K2T": [W + "supplementary/k2_extra_rung/k2_tally.json"],
    "NB": [W + "supplementary/nonband_check/summary.json", W + "supplementary/nonband_check/analysis/nonband_results.json",
           W + "supplementary/nonband_check/analysis/nonband_results.md"],
    "PRF": [W + "analysis/prereg_results.json"], "RF": [W + "analysis/report.md"], "AJF": [W + "analysis/analysis.json"],
    "CLF": [W + "analysis/calibration_leaves.csv"], "GC": [W + "pr3_planning/d5_gap_check.json"],
    "D7N": [W + "pr3_planning/d7_numbers.json"], "PW": [W + "pr3_planning/pr3_power.json"],
    "K2S": [W + "supplementary/k2_extra_rung/summary.json", W + "supplementary/k2_extra_rung/k2_runner.log"],
    "PIL": [W + "pr3/pilot/pilot.json"], "PT": [W + "pr3/main/pr3_tally.json"],
    "LT": [W + "pr3/leaf_table/pr3_leaf_table.json", W + "pr3/leaf_table/pr3_leaf_table.md"],
    "PRA": ["code/decoder/pr3/pr3_analyze.py"], "QS": [W + "queue_state.json"],
    "SEC": [W + "supplementary/p1_se_covariance.json"], "P3F": [W + "supplementary/p3_heldout_fitted.json"],
    "AM3": [W + "analysis_m3/prereg_results.json"], "AM3r": [W + "analysis_m3/report.md"],
    "AM3j": [W + "analysis_m3/analysis.json"], "AM4": [W + "analysis_m4/prereg_results.json"],
    "AM4r": [W + "analysis_m4/report.md"], "AM4j": [W + "analysis_m4/analysis.json"],
    "PG3": [W + "analysis_m3/paired_gaps.csv"], "CL3": [W + "analysis_m3/calibration_leaves.csv"],
    "F1": [W + "round2/f1_analysis.json"], "EX": [W + "round2/explore_analysis.json"],
    "VM0": [W + "round2/validation/sim_mech_V0.json"], "VM2": [W + "round2/validation/sim_mech_V2.json"],
    "R10": [W + "pr3/r10_posthoc/analysis/r10_results.json"], "R10M": [W + "pr3/r10_posthoc/analysis/r10_results.md"],
    "LT10": [W + "pr3/r10_posthoc/leaf_table/pr3_leaf_table_with_r10.json",
             W + "pr3/r10_posthoc/leaf_table/pr3_leaf_table_with_r10.md"],
    "D2": [W + "revision/d2_worstcase/d2_worstcase.json"],
    "D3R13": [W + "revision/d3_facts/d3_r13_census.json"], "D3D7": [W + "revision/d3_facts/d3_d7r13_census.json"],
    "D3F": [W + "revision/d3_facts/d3_facts.json", W + "revision/d3_facts/d3_facts.md"], "REP": ["code/decoder/willow_reported.json"],
    "A1R2": [W + "revision/a1r2/a1r2_results.json"], "A1R2X": [W + "revision/a1r2/a1r2x_results.json"],
    # D1 (draft 9): the independent contraction's analysis, labels and counts by round count
    "D1R": [W + "revision/d1_mps/analysis/d1_results.json"], "D1L": [W + "revision/d1_mps/analysis/d1_labels.json"],
    "D1B": [W + "revision/d1_mps/analysis/d1_byround.json"], "D1RM": [W + "revision/d1_mps/analysis/d1_results.md"],
    "D1BM": [W + "revision/d1_mps/analysis/d1_byround.md"],
    # D1-8 (draft 9.1): the post hoc projection of the sample that would make D1's primary reading decisive
    "DPJ": [W + "revision/d1_mps/projection/d1_projection.json"],
    "DPJM": [W + "revision/d1_mps/projection/d1_projection.md"],
    # D1-8c to D1-8f (draft 9.1b): designs that narrow D1's primary interval, without and with the one-disagreement test
    "DPD": [W + "revision/d1_mps/projection/d1_design.json"],
    "DPDM": [W + "revision/d1_mps/projection/d1_design.md"],
    "DPR": [W + "revision/d1_mps/projection/d1_design_robust.json"],
    "DPRM": [W + "revision/d1_mps/projection/d1_design_robust.md"],
    # D1-9 (draft 9.2): the one-off extension of D1; its analysis and labels cover D1 u D1-9
    "D1XR": [W + "revision/d1_mps/extension/analysis/d1_results.json"],
    "D1XL": [W + "revision/d1_mps/extension/analysis/d1_labels.json"],
    "D1XM": [W + "revision/d1_mps/extension/analysis/d1_results.md"],
    "D1XS": [W + "revision/d1_mps/extension/selection/sample.json"],
    "D1XD": [W + "revision/d1_mps/extension/selection/design.json"],
    # reservoir
    "GTF": ["results/reservoir/willow_gapmech/final_k2/gap_table.json", "results/reservoir/willow_gapmech/final_k2/gap_series.csv"],
    "EAF": ["results/reservoir/willow_gapmech/final_k2/exact_analysis.json"],
    "SAB": ["results/reservoir/willow_sim/sim_analysis_AB.json"], "BR": ["results/reservoir/willow_sim/beta_real.json"],
    "D5": ["results/reservoir/willow_d5check/d5_check.json"], "CD5": ["results/reservoir/willow_d5check/compare_d5.json"],
    "BX": ["results/reservoir/willow_d5check/band_extrap.json"], "GT": ["results/reservoir/willow_gapmech/gap_table.json"],
    "EA": ["results/reservoir/willow_gapmech/exact_analysis.json"], "ES1": ["results/reservoir/willow_gapmech/exact_stage1.json"],
    "ES2": ["results/reservoir/willow_gapmech/exact_stage2.json"], "SA": ["results/reservoir/willow_sim/sim_analysis_A.json"],
    "R2M": ["results/reservoir/willow_r2check/r2m_check.json", "results/reservoir/willow_r2check/r2m_leaves.csv",
            "results/reservoir/willow_r2check/r2m_redecode.json", "results/reservoir/willow_r2check/r2m_localmax.json"],
    "RC": ["results/reservoir/willow_r2check/r2_check.json"], "RT": ["results/reservoir/willow_r2check/r2_temper.json"],
    "RBs": ["results/reservoir/willow_r2check/r2_basis.json"], "RZ": ["results/reservoir/willow_r2check/r2_zx.json"],
    "MJ": ["results/reservoir/willow_mech/mech.json"], "EB": ["results/reservoir/willow_mech/events_by_r.csv"],
    "SJ": ["results/reservoir/willow_mech/scaled.json"], "PJ": ["results/reservoir/willow_mech/pairs.json"],
    "HJ": ["results/reservoir/willow_mech/hot_q8_5_Z_r030.json"], "TW": ["results/reservoir/willow_mech/twin.json"],
    "R3": ["results/reservoir/willow_revision/r3_patch.json"], "R5": ["results/reservoir/willow_revision/r5_worstcase.json"],
    "R1C": ["results/reservoir/willow_revision/r1_phase1/r1_certificate.json"],
    "R1P": ["results/reservoir/willow_revision/r1_phase1/r1_posthoc.json"],
    "R2A": ["results/reservoir/willow_revision/r12_final/r2_analysis.json"],
    "R12C": ["results/reservoir/willow_revision/r12_final/r1_certificate.json"],
    "R4A": ["results/reservoir/willow_revision/r4/r4_analysis.json"],
    # scout: regenerated in L1
    "K2F": ["results/scout/willow_k2_summary.json"], "SDF": ["results/scout/willow_derived_final.json"],
    "GRF": ["results/scout/willow_growth_re_final.json"], "OBF": ["results/scout/willow_outside_band_share_final.json"],
    "TMP": ["results/scout/willow_tm_posthoc.json"], "LD": ["results/scout/willow_libra_vs_mlD.json"],
    "CR1": ["results/scout/willow_compute_round1.json"], "V2D3": ["results/scout/revision/willow_v2d3_derived.json"],
    # scout: the submission's analyses (post hoc, descriptive), regenerated in L1 under the submission profile
    "SB4": ["results/scout/submission/b2_b4_posterior_summary.json"],
    "SB12": ["results/scout/submission/b12_patch_cluster.json"],
    "SC4": ["results/scout/submission/c4_p1_series_cluster.json"],
    "SC9": ["results/scout/submission/c9_libra_vs_dmech.json"],
    "SNN": ["results/scout/submission/new_numbers.json", "results/scout/submission/new_numbers.md"],
    # scout: records of earlier states (stored, not regenerated)
    "SD": ["results/scout/willow_derived_d3d5.json"], "GR": ["results/scout/willow_growth_re.json"],
    "OB": ["results/scout/willow_outside_band_share.json"],
    # scout: its compute since 22:54Z on 23 October (draft 9.1b; S11)
    "SCPU": ["results/scout/revision/compute/scout_cpu.json"], "SCPUM": ["results/scout/revision/compute/scout_cpu.md"],
    # scout: its compute from 13:45Z on 24 October to draft 9.3's completion (draft 9.3; S11)
    "SCPU2": ["results/scout/revision/compute/scout_cpu_d93.json"],
    "SCPU2M": ["results/scout/revision/compute/scout_cpu_d93.md"],
    # texts: notes, boards, plans
    "PP": ["notes/decoder/willow_prereg.md"], "PR2": ["notes/decoder/willow_prereg_r2.md"],
    "PR3": ["notes/decoder/willow_prereg_r3.md"], "plan": ["notes/decoder/willow_final_analysis_plan.md"],
    "GD": ["notes/reservoir/gapmech_design.md"], "SDG": ["notes/reservoir/sim_design.md"],
    "A1A": ["notes/decoder/willow_a1_assessment.md"], "FEAS": ["notes/decoder/feasibility.md"],
    "DB": ["board/decoder.md"], "MB": ["board/main.md"], "RB": ["board/reservoir.md"],
}
# names of the revision's analyses, which are also ledger row ids; in a source cell they name the analysis
ANALYSIS_NAMES = {"R1", "R2", "R3", "R4", "R5", "D1", "D2", "D3", "D4", "A1", "B9", "B10", "B11"}
LITERATURE = re.compile(r"^(?:S1|W-?n|W\d+t?|W\d+[a-z]?)$")
TEXT_EXT = (".md", ".txt", ".log", ".py")

# L1: scout's derivation scripts, each with its arguments ({OUT} is the output file) and its stored output
REGEN = [
    ("K2F", "code/scout/willow_k2_summary.py", ["./", "{OUT}"]),
    ("SDF", "code/scout/willow_derived_final.py", ["./", "{OUT}"]),
    ("GRF", "code/scout/willow_growth_re.py", ["./", "{OUT}"]),
    ("OBF", "code/scout/willow_outside_band_share.py", ["./", "{OUT}"]),
    ("TMP", "code/scout/willow_tm_posthoc.py", ["results/reservoir/willow_r2check/r2m_leaves.csv", "{OUT}"]),
    ("CR1", "code/scout/willow_compute_round1.py", ["{OUT}"]),
    ("LD", "code/scout/willow_libra_vs_mlD.py", ["./", "{OUT}"]),
    ("V2D3", "code/scout/willow_v2d3_derived.py", ["./", "{OUT}"]),
]
# L1, submission profile: the submission's analysis scripts (code/scout/submission/). {R} is the regenerated folder,
# {OUT} the job's main output. 'root' says what the script is given as <experimental-root>: "./" (the stored files) or a
# folder of links to the L1 outputs (the later scripts read the earlier ones' outputs, and sub_collect_numbers.py writes
# next to what it reads), made under --out. 'compare' lists (kind, stored file, regenerated file) triples, kind json|npz|md.
SUBD = "code/scout/submission/"
SUBR = "results/scout/submission/"
D1ARGS = ["--res", "results/decoder/willow", "--sel", "results/decoder/willow/revision/d1_mps/extension/selection",
          "--runs", "results/decoder/willow/revision/d1_mps/extension/runs",
          "--final-r1", "results/decoder/willow/final_round1/final_round1.json",
          "--check", "results/decoder/willow/supplementary/nonband_check"]
SUB_D1 = [("D1A", "draws2000_a0.5", 2000, "0.5"), ("D1B", "draws100000_a0.5", 100000, "0.5"),
          ("D1C", "draws100000_a1.0", 100000, "1.0")]
SUB_SCRIPTS = [
    ("B12", "sub_b12_patch_cluster.py", "b12_patch_cluster.json"),
    ("C4", "sub_c4_p1_series_cluster.py", "c4_p1_series_cluster.json"),
    ("C9", "sub_c9_libra_vs_dmech.py", "c9_libra_vs_dmech.json"),
]
# L2, submission profile: (script, arguments, files it writes into {FIGS}); each file is compared with <draft>/figs
SUB_FIGS = [
    ("sub_fig1_gaps.py", ["./", "{FIGS}/fig1_gaps"], ["fig1_gaps"]),
    ("sub_fig2_forest_d5.py", ["./", "{FIGS}/fig2_forest_d5"], ["fig2_forest_d5"]),
    ("sub_fig3_calibration.py", ["./", "{FIGS}/fig3_calibration"], ["fig3_calibration"]),
    ("sub_fig4_s4_s5.py", ["./", "{FIGS}/"], ["fig4_calibration_vs_accuracy", "figS4_lambda_d3d5", "figS5_decomposition"]),
    ("sub_figS1_S2_S3.py", ["./", "{FIGS}/"], ["figS1_r10", "figS2_syndrome_ll", "figS3_eps_d3"]),
]

# L2: figures (draft file, how it is drawn, the regenerated file)
FIGS = [
    ("fig1_gaps_d3d5.png", "code/scout/fig_willow_gaps.py", ["./", "{FIGS}/fig_willow_gaps_d3d5"], "fig_willow_gaps_d3d5.png"),
    ("figS1_r10.png", "code/scout/fig_willow_gaps.py", ["./", "{FIGS}/fig_willow_gaps_r10only", "--r10only"],
     "fig_willow_gaps_r10only.png"),
    ("fig2_lambda_d3d5.png", "code/scout/fig_willow_lambda_d3d5_matched.py",
     ["./", "{V2D3}", "{FIGS}/fig_willow_lambda_d3d5_matched"], "fig_willow_lambda_d3d5_matched.png"),
]
DECODER_FIGS = [("fig3_calibration.png", "fig_willow_calibration.png"),
                ("fig4_decomposition.png", "fig_willow_decomposition.png"),
                ("figS2_syndrome_ll.png", "fig_willow_syndrome_ll.png"), ("figS3_eps_d3.png", "fig_willow_eps_d3.png")]


class Sources:
    """Loads result files (JSON trees, CSV rows, text numbers) once; scout's keys come from the L1 outputs."""

    def __init__(self, root, regen_dir=None, profile="draft93"):
        self.root, self.regen = root, {}
        self.cache, self.leaf_cache, self.missing = {}, {}, set()
        if regen_dir:
            for key in [r[0] for r in REGEN] + (["SB4", "SB12", "SC4", "SC9", "SNN"] if profile == "submission" else []):
                p = os.path.join(regen_dir, os.path.basename(KEYMAP[key][0]))
                if os.path.exists(p):
                    self.regen[KEYMAP[key][0]] = p

    def path(self, rel):
        return self.regen.get(rel, rel)

    def kind(self, rel):
        return "text" if rel.endswith(TEXT_EXT) else ("csv" if rel.endswith(".csv") else "json")

    def load(self, rel):
        if rel in self.cache:
            return self.cache[rel]
        p = self.path(rel)
        obj = None
        try:
            k = self.kind(rel)
            if k == "json":
                obj = json.load(open(p))
            elif k == "csv":
                obj = {"rows": [dict(r) for r in csv.DictReader(open(p, newline=""))]}
            else:
                obj = open(p, encoding="utf-8", errors="replace").read()
        except (OSError, ValueError):
            self.missing.add(rel)
        self.cache[rel] = obj
        return obj

    def leaves(self, rel, obj=None, prefix=()):
        """(paths, values) of every number in obj (default: the whole file); CSV cells are parsed as numbers."""
        import numpy as np
        ck = (rel, prefix) if obj is None else None
        if ck and ck in self.leaf_cache:
            return self.leaf_cache[ck]
        if obj is None:
            obj = self.load(rel)
        paths, vals = [], []

        def walk(o, p):
            if isinstance(o, dict):
                for k, v in o.items():
                    walk(v, p + (k,))
            elif isinstance(o, list):
                for i, v in enumerate(o):
                    walk(v, p + (i,))
            elif isinstance(o, bool) or o is None:
                return
            elif isinstance(o, (int, float)):
                if not (isinstance(o, float) and (math.isnan(o) or math.isinf(o))):
                    paths.append(p)
                    vals.append(float(o))
            elif isinstance(o, str) and self.kind(rel) == "csv":
                try:
                    v = float(o)
                    if not (math.isnan(v) or math.isinf(v)):
                        paths.append(p)
                        vals.append(v)
                except ValueError:
                    pass

        if isinstance(obj, str):
            for tk in tokens(obj):
                paths.append(("text@%d" % tk.pos,))
                vals.append(tk.value)
        elif obj is not None:
            walk(obj, prefix)
        res = (paths, np.array(vals, dtype=float))
        if ck:
            self.leaf_cache[ck] = res
        return res


def fmt_path(p):
    return ".".join(str(x) for x in p)


def resolve(node, segs, path=()):
    """Every (path, subtree) that segs reach from node. A segment is a key, '*', a glob, ('ALT', [...]) or an index;
    a key that is missing is retried joined with the following segments (keys that contain dots)."""
    if not segs:
        return [(path, node)]
    s, rest = segs[0], segs[1:]
    out = []
    if isinstance(node, dict):
        if isinstance(s, tuple):
            for a in s[1]:
                if a in node:
                    out += resolve(node[a], rest, path + (a,))
            return out
        if s == "*":
            for k, v in node.items():
                out += resolve(v, rest, path + (k,))
            return out
        if s in node:
            return resolve(node[s], rest, path + (s,))
        for n in range(1, len(rest) + 1):
            if not all(isinstance(r, str) for r in rest[:n]):
                break
            j = ".".join([s] + list(rest[:n]))
            if j in node:
                return resolve(node[j], rest[n:], path + (j,))
        if any(c in s for c in "*?"):
            for k, v in node.items():
                if fnmatch.fnmatchcase(str(k), s):
                    out += resolve(v, rest, path + (k,))
        return out
    if isinstance(node, list):
        if s == "*":
            for i, v in enumerate(node):
                out += resolve(v, rest, path + (i,))
        elif isinstance(s, str) and s.isdigit() and int(s) < len(node):
            out = resolve(node[int(s)], rest, path + (int(s),))
        return out
    return []


def item_segments(item):
    """'decisions.d5_rules.A.g5' -> segments; quoted keys are atomic; {a,b} alternatives; <x> and [] are '*'."""
    segs, cur, i = [], "", 0
    item = item.replace("\\|", "|").replace("`", "")
    while i < len(item):
        ch = item[i]
        if ch in "\"“”":
            j = i + 1
            while j < len(item) and item[j] not in "\"“”":
                j += 1
            if cur:
                segs.append(cur)
                cur = ""
            q = item[i + 1:j].strip()
            if q.startswith("…"):
                q = "*" + q[1:].strip()
            elif q.endswith("…"):
                q = q[:-1].strip() + "*"
            segs.append(q)
            i = j + 1
            continue
        if ch == "{":
            j = item.find("}", i)
            j = len(item) if j < 0 else j
            if cur:
                segs.append(cur)
                cur = ""
            segs.append(("ALT", [a.strip().strip('"') for a in item[i + 1:j].split(",") if a.strip()]))
            i = j + 1
            continue
        if ch == "<":
            j = item.find(">", i)
            j = len(item) if j < 0 else j
            cur += "*"
            i = j + 1
            continue
        if ch == "[":
            j = item.find("]", i)
            j = len(item) if j < 0 else j
            if cur:
                segs.append(cur)
                cur = ""
            inner = item[i + 1:j].strip().strip('"')
            segs.append(inner if inner else "*")
            i = j + 1
            continue
        if ch in ". \t":
            if cur:
                segs.append(cur)
                cur = ""
            i += 1
            continue
        if ch == "…":
            cur += "*"
            i += 1
            continue
        cur += ch
        i += 1
    if cur:
        segs.append(cur)
    return [s for s in segs if s not in ("", "*") or s == "*"]


def split_top(s, seps=",;"):
    """Split at separators outside quotes, braces and brackets."""
    out, cur, depth, q = [], "", 0, False
    for ch in s:
        if ch in "\"“”":
            q = not q
        elif not q and ch in "{[(":
            depth += 1
        elif not q and ch in "}])":
            depth = max(0, depth - 1)
        if ch in seps and not q and depth == 0:
            out.append((cur, ch))
            cur = ""
        else:
            cur += ch
    out.append((cur, ""))
    return out


class Spec:
    """A resolved source: a file, the subtrees the cited key paths reach (empty: the whole file), its class."""

    def __init__(self, key, rel, subtrees, text_scope=None, whole=False):
        self.key, self.rel, self.subtrees, self.text_scope, self.whole = key, rel, subtrees, text_scope, whole


def resolve_key_items(src, key, items_text):
    """[KEY item, item; item] -> Specs. Relative items are tried at every ancestor of the previous item's path."""
    specs = []
    files = KEYMAP.get(key, [])
    for rel in files:
        kind = src.kind(rel)
        obj = src.load(rel)
        if obj is None:
            continue
        if kind == "text":
            scope = None
            if key in ("DB", "MB", "RB"):
                scope = board_scope(obj, items_text)
            specs.append(Spec(key, rel, [], scope))
            continue
        if kind == "csv" or not items_text.strip():
            specs.append(Spec(key, rel, [], whole=True))
            continue
        found, prev = [], []
        parent_prefix = []
        for clause, sep in split_top(items_text, ";"):
            prev = []
            parent_prefix = []
            for it, _s in split_top(clause, ","):
                it = it.strip().strip(".").strip()
                if not it:
                    continue
                # 'X: a, b' -> X is a parent for the items that follow
                m = re.match(r"^([^\"“”:]+?):\s*(.*)$", it)
                if m and not it.startswith('"'):
                    parent_prefix = item_segments(m.group(1))
                    it = m.group(2).strip()
                    if not it:
                        continue
                segs = item_segments(it)
                segs = [x for x in segs if not (isinstance(x, str) and re.fullmatch(r"[a-z]+ ?", x) and x in
                                                 ("and", "the", "of", "from", "in", "equal", "as", "at", "on"))]
                if not segs:
                    continue
                hits = []
                bases = []
                if parent_prefix:
                    bases.append(parent_prefix)
                bases.append([])
                for n in range(len(prev), 0, -1):
                    bases.append(prev[:n])
                for b in bases:
                    hits = resolve(obj, list(b) + segs)
                    if hits:
                        prev = list(b) + segs
                        break
                if not hits:
                    # drop trailing descriptive words one at a time
                    for cut in range(len(segs) - 1, 0, -1):
                        for b in bases:
                            hits = resolve(obj, list(b) + segs[:cut])
                            if hits:
                                prev = list(b) + segs[:cut]
                                break
                        if hits:
                            break
                found += hits
        specs.append(Spec(key, rel, found))
    return specs


BOARD_HDR = re.compile(r"^### (\S+)", re.M)


def board_scope(text, items_text):
    """The posts of a board whose header time is cited (e.g. 17:47:21Z or 2026-10-12 00:35:28Z), else None."""
    times = re.findall(r"(\d{1,2}:\d{2}(?::\d{2})?)Z", items_text)
    if not times:
        return None
    heads = [(m.start(), m.group(1)) for m in BOARD_HDR.finditer(text)]
    parts = []
    for i, (st, h) in enumerate(heads):
        if any(t in h for t in times):
            en = heads[i + 1][0] if i + 1 < len(heads) else len(text)
            parts.append(text[st:en])
    return "\n".join(parts) if parts else None


def parse_source_cell(src, cell, rowsrc=None, depth=0):
    """Specs for a ledger source cell, plus flags: literature cited, row references followed."""
    specs, lit, notes = [], False, []
    cell = cell.replace("\\|", "|")
    groups = []
    depth_b, start = 0, None
    for i, ch in enumerate(cell):
        if ch == "[":
            if depth_b == 0:
                start = i
            depth_b += 1
        elif ch == "]" and depth_b:
            depth_b -= 1
            if depth_b == 0:
                groups.append((start, i))
    for gi, (a, b) in enumerate(groups):
        inner = cell[a + 1:b].strip()
        m = re.match(r"^([A-Za-z][A-Za-z0-9-]*)(?:\s+(.*))?$", inner, re.S)
        if not m:
            continue
        key, rest = m.group(1), (m.group(2) or "")
        if LITERATURE.match(key):
            lit = True
            continue
        if key not in KEYMAP:
            continue
        if not rest.strip():
            # '[V2D3] `a.b.{c,d}` (`x`, `y`)': the backticked paths after the group, up to the next group or ';'
            nxt = groups[gi + 1][0] if gi + 1 < len(groups) else len(cell)
            tail = cell[b + 1:nxt].split(";")[0]
            ticks = re.findall(r"`([^`]+)`", tail)
            if ticks:
                rest = ticks[0] + (": " + ", ".join(ticks[1:]) if len(ticks) > 1 else "")
                if len(ticks) > 1 and "(" in tail:
                    # `a.b` (`x`, `y`): x and y are children of a.b
                    rest = ticks[0] + ": " + ", ".join(ticks[1:])
        specs += resolve_key_items(src, key, rest)
    # backticked file paths outside the groups; a bare name is in the folder of the last full path before it
    lastdir = W
    for t in re.findall(r"`([^`\s]+\.(?:json|csv|md|txt))`", cell):
        if re.match(r"^(results|notes|code|board|shared|manuscript)/", t):
            rel = t
            lastdir = os.path.dirname(t) + "/"
        else:
            rel = lastdir + t if os.path.exists(lastdir + t) else W + t
        if os.path.exists(src.path(rel)) and src.load(rel) is not None:
            specs.append(Spec("file", rel, [], whole=True))
    # earlier drafts cited as the source of a carried number
    for ver in re.findall(r"\bv(1\.[0-2])\b", cell):
        rel = "manuscript/willow/v%s/manuscript.md" % ver
        if os.path.exists(rel):
            specs.append(Spec("v" + ver, rel, [], whole=True))
    # rows cited as sources ('from R20, R20a'; 'A15'; 'M20; Q10')
    if rowsrc is not None and depth < 2:
        bare = re.sub(r"\[[^\]]*\]", " ", cell)
        bare = re.sub(r"`[^`]*`", " ", bare)
        rids = []
        for m in re.finditer(r"\b([A-Z]{1,2})(\d+)([a-z]?)(?:\s?[–-]\s?\1?(\d+)([a-z]?))?\b", bare):
            pre, a, sa, b, sb = m.groups()
            if b and not sa and not sb and int(b) > int(a) and int(b) - int(a) < 30:
                rids += ["%s%d" % (pre, k) for k in range(int(a), int(b) + 1)]
            else:
                rids.append(pre + a + sa)
        for rid in rids:
            if rid in ANALYSIS_NAMES:
                continue
            if rid in rowsrc:
                s2, l2, _n = parse_source_cell(src, rowsrc[rid], rowsrc, depth + 1)
                specs += s2
                lit = lit or l2
                notes.append(rid)
    if re.search(r"\[W\d|\[S1\]|\breported\b", cell):
        lit = True
    return specs, lit, notes


# ------------------------------------------------------------------------------------------------ matching

SCALES = (1.0, 100.0, 1e3, 1e4, 1e5, 1e6)


class _Level:
    """Sorted candidate arrays for one set of leaves: direct (v x scale), |v x scale|, and 1 - v, v - 1."""

    def __init__(self, name, paths, vals, specs, whole=False):
        import numpy as np
        self.name, self.paths, self.vals, self.specs, self.whole = name, paths, vals, specs, whole  # specs[i]: leaf i's Spec
        n = len(vals)
        self.n = n
        if n == 0:
            self.arrs = []
            return
        direct = np.concatenate([vals * s for s in SCALES])
        der = np.concatenate([(1 - vals), (1 - vals) * 100.0, (vals - 1), (vals - 1) * 100.0])
        self.arrs = []
        for tag, arr in (("", direct), ("|x|", np.abs(direct)), ("derived", der)):
            o = np.argsort(arr, kind="stable")
            self.arrs.append((tag, arr[o], o))

    def find(self, value, tol, tag_wanted):
        import numpy as np
        for tag, arr, o in self.arrs:
            if tag != tag_wanted:
                continue
            lo = np.searchsorted(arr, value - tol, "left")
            hi = np.searchsorted(arr, value + tol, "right")
            if hi > lo:
                # the first scale (x1, x100, x1e3, ...) that gives the number, then the closest value
                js = o[lo:hi].astype(int)
                blks = js // self.n
                first = blks == blks.min()
                cand = np.arange(lo, hi)[first]
                k = int(cand[int(np.argmin(np.abs(arr[cand] - value)))])
                j = int(o[k])
                i = j % self.n
                blk = j // self.n
                if tag == "derived":
                    tr, sc = ("1-x", 1.0) if blk == 0 else ("1-x", 100.0) if blk == 1 else ("x-1", 1.0) if blk == 2 else ("x-1", 100.0)
                else:
                    tr, sc = "", SCALES[blk]
                return self.specs[i], self.paths[i], float(self.vals[i]), sc, tr
        return None


_FILE_LEVELS = {}


class Candidates:
    """The values a row may draw on: at the cited keys ('key'), anywhere in a cited file ('file'), and the numbers
    of a cited text ('text'). A file cited without a key path counts as cited at its root."""

    def __init__(self, src, specs):
        import numpy as np
        self.keys, self.files, tv, tsp = [], [], [], []
        seen = set()
        for sp in specs:
            obj = src.load(sp.rel)
            if obj is None:
                continue
            if isinstance(obj, str):
                txt = sp.text_scope if sp.text_scope else obj
                for tk in tokens(txt):
                    tv.append(tk.value)
                    tsp.append(sp)
                continue
            subs = sp.subtrees if sp.subtrees else ([((), obj)] if sp.whole else [])
            kp, kv = [], []
            for p, sub in subs:
                ps, vs = src.leaves(sp.rel, sub, p)
                kp += ps
                kv += list(vs)
            if kp:
                self.keys.append(_Level("key", kp, np.array(kv, dtype=float), [sp] * len(kp), whole=not sp.subtrees))
            if sp.rel not in seen:
                seen.add(sp.rel)
                if sp.rel not in _FILE_LEVELS:
                    ps, vs = src.leaves(sp.rel)
                    _FILE_LEVELS[sp.rel] = _Level("file", ps, vs, [Spec(sp.key, sp.rel, [])] * len(ps))
                self.files.append(_FILE_LEVELS[sp.rel])
        self.text = None
        if tv:
            a = np.array(tv)
            o = np.argsort(a, kind="stable")
            self.text = (a[o], [tsp[i] for i in o])

    def match(self, tk, allow_file=True, allow_text=True):
        """-> (status, detail): status 'PASS', 'NEAR' or None."""
        import numpy as np
        tol = tk.half * (1 + 1e-9) + 1e-12 * abs(tk.value)
        levels = self.keys + (self.files if allow_file else [])
        for tag in ("", "|x|", "derived"):
            if tag == "|x|" and tk.value < 0:
                continue
            for lv in levels:
                hit = lv.find(tk.value, tol, tag)
                if hit:
                    sp, pp, raw, sc, tr = hit
                    how = lv.name + ("" if not tag else " " + (tr if tag == "derived" else tag))
                    return "PASS", "%s [%s %s] %s%.10g ×%g" % (how, sp.key, fmt_path(pp), (tr + " of ") if tr else "",
                                                              raw, sc)
        if allow_text and self.text is not None:
            arr, sps = self.text
            for sc in SCALES:
                lo = np.searchsorted(arr * sc, tk.value - tol, "left")
                hi = np.searchsorted(arr * sc, tk.value + tol, "right")
                if hi > lo:
                    sp = sps[lo]
                    return "PASS", "text [%s %s]%s" % (sp.key, sp.rel, "" if sc == 1 else " ×%g" % sc)
        for lv in self.keys:
            if lv.whole:
                continue
            hit = lv.find(tk.value, 2 * tol, "")
            if hit:
                sp, pp, raw, sc, tr = hit
                return "NEAR", "%s [%s %s] %.10g ×%g" % (lv.name, sp.key, fmt_path(pp), raw, sc)
        return None, ""


# ------------------------------------------------------------------------------------------------ L3: tables

# Row specifications: (first-cell prefix, [(key, path with '>' between segments; '*' and globs allowed)], columns
# to skip). The numbers of the other cells must come from these subtrees.
def _t3_row(dec, d3=None, d5=None):
    return [("SDF", "gaps_W5_entry7>%s" % dec), ("V2D3", "table3_abs_excess>%s" % dec),
            ("R3", "decoders>%s>ruleA>table7" % dec)] + (d3 or []) + (d5 or [])


def _s20_row(rule, rd, ext=False):
    """Table S20's row: the labels' values, and (draft 9.1) the posterior medians, of g5 with shot noise and of the
    correction alone (its median less the paper's g5); draft 9.2: D1 u D1-9's rows (ext) from [D1XL] and [D1XR];
    draft 9.3: the ends of the correction's interval in points (x 100) first, since one end as a fraction can
    meet the other's printed value (+0.04 points is 0.000374 x 100 and also 0.0374 x 1)."""
    var = "posterior_diff_cells" if rd == "cells" else "posterior_diff_pooled"
    lk, rk, ck = ("D1XL", "D1XR", "d1x_corr_median") if ext else ("D1L", "D1R", "d1_corr_median")
    return [("FIXED", "%s:labels>%s|%s>correction_ci95>0" % (lk, rule, rd), 100.0, "correction"),
            ("FIXED", "%s:labels>%s|%s>correction_ci95>1" % (lk, rule, rd), 100.0, "correction"),
            (lk, "labels>%s|%s" % (rule, rd)),
            (rk, "rules>%s>%s>g5_with_shot_noise_q025_q50_q975>1" % (rule, var), "posterior median"),
            ("COMPUTED", "%s_%s|%s" % (ck, rule, rd), "", "posterior median")]


TABLES_DRAFT = [
    ("manuscript", "Table 2.", [0, 1, 2], [
        ("P1 (PR1", [("SEC", "full_delta_method_inflated")]),
        ("P4 (PR1", [("AM3", "P4_mismatch_cost_d3>pooled")]),
        ("P2 (PR1", [("FR", "entry7_se>pooled_gaps:d3|ML.si1000 vs ML.rl")]),
        ("P3 (PR1", [("AM3", "P3_calibration_ML_rl_d3>pooled")]),
        ("P5 (PR1", [("AM3", "P5_ML_rl_vs_NN>pooled>3")]),
        ("d = 5 replication", [("FR", "decisions>d5_rules>A>g5")]),
        ("K2 (PR1)", [("K2F", "")]),
        ("F1 primary", [("F1", "primary_m_D")]),
    ]),
    ("manuscript", "Table 3.", [0], [
        ("Libra", [("V2D3", "g3_W5"), ("FR", "decisions>d5_rules>A>g5"), ("FR", "decisions>d5_rules>A>paired_ratio_libra_over_ML_rl"),
                   ("V2D3", "table3_abs_excess>libra"), ("R3", "decoders>libra>ruleA>table7")]),
        ("Harmony", _t3_row("harmony")),
        ("corr. matching", _t3_row("corrmatch")),
        ("corr. MWPM", _t3_row("corr_mwpm")),
        ("MWPM", _t3_row("mwpm")),
        ("Tesseract", _t3_row("tesseract")),
        ("BeliefMatching", [("FR", "entry7_se>pooled_gaps_W5:d3|beliefmatch.rl vs ML.rl"), ("V2D3", "table3_abs_excess>beliefmatch")]),
    ]),
    ("manuscript", "Table 4.", [0, 1], [
        ("headline", [("FR", "decisions>d5_rules>A>g5"), ("V2D3", "growth_rows>headline_rule_A"),
                      ("FA", "pooled_counts>d5|libra.rl vs ML.rl")]),
        ("frozen SE formula", [("V2D3", "growth_rows>frozen_se_formula_rule_A"),
                               ("CI95z1.96", "FR:decisions>d5_rules>A>g5>g", "FR:decisions>d5_rules>A>g5>se_frozen_formula")]),
        ("rule B", [("FR", "decisions>d5_rules>B>g5"), ("V2D3", "growth_rows>rule_B")]),
        ("no exclusion (sensitivity", [("FR", "decisions>d5_rules>none>g5"), ("V2D3", "growth_rows>no_exclusion")]),
        ("clustered by series", [("R3", "decoders>libra>ruleA>series_cluster"), ("GRF", "A>growth_cluster_se")]),
        ("random effects", [("GRF", "A>random_effects_d5"), ("GRF", "A>growth_random_effects_hksj")]),
        ("one leaf left out", [("V2D3", "leave_one_out_final>*>one_d5_leaf>g5_range", "g₅"),
                               ("V2D3", "leave_one_out_final>*>one_d5_leaf>Delta_range", "growth")]),
        ("one round count left out", [("V2D3", "leave_one_out_final>*>one_round_count_both_distances>g5_range", "g₅"),
                                      ("V2D3", "leave_one_out_final>*>one_round_count_both_distances>Delta_range", "growth")]),
        ("one patch left out", [("MINMAX", "R3:decoders>libra>ruleA>leave_one_patch_out_d5>*>g5", "g₅"),
                                ("MINMAX", "R3:decoders>libra>no_exclusion>leave_one_patch_out_d5>*>g5", "g₅"),
                                ("MINMAX", "R3:decoders>libra>ruleA>leave_one_patch_out_d5>*>G", "growth"),
                                ("MINMAX", "R3:decoders>libra>ruleA>leave_one_patch_out_d5>*>lambda_ratio", "growth")]),
        ("clustered by patch", [("R3", "decoders>libra>ruleA>patch_cluster")]),
        ("K2 (pre-specified)", [("K2F", ""), ("COMPUTED", "count_gap_if_ml_1pct_low")]),
        ("census outside the band", [("V2D3", "census_growth>A")]),
        ("census, no exclusion", [("V2D3", "census_growth>none")]),
        ("census, flip rates per round count", [("V2D3", "census_growth>C_only|*|A")]),
        ("census, how the strata", [("V2D3", "census_growth>A")]),
        ("targeted check of the per-round floor", [("A1R2", "primary"), ("A1R2X", "libra"), ("V2D3", "g3_W5", "growth")]),
        # D1 (draft 9): the contraction's row; its intervals are the labels' posterior intervals with shot noise
        # draft 9.1: the pooled posterior's quantiles first, so that its median is matched at its own key
        # draft 9.2: D1 u D1-9 (with the post hoc extension D1-9) first, then D1's first sample alone
        ("independent contraction with its extension", [
            ("D1XR", "rules>A>posterior_diff_pooled>g5_with_shot_noise_q025_q50_q975", "g₅"),
            ("D1XL", "labels>A|cells", "g₅"), ("D1XL", "labels>A|pooled", "g₅"),
            ("D1XL", "labels>A|cells", "count gap"), ("D1XL", "labels>A|pooled", "count gap"),
            ("D1XR", "rules>A>estimate_diff>count_gap", "count gap"),
            ("COMPUTED", "d1x_corr_median_A|cells", "", "g₅"), ("COMPUTED", "d1x_corr_median_A|pooled", "", "g₅"),
            ("COMPUTED", "d1x_delta", "", "growth")]),
        ("independent contraction, first sample", [("D1R", "rules>A>posterior_diff_pooled>g5_with_shot_noise_q025_q50_q975", "g₅"),
                                     ("D1L", "labels>A|cells", "g₅"), ("D1L", "labels>A|pooled", "g₅"),
                                     ("D1L", "labels>A|cells", "count gap"), ("D1L", "labels>A|pooled", "count gap"),
                                     ("D1R", "rules>A>estimate_diff>count_gap", "count gap"),
                                     ("COMPUTED", "d1_corr_median_A|cells", "", "g₅"),
                                     ("COMPUTED", "d1_corr_median_A|pooled", "", "g₅"),
                                     ("COMPUTED", "d1_delta", "", "growth")]),
    ]),
    ("manuscript", "Table 5.", [0, 1], [
        ("RL, shipped", [("V2D3", "b9>RL")]),
        ("RL with one temperature", [("V2D3", "b9>temperature_series")]),
        ("T̂, class scales", [("V2D3", "b9>T_hat"), ("AM3", "P4_mismatch_cost_d3>pooled")]),
        ("D̂, class scales", [("V2D3", "b9>D_hat"), ("F1", "primary_m_D")]),
        ("T̂_mech", [("V2D3", "b9>T_hat_mech"), ("EX", "heldout>Tm>m_X"), ("TMP", "Tm_all_18")]),
        ("D̂_mech", [("V2D3", "b9>D_hat_mech"), ("EX", "heldout>Dm>m_X")]),
        # R4 (draft 8.1, post hoc): the class-scale syndrome fit, matched to D-hat in everything but its objective
        ("S\u0302, class scales", [("R4A", "matched_S_converged>errors>RL_vs_S", "m, %"),
                              ("R4A", "matched_S_converged>calibration>S>ML", "R ("),
                              ("R4A", "matched_S_converged>calibration>S>ML>conf", "R_conf"),
                              ("COMPUTED", "r4_S_rconf_se", "", "R_conf"),
                              ("R4A", "matched_S_converged>calibration>S>share_of_RL_excess_removed>R", "share"),
                              ("R4A", "matched_S_converged>logloss>diff_RL-S", "log-loss")]),
    ]),
    ("supplement", "Table S7.", [0, 5], [
        ("Libra (shipped)", [("V2D3", "g3_W5"), ("FR", "decisions>d5_rules>A>g5"),
                             ("FR", "decisions>d5_rules>A>paired_ratio_libra_over_ML_rl"), ("SDF", "libra>A")]),
        ("Tesseract (ours)", [("SDF", "gaps_W5_entry7>tesseract")]),
        ("Harmony (shipped)", [("SDF", "gaps_W5_entry7>harmony")]),
        ("corr. matching (shipped)", [("SDF", "gaps_W5_entry7>corrmatch")]),
        ("corr. MWPM (ours)", [("SDF", "gaps_W5_entry7>corr_mwpm")]),
        ("MWPM (ours)", [("SDF", "gaps_W5_entry7>mwpm")]),
        ("BeliefMatching (ours)", [("FR", "entry7_se>pooled_gaps_W5:d3|beliefmatch.rl vs ML.rl")]),
        ("Tesseract, without", [("GRF", "every_decoder_entry7_refit_and_without_q6_5_X>tesseract"), ("SDF", "gaps_W5_entry7>tesseract"),
                 ("RATIO", "GRF:every_decoder_entry7_refit_and_without_q6_5_X>tesseract>ruleA_without_q6_5_X>g5", "GRF:every_decoder_entry7_refit_and_without_q6_5_X>tesseract>g3"),
                 ("CI95", "GRF:every_decoder_entry7_refit_and_without_q6_5_X>tesseract>g3", "GRF:every_decoder_entry7_refit_and_without_q6_5_X>tesseract>g3_se_entry7")]),
        ("Harmony, without", [("GRF", "every_decoder_entry7_refit_and_without_q6_5_X>harmony"), ("SDF", "gaps_W5_entry7>harmony"),
                 ("RATIO", "GRF:every_decoder_entry7_refit_and_without_q6_5_X>harmony>ruleA_without_q6_5_X>g5", "GRF:every_decoder_entry7_refit_and_without_q6_5_X>harmony>g3"),
                 ("CI95", "GRF:every_decoder_entry7_refit_and_without_q6_5_X>harmony>g3", "GRF:every_decoder_entry7_refit_and_without_q6_5_X>harmony>g3_se_entry7")]),
        ("corr. matching, without", [("GRF", "every_decoder_entry7_refit_and_without_q6_5_X>corrmatch"), ("SDF", "gaps_W5_entry7>corrmatch"),
                 ("RATIO", "GRF:every_decoder_entry7_refit_and_without_q6_5_X>corrmatch>ruleA_without_q6_5_X>g5", "GRF:every_decoder_entry7_refit_and_without_q6_5_X>corrmatch>g3"),
                 ("CI95", "GRF:every_decoder_entry7_refit_and_without_q6_5_X>corrmatch>g3", "GRF:every_decoder_entry7_refit_and_without_q6_5_X>corrmatch>g3_se_entry7")]),
        ("corr. MWPM, without", [("GRF", "every_decoder_entry7_refit_and_without_q6_5_X>corr_mwpm"), ("SDF", "gaps_W5_entry7>corr_mwpm"),
                 ("RATIO", "GRF:every_decoder_entry7_refit_and_without_q6_5_X>corr_mwpm>ruleA_without_q6_5_X>g5", "GRF:every_decoder_entry7_refit_and_without_q6_5_X>corr_mwpm>g3"),
                 ("CI95", "GRF:every_decoder_entry7_refit_and_without_q6_5_X>corr_mwpm>g3", "GRF:every_decoder_entry7_refit_and_without_q6_5_X>corr_mwpm>g3_se_entry7")]),
        ("MWPM, without", [("GRF", "every_decoder_entry7_refit_and_without_q6_5_X>mwpm"), ("SDF", "gaps_W5_entry7>mwpm"),
                 ("RATIO", "GRF:every_decoder_entry7_refit_and_without_q6_5_X>mwpm>ruleA_without_q6_5_X>g5", "GRF:every_decoder_entry7_refit_and_without_q6_5_X>mwpm>g3"),
                 ("CI95", "GRF:every_decoder_entry7_refit_and_without_q6_5_X>mwpm>g3", "GRF:every_decoder_entry7_refit_and_without_q6_5_X>mwpm>g3_se_entry7")]),
        ("Harmony, on", [("V2D3", "c12_libra_windows>harmony>A"),
                 ("RATIO", "V2D3:c12_libra_windows>harmony>A>g5", "V2D3:c12_libra_windows>harmony>A>g3")]),
        ("corr. matching, on", [("V2D3", "c12_libra_windows>corrmatch>A"),
                 ("RATIO", "V2D3:c12_libra_windows>corrmatch>A>g5", "V2D3:c12_libra_windows>corrmatch>A>g3")]),
        ("corr. MWPM, on", [("V2D3", "c12_libra_windows>corr_mwpm>A"),
                 ("RATIO", "V2D3:c12_libra_windows>corr_mwpm>A>g5", "V2D3:c12_libra_windows>corr_mwpm>A>g3")]),
        ("MWPM, on", [("V2D3", "c12_libra_windows>mwpm>A"),
                 ("RATIO", "V2D3:c12_libra_windows>mwpm>A>g5", "V2D3:c12_libra_windows>mwpm>A>g3")]),
    ]),
    ("supplement", "Table S8.", [0], [
        ("ML (RL)", [("FR", "decisions>lambda_3_5>ML.rl")]),
        ("Libra", [("FR", "decisions>lambda_3_5>libra.rl"), ("R3", "decoders>libra>ruleA>conditional"),
                   ("R3", "decoders>libra>ruleA>patch_cluster"), ("R3", "decoders>libra>ruleA>table7")]),
        ("Harmony", [("FR", "decisions>lambda_3_5>harmony.rl"), ("R3", "decoders>harmony>ruleA>conditional"),
                 ("R3", "decoders>harmony>ruleA>patch_cluster"), ("R3", "decoders>harmony>ruleA>table7")]),
        ("corr. MWPM", [("FR", "decisions>lambda_3_5>corr_mwpm.rl"), ("R3", "decoders>corr_mwpm>ruleA>conditional"),
                 ("R3", "decoders>corr_mwpm>ruleA>patch_cluster"), ("R3", "decoders>corr_mwpm>ruleA>table7")]),
        ("corr. matching", [("FR", "decisions>lambda_3_5>corrmatch.rl"), ("R3", "decoders>corrmatch>ruleA>conditional"),
                 ("R3", "decoders>corrmatch>ruleA>patch_cluster"), ("R3", "decoders>corrmatch>ruleA>table7")]),
        ("MWPM", [("FR", "decisions>lambda_3_5>mwpm.rl"), ("R3", "decoders>mwpm>ruleA>conditional"),
                 ("R3", "decoders>mwpm>ruleA>patch_cluster"), ("R3", "decoders>mwpm>ruleA>table7")]),
        ("Tesseract", [("FA", "mean_eps>d3|tesseract.rl"), ("SDF", "tesseract_d5"), ("SDF", "lambda_3_5>tesseract_windows_differ"),
                       ("SDF", "gaps_W5_entry7>tesseract"), ("R3", "decoders>tesseract>ruleA>patch_cluster"),
                       ("R3", "decoders>tesseract>ruleA>table7")]),
        ("NN (reported)", None),
    ]),
    # D1 (draft 9): the labels under the four readings, and the decisions by stratum and round count; draft 9.2:
    # D1 u D1-9's four rows first, then D1's
    ("supplement", "Table S20.", [0, 8], [
        ("D1 ∪ D1-9, rule A, per cell", _s20_row("A", "cells", True)),
        ("D1 ∪ D1-9, rule A, pooled", _s20_row("A", "pooled", True)),
        ("D1 ∪ D1-9, no exclusion, per cell", _s20_row("none", "cells", True)),
        ("D1 ∪ D1-9, no exclusion, pooled", _s20_row("none", "pooled", True)),
        ("D1, rule A, per cell", _s20_row("A", "cells")),
        ("D1, rule A, pooled", _s20_row("A", "pooled")),
        ("D1, no exclusion, per cell", _s20_row("none", "cells")),
        ("D1, no exclusion, pooled", _s20_row("none", "pooled")),
    ]),
    ("supplement", "Table S21.", [0], [
        ("B, r = 10", [("D1B", "by_round>10>cells>B")]), ("B, r = 30", [("D1B", "by_round>30>cells>B")]),
        ("B, r = 50", [("D1B", "by_round>50>cells>B")]),
        ("B, all r", [("D1R", "agreement>mps_vs_paper>B"), ("COMPUTED", "d1_N_B", "", "N")]),
        ("D, r = 10", [("D1B", "by_round>10>cells>D")]), ("D, r = 30", [("D1B", "by_round>30>cells>D")]),
        ("D, r = 50", [("D1B", "by_round>50>cells>D")]),
        ("D, all r", [("D1R", "agreement>mps_vs_paper>D"), ("COMPUTED", "d1_N_D", "", "N")]),
        ("C_low, r = 10", [("D1B", "by_round>10>cells>C_low")]), ("C_low, r = 30", [("D1B", "by_round>30>cells>C_low")]),
        ("C_low, r = 50", [("D1B", "by_round>50>cells>C_low")]),
        ("C_low, all r", [("D1R", "agreement>mps_vs_paper>C_low"), ("COMPUTED", "d1_N_C_low", "", "N")]),
        ("C_high, r = 10", [("D1B", "by_round>10>cells>C_high")]),
        ("C_high, r = 30", [("D1B", "by_round>30>cells>C_high")]),
        ("C_high, r = 50", [("D1B", "by_round>50>cells>C_high")]),
        ("C_high, all r", [("D1R", "agreement>mps_vs_paper>C_high"), ("COMPUTED", "d1_N_C_high", "", "N")]),
        ("all strata, r = 10", [("D1R", "agreement>mps_vs_paper>all|10"), ("D1B", "by_round>10>population_weighted")]),
        ("all strata, r = 30", [("D1R", "agreement>mps_vs_paper>all|30"), ("D1B", "by_round>30>population_weighted")]),
        ("all strata, r = 50", [("D1R", "agreement>mps_vs_paper>all|50"), ("D1B", "by_round>50>population_weighted")]),
        ("all strata, all r", [("D1R", "agreement>mps_vs_paper>overall"), ("COMPUTED", "d1_N_all", "", "N")]),
    ]),
    ("supplement", "Table S22.", [0], [
        ("exact MPE, d = 3", [("R2A", "concordance>mpe_tau|10_30|d3|ruleA")]),
        ("MPE_τ, d = 5", [("R2A", "concordance>mpe_tau|10_30|d5|ruleA")]),
        ("Tesseract, d = 5", [("R2A", "concordance>tesseract|10_30|d5|ruleA")]),
        ("Harmony, d = 5", [("R2A", "concordance_reference>harmony|10_30|d5|ruleA")]),
        ("corr. matching, d = 5", [("R2A", "concordance_reference>corrmatch|10_30|d5|ruleA")]),
        ("corr. MWPM, ours, d = 5", [("R2A", "concordance_reference>corr_mwpm|10_30|d5|ruleA")]),
        ("MWPM, ours, d = 5", [("R2A", "concordance_reference>mwpm|10_30|d5|ruleA")]),
    ]),
    ("supplement", "Table S24.", [0], [
        ("Libra", [("A1R2X", "decoders>libra")]),
        ("Harmony", [("A1R2X", "decoders>harmony")]),
        ("corr. matching", [("A1R2X", "decoders>corrmatch")]),
        ("corr. MWPM", [("A1R2X", "decoders>corr_mwpm")]),
        ("MWPM", [("A1R2X", "decoders>mwpm")]),
        ("Tesseract", [("A1R2X", "decoders>tesseract")]),
    ]),
]


# ---- the submission's tables (profile submission). Each entry is (id, document, caption in the text, columns to skip, rows);
# the id names the specification in --table-map. Main text: Table 2 = draft 9.3's Table 3 with the floor column and the
# posterior rows (c), Table 3 = its Table 5 without the log-loss column, Table 4 = its Table 2, compact. Supplement: the
# specifications of draft 9.3's Tables S7, S8, S20-S22 and S24 under their draft 9.3 numbers, until the SI editor's
# numbering is known (give it with --table-map); draft 9.3's Table 4 (sensitivity), which moves to the SI, has no table
# number yet and is PENDING until --table-map gives it one.
_POST = "runs>A|cells|draws100000_a0.5>"


def _t2_row(dec, d3=None, d5=None, floor=True):
    return _t3_row(dec, d3, d5) + ([("A1R2X", "decoders>%s" % dec)] if floor else [])


# the supplement's tables, draft 9.3's numbers -> the submission's (S2 and S3 of draft 9.3 went to the audit log, S4-S8 became
# S3-S7, S21 and S20 swapped, S22-S24 became S23-S25; draft 9.3's main-text Table 4 is S8)
SI_RENUM = {"Table S7.": "Table S6.", "Table S8.": "Table S7.", "Table S20.": "Table S21.", "Table S21.": "Table S20.",
            "Table S22.": "Table S23.", "Table S24.": "Table S25."}

# the submitted version's numbers of the figure files
FIG_NUMBER = {"fig1_gaps": "Fig. 1", "fig2_forest_d5": "Fig. 2", "fig3_calibration": "Fig. 3",
              "fig4_calibration_vs_accuracy": "Fig. 4", "figS4_lambda_d3d5": "Fig. S1", "figS1_r10": "Fig. S2",
              "figS2_syndrome_ll": "Fig. S3", "figS5_decomposition": "Fig. S4", "figS3_eps_d3": "Fig. S5"}


def _rows_as(rows, names, extra=None):
    """The rows of a draft 9.3 specification under the submission's row labels; extra: {label: [more key specifications]}."""
    out = []
    for lab, spec in rows:
        lab = names.get(lab, lab)
        out.append((lab, spec + (extra or {}).get(lab, []) if spec is not None else spec))
    return out


# Table S8 (draft 9.3's main-text Table 4, restructured): the rows whose labels changed; the contraction's rows
_S8_NAMES = {"frozen SE formula": "SE formula of the first plan", "one leaf left out": "one run left out",
             "K2 (pre-specified)": "convergence check (pre-specified)"}
_S8_EXTRA = {"clustered by patch": [("SB12", "rules>ruleA>cr1"), ("SB12", "rules>ruleA>cr2")],
             "independent contraction with its extension": [("SB4", "runs>A|cells|draws100000_a0.5>"), ("SB4", "runs>A|pooled|draws100000_a0.5>")]}
# Table S21 (draft 9.3's Table S20): the rows 'D1 u D1-9, ...' are the combined sample's, 'D1, ...' the first sample's
_S21_NAMES = {}
for _k in ("rule A, per cell", "rule A, pooled", "no exclusion, per cell", "no exclusion, pooled"):
    _S21_NAMES["D1 \u222a D1-9, " + _k] = "combined, " + _k
    _S21_NAMES["D1, " + _k] = "first sample, " + _k


def _sub_tables():
    d93 = {(t[0], t[1]): t for t in TABLES_DRAFT}
    t5 = d93[("manuscript", "Table 5.")][3]
    t5 = [("RL with", r[1]) if r[0].startswith("RL with") else r for r in t5]
    # the submission's Table 3 writes the S-hat of its row with the precomposed letter (U+015C), draft 9.3's with S and U+0302
    t5 = [("\u015c" + r[0][2:], r[1]) if r[0].startswith("S\u0302") else r for r in t5]
    return [
        ("Table 2.", "manuscript", "Table 2.", [0], [
            ("Libra", [("V2D3", "g3_W5"), ("FR", "decisions>d5_rules>A>g5"),
                       ("FR", "decisions>d5_rules>A>paired_ratio_libra_over_ML_rl"),
                       ("V2D3", "table3_abs_excess>libra"), ("R3", "decoders>libra>ruleA>table7"),
                       ("A1R2X", "decoders>libra"), ("SB4", _POST + "g5_with_shot_noise"),
                       ("SB4", _POST + "lambda_ratio_g3_fixed")]),
            ("Harmony", _t2_row("harmony")),
            ("corr. matching", _t2_row("corrmatch")),
            ("corr. MWPM", _t2_row("corr_mwpm")),
            ("MWPM", _t2_row("mwpm")),
            ("Tesseract", _t2_row("tesseract")),
            ("BeliefMatching", [("FR", "entry7_se>pooled_gaps_W5:d3|beliefmatch.rl vs ML.rl"),
                                ("V2D3", "table3_abs_excess>beliefmatch")]),
        ]),
        ("Table 3.", "manuscript", "Table 3.", [0, 1], t5),
        ("Table 4.", "manuscript", "Table 4.", [0, 1], [
            ("P1:", [("SEC", "full_delta_method_inflated")]),
            ("P4:", [("AM3", "P4_mismatch_cost_d3>pooled")]),
            ("replication of P1", [("FR", "decisions>d5_rules>A>g5")]),
            ("$\\Lambda_A/", [("FR", "decisions>d5_rules>A>paired_ratio_libra_over_ML_rl"), ("SB4", _POST + "lambda_ratio_g3_fixed")]),
            ("ML under SI1000", [("FR", "entry7_se>pooled_gaps:d3|ML.si1000 vs ML.rl")]),
            ("calibration R", [("AM3", "P3_calibration_ML_rl_d3>pooled")]),
            ("ML under RL against the NN", [("AM3", "P5_ML_rl_vs_NN>pooled>3")]),
            ("convergence check", [("K2F", "")]),
            ("held-out m of the outcome refit", [("F1", "primary_m_D")]),
            ("matched syndrome refit", [("R4A", "matched_S_converged>errors>RL_vs_S")]),
        ]),
    ] + [(SI_RENUM[t[1]], t[0], SI_RENUM[t[1]], t[2],
          _rows_as(t[3], _S21_NAMES) if SI_RENUM[t[1]] == "Table S21." else t[3])
         for t in TABLES_DRAFT if t[0] == "supplement"] \
      + [("Table S8.", "supplement", "Table S8.", d93[("manuscript", "Table 4.")][2],
          _rows_as(d93[("manuscript", "Table 4.")][3], _S8_NAMES, _S8_EXTRA)),
         ("Table S22.", "supplement", "Table S22.", [0], [
             (name, [("SB4", "runs>%s>" % run)]) for name, run in (
                 ("per cell (primary)", "A|cells|draws100000_a0.5"), ("per cell, Beta(1", "A|cells|draws100000_a1.0"),
                 ("pooled, Beta(\u00bd", "A|pooled|draws100000_a0.5"), ("pooled, Beta(1", "A|pooled|draws100000_a1.0"))])]


def _draft_tables():
    return [(t[1], t[0], t[1], t[2], t[3]) for t in TABLES_DRAFT]


def parse_table_map(text):
    """'ID=Table N.;ID2=supplement:Table S3.' (or the same, one pair a line, in a file named @FILE) -> {id: (doc or None, caption)}."""
    if text and text.startswith("@"):
        text = open(text[1:], encoding="utf-8").read().replace("\n", ";")
    out = {}
    for pair in (text or "").split(";"):
        if not pair.strip():
            continue
        k, _, v = pair.partition("=")
        doc, _, cap = v.strip().rpartition(":")
        out[k.strip()] = (doc.strip() or None, cap.strip())
    return out


def resolve_tables(profile, table_map):
    """The specifications to check: (id, document, caption in the text or None, columns to skip, rows)."""
    out = []
    for tid, doc, cap, skip, rows in (_sub_tables() if profile == "submission" else _draft_tables()):
        if tid in table_map:
            d2, cap = table_map[tid]
            doc = d2 or doc
        out.append((tid, doc, cap, skip, rows))
    return out


def col_match(col, colf):
    """A spec's column filter 'R (' names the column headed 'R (95% CI)' and the one headed 'R'."""
    return col.startswith(colf) or col == colf.rstrip(" (")


def norm_header(h):
    return h.replace("$R_{\\mathrm{conf}}$", "R_conf").replace("$\\Lambda_A/\\Lambda_{\\mathrm{ML}}$", "Λ_A/Λ_ML")


def computed_values(src):
    """Values a table states that are one step of arithmetic on stored values (named, with their inputs)."""
    out = {}
    pc = src.load(KEYMAP["FA"][0])["pooled_counts"]["d5|libra.rl vs ML.rl"]
    out["count_gap_if_ml_1pct_low"] = [(pc["errors_A"] / (1.01 * pc["errors_B"]) - 1,
                                        "FA pooled_counts.d5|libra.rl vs ML.rl: errors_A/(1.01 errors_B) - 1")]
    # R4 (draft 8.1): R_conf's SE for S-hat, R_conf/sqrt(k) for its k errors on the confident shots (as Table 5's
    # other rows; ledger V18 and V70)
    conf = src.load(KEYMAP["R4A"][0])["matched_S_converged"]["calibration"]["S"]["ML"]["conf"]
    out["r4_S_rconf_se"] = [(conf["ratio"] / math.sqrt(conf["errors"]),
                             "R4A matched_S_converged.calibration.S.ML.conf: ratio/sqrt(errors)")]
    # D1 (draft 9): growth with the contraction's g5, Delta = ln(1 + g5) - ln(1 + g3), g3 at its estimate
    # (Table 4; ledger V89), and each stratum's population, the sum of its cells' (Table S21; ledger V85)
    g3 = src.load(KEYMAP["V2D3"][0])["census_growth"]["g3"]
    lab = src.load(KEYMAP["D1L"][0])["labels"]
    out["d1_delta"] = []
    for rd in ("A|cells", "A|pooled"):
        for nm, v in [("corrected_g5", lab[rd]["corrected_g5"])] + [
                ("corrected_g5_ci95_with_shot_noise[%d]" % i, lab[rd]["corrected_g5_ci95_with_shot_noise"][i]) for i in (0, 1)]:
            out["d1_delta"].append((math.log1p(v) - math.log1p(g3),
                                    "D1L labels.%s.%s, V2D3 census_growth.g3: ln(1+g5) - ln(1+g3)" % (rd, nm)))
    # draft 9.1: Delta at the pooled posterior's median g5 (Table 4; V98), and each reading's correction at its
    # posterior median, the median of g5 from the correction alone less the paper's g5 (Tables 4 and S20; V97)
    d1r = src.load(KEYMAP["D1R"][0])["rules"]
    qp = d1r["A"]["posterior_diff_pooled"]["g5_with_shot_noise_q025_q50_q975"][1]
    out["d1_delta"].append((math.log1p(qp) - math.log1p(g3), "D1R rules.A.posterior_diff_pooled."
                            "g5_with_shot_noise_q025_q50_q975[1], V2D3 census_growth.g3: ln(1+g5) - ln(1+g3)"))
    for rule in ("A", "none"):
        for rd, var in (("cells", "posterior_diff_cells"), ("pooled", "posterior_diff_pooled")):
            q = d1r[rule][var]["g5_correction_only_q025_q50_q975"][1]
            out["d1_corr_median_%s|%s" % (rule, rd)] = [(q - d1r[rule]["base"]["g5"]["g"], "D1R rules.%s.%s."
                                                         "g5_correction_only_q025_q50_q975[1] - rules.%s.base.g5.g"
                                                         % (rule, var, rule))]
    # draft 9.2: the same for D1 u D1-9 ([D1XL], [D1XR]; Tables 4 and S20; ledger V114-V117)
    labx = src.load(KEYMAP["D1XL"][0])["labels"]
    d1xr = src.load(KEYMAP["D1XR"][0])["rules"]
    out["d1x_delta"] = []
    for rd in ("A|cells", "A|pooled"):
        for nm, v in [("corrected_g5", labx[rd]["corrected_g5"])] + [
                ("corrected_g5_ci95_with_shot_noise[%d]" % i, labx[rd]["corrected_g5_ci95_with_shot_noise"][i]) for i in (0, 1)]:
            out["d1x_delta"].append((math.log1p(v) - math.log1p(g3),
                                     "D1XL labels.%s.%s, V2D3 census_growth.g3: ln(1+g5) - ln(1+g3)" % (rd, nm)))
    qpx = d1xr["A"]["posterior_diff_pooled"]["g5_with_shot_noise_q025_q50_q975"][1]
    out["d1x_delta"].append((math.log1p(qpx) - math.log1p(g3), "D1XR rules.A.posterior_diff_pooled."
                             "g5_with_shot_noise_q025_q50_q975[1], V2D3 census_growth.g3: ln(1+g5) - ln(1+g3)"))
    for rule in ("A", "none"):
        for rd, var in (("cells", "posterior_diff_cells"), ("pooled", "posterior_diff_pooled")):
            q = d1xr[rule][var]["g5_correction_only_q025_q50_q975"][1]
            out["d1x_corr_median_%s|%s" % (rule, rd)] = [(q - d1xr[rule]["base"]["g5"]["g"], "D1XR rules.%s.%s."
                                                          "g5_correction_only_q025_q50_q975[1] - rules.%s.base.g5.g"
                                                          % (rule, var, rule))]
    cells = src.load(KEYMAP["D1R"][0])["cells"]
    for s in ("B", "D", "C_low", "C_high"):
        out["d1_N_" + s] = [(float(sum(c["N"] for k, c in cells.items() if k.split("|")[0] == s)),
                             "D1R cells.%s|*: the sum of N" % s)]
    out["d1_N_all"] = [(float(sum(c["N"] for c in cells.values())), "D1R cells: the sum of N")]
    return out


def _leaf(src, ref):
    key, path = ref.split(":", 1)
    hits = resolve(src.load(KEYMAP[key][0]), [x for x in path.split(">") if x])
    if len(hits) != 1 or not isinstance(hits[0][1], (int, float)):
        raise KeyError(ref)
    return float(hits[0][1])


def special_values(src, spec, comp):
    """('COMPUTED', name) | ('RATIO', a, b) -> a/b | ('CI95', g, se) -> g -/+ 1.959964 se ('CI95z1.96': decoder's
    z = 1.96) | ('MINMAX', path) -> the least and largest value a wildcard path reaches; a, b, g, se as KEY:path."""
    if spec[0] == "COMPUTED":
        return comp[spec[1]]
    if spec[0] == "RATIO":
        a, b = _leaf(src, spec[1]), _leaf(src, spec[2])
        return [(a / b, "%s / %s" % (spec[1], spec[2]))]
    if spec[0] == "MINMAX":
        key, path = spec[1].split(":", 1)
        hits = [float(v) for _p, v in resolve(src.load(KEYMAP[key][0]), [x for x in path.split(">") if x])
                if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if not hits:
            raise KeyError(spec[1])
        return [(min(hits), "min over %s (%d values)" % (spec[1], len(hits))), (max(hits), "max over %s (%d values)" % (spec[1], len(hits)))]
    if spec[0] in ("CI95", "CI95z1.96"):
        g, se = _leaf(src, spec[1]), _leaf(src, spec[2])
        z = 1.96 if spec[0] == "CI95z1.96" else 1.959964
        return [(g - z * se, "%s - %g %s" % (spec[1], z, spec[2])), (g + z * se, "%s + %g %s" % (spec[1], z, spec[2]))]
    return []


def parse_md_tables(text):
    """{caption prefix 'Table N.': (header, rows)}; cells split at unescaped '|'."""
    lines = text.split("\n")
    out = {}
    for i, ln in enumerate(lines):
        m = re.match(r"^: \*\*(Table S?\d+\.)\*\*", ln)
        if not m:
            continue
        j = i + 1
        while j < len(lines) and not lines[j].startswith("|"):
            j += 1
        rows = []
        while j < len(lines) and lines[j].startswith("|"):
            cells = [c.strip() for c in re.split(r"(?<!\\)\|", lines[j].strip())[1:-1]]
            rows.append(cells)
            j += 1
        if len(rows) >= 2:
            out[m.group(1)] = (rows[0], [r for r in rows[2:]])
    return out


def check_tables(src, texts, results, profile="draft93", table_map=None):
    import numpy as np  # noqa: F401
    comp = computed_values(src)
    docs = {d: parse_md_tables(open(os.path.join(texts, d + ".md"), encoding="utf-8").read())
            for d in ("manuscript", "supplement")}
    for tid, doc, cap, skip, rowspecs in resolve_tables(profile, table_map or {}):
        if cap is None:
            results.append(("L3", "PENDING", tid, "no table number yet"))
            say("PENDING  L3 %s: its table is not in the texts yet; --table-map \"%s=supplement:Table S<n>.\" names it" % (tid, tid))
            continue
        if cap not in docs[doc]:
            results.append(("L3", "FAIL", cap, "table not found in %s.md" % doc))
            say("FAIL  L3 %s not found in %s.md" % (cap, doc))
            continue
        header, rows = docs[doc][cap]
        header = [norm_header(h) for h in header]
        used = set()
        for prefix, keys in rowspecs:
            cand_rows = [r for r in rows if r[0].replace("*", "").startswith(prefix) and id(r) not in used]
            if not cand_rows:
                results.append(("L3", "FAIL", cap, "row '%s' not found" % prefix))
                say("FAIL  L3 %s row '%s' not found" % (cap, prefix))
                continue
            row = cand_rows[0]
            used.add(id(row))
            label = "%s %s" % (cap.rstrip("."), prefix)
            if keys is None:
                for ci, cell in enumerate(row):
                    if ci in skip:
                        continue
                    for tk in tokens(cell):
                        if tk.kind != "context":
                            results.append(("L3", "NOT COVERED", label, tk.text))
                            say("NOT COVERED  L3 %s | %s: %s (reported)" % (label, header[ci], tk.text))
                continue
            SPECIAL = ("COMPUTED", "RATIO", "CI95", "CI95z1.96", "MINMAX", "FIXED")
            built = {}

            def cands_for(col):
                """Candidates and computed values of the specs that apply to a column (a spec may name one)."""
                sel = []
                for spec in keys:
                    colf = spec[3] if spec[0] in SPECIAL and len(spec) > 3 else (spec[2] if spec[0] not in SPECIAL and len(spec) > 2 else None)
                    if spec[0] == "MINMAX":
                        colf = spec[2] if len(spec) > 2 else None
                    if colf is None or col_match(col, colf):
                        sel.append(spec)
                tkey = tuple(sel)
                if tkey in built:
                    return built[tkey]
                specs, extra, first = [], [], []
                for spec in sel:
                    if spec[0] == "FIXED":  # draft 9.3: ('FIXED', KEY:path, scale, column): one stored value,
                        try:              # tried at that scale before the keys
                            first.append((_leaf(src, spec[1]), spec[1], float(spec[2])))
                        except (KeyError, TypeError, ValueError, OSError) as e:
                            say("FAIL  L3 %s: fixed-scale value %s not found (%s)" % (label, spec[1], e))
                            results.append(("L3", "FAIL", label, "fixed-scale value %s not found" % (spec[1],)))
                        continue
                    if spec[0] in SPECIAL:
                        try:
                            extra += special_values(src, spec, comp)
                        except (KeyError, ZeroDivisionError, TypeError) as e:
                            say("FAIL  L3 %s: computed value %s not formed (%s)" % (label, spec, e))
                            results.append(("L3", "FAIL", label, "computed %s" % (spec,)))
                        continue
                    key, path = spec[0], spec[1]
                    segs = [x for x in path.split(">") if x] if path else []
                    obj = src.load(KEYMAP[key][0])
                    hits = resolve(obj, segs) if segs else [((), obj)]
                    if not hits:
                        say("FAIL  L3 %s: key %s %s not found" % (label, key, path))
                        results.append(("L3", "FAIL", label, "key %s %s not found" % (key, path)))
                    specs.append(Spec(key, KEYMAP[key][0], hits))
                built[tkey] = (Candidates(src, specs), extra, first)
                return built[tkey]

            for ci, cell in enumerate(row):
                if ci in skip or ci >= len(header):
                    continue
                cands, extra, first = cands_for(header[ci])
                for tk in tokens(cell):
                    if tk.kind == "context":
                        results.append(("L3", "context", label, tk.text))
                        continue
                    st, det = None, ""
                    for val, ref, sc in first:
                        if abs(val * sc - tk.value) <= tk.half * (1 + 1e-9):
                            st, det = "PASS", "key [%s] %.10g ×%g (the scale fixed, tried first)" % (ref, val, sc)
                            break
                    if st != "PASS":
                        st, det = cands.match(tk, allow_file=False, allow_text=False)
                    if st != "PASS":
                        for val, frm in extra:
                            for sc in (1.0, 100.0):
                                if abs(val * sc - tk.value) <= tk.half * (1 + 1e-9):
                                    st, det = "PASS", "computed [%s] %.10g ×%g" % (frm, val, sc)
                    st = st or "FAIL"
                    results.append(("L3", st, label, "%s | %s" % (header[ci], tk.text), det.split(" [")[0] if st == "PASS" else ""))
                    say("%-5s L3 %s | %s: %s  %s" % (st, label, header[ci], tk.text, det))
        # rows of the table that no specification covers: their numbers are not checked
        for r in rows:
            if id(r) in used:
                continue
            nums = [tk.text for ci, cell in enumerate(r) if ci not in skip for tk in tokens(cell) if tk.kind != "context"]
            if nums:
                results.append(("L3", "FAIL", "%s %s" % (cap.rstrip("."), r[0][:30]), "row without a specification"))
                say("FAIL  L3 %s %s: row without a specification (%s)" % (cap.rstrip("."), r[0][:40], ", ".join(nums)))


# ------------------------------------------------------------------------------------------------ L4: the ledger

NUM_COLS = ("in the text", "value; label", "number in the text", "number", "value",
            "number(s) as the text gives them")
SRC_COLS = ("source", "file and key")
NOT_COVERED_LABELS = re.compile(r"\b(reported|assumed|rule|rules|design|estimate|estimates|pre-registered|fact|counted)\b")


def ledger_rows(text):
    """Yield (section, row id, {header: cell}) for every number row of the ledger; key tables are returned apart."""
    sec, header, keyrows = "", None, []
    rows = []
    for ln in text.split("\n"):
        if ln.startswith("#"):
            sec = ln.lstrip("#").strip()
            header = None
            continue
        if not ln.startswith("|"):
            header = None if not ln.strip() else header
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", ln.strip())[1:-1]]
        if header is None:
            header = cells
            continue
        if all(set(c) <= set("-: ") for c in cells):
            continue
        d = dict(zip(header, cells))
        if header[0] == "key":
            keyrows.append(d)
            continue
        rid = d.get("row") or d.get("number") or cells[0]
        rows.append((sec, rid if "row" in d else "", d))
    return rows, keyrows


def check_inputs_md5(src, keyrows, results):
    """The ledger's key tables list each result file's md5 when read; compare with the files as found."""
    for d in keyrows:
        keys = re.findall(r"\[([A-Za-z][A-Za-z0-9-]*)\]", d.get("key", ""))
        if len(keys) != 1 or keys[0] not in KEYMAP:
            continue
        listed = set(re.findall(r"\b[0-9a-f]{32}\b", d.get("md5", "")))
        if not listed:
            continue
        for rel in KEYMAP[keys[0]]:
            p = rel  # the stored file as deposited (relative to the root), never its L1 regeneration
            if not os.path.exists(p) or os.path.basename(rel) not in d.get("file", "") + d.get("key", ""):
                continue  # only the files the key table names
            h = md5_file(p)
            ok = h in listed
            if not ok and src.kind(rel) != "json" and src.kind(rel) != "csv":
                continue  # notes, boards and reports change by design; only data files are held to their md5
            st = "PASS" if ok else "DIFFERS"
            results.append(("INPUT", st, keys[0], rel))
            say("%-7s INPUT [%s] %s md5 %s%s" % (st, keys[0], rel, h, "" if ok else " (the ledger lists %s)" % ", ".join(sorted(listed))))


class _Get:
    """Read one value, or all values a wildcard path reaches, from a key's file (paths with '>' between segments)."""

    def __init__(self, src):
        self.src = src

    def all(self, key, path, idx=0):
        obj = self.src.load(KEYMAP[key][idx])
        return [float(v) for _p, v in resolve(obj, [x for x in path.split(">") if x])
                if isinstance(v, (int, float)) and not isinstance(v, bool)]

    def one(self, key, path, idx=0):
        vs = self.all(key, path, idx)
        if len(vs) != 1:
            raise KeyError("%s %s: %d values" % (key, path, len(vs)))
        return vs[0]


def _obf_basis(g, basis, rule_a):
    lv = g.src.load(KEYMAP["OBF"][0])["leaves"]
    sel = [x for x in lv if "/%s/" % basis in "/" + x["leaf"] + "/" and not (rule_a and x["k2_still_failing"])]
    return sum(x["k_libra"] for x in sel) / sum(x["k_ml"] for x in sel) - 1


def _cl3(g, above):
    rows = [r for r in g.src.load(KEYMAP["CL3"][0])["rows"] if r["entity"] == "ML.rl"]
    return float(sum(1 for r in rows if float(r["ratio"]) > 1)) if above else float(len(rows))


def _ratio_abs_excess(g, dec):
    return (g.one("V2D3", "table3_abs_excess>%s>5>mean_delta" % dec) / g.one("V2D3", "table3_abs_excess>%s>3>mean_delta" % dec))


# Numbers the ledger gives as one step of arithmetic on stored values ("our arithmetic"): the row (its id, or the
# start of its first cell), what is computed, and how. L4 checks the row's numbers against these as well.
DERIVED = {
    "A15": [("F1 primary_m_D.pooled errors_A - errors_B",
             lambda g: g.one("F1", "primary_m_D>pooled>errors_A") - g.one("F1", "primary_m_D>pooled>errors_B")),
            ("F1 primary_m_D.pooled (errors_A - errors_B)/errors_A",
             lambda g: 1 - g.one("F1", "primary_m_D>pooled>errors_B") / g.one("F1", "primary_m_D>pooled>errors_A"))],
    "R50": [("OBF leaves, X, rule A (K2-passing leaves): sum k_libra / sum k_ml - 1", lambda g: _obf_basis(g, "X", True)),
            ("OBF leaves, Z, rule A: sum k_libra / sum k_ml - 1", lambda g: _obf_basis(g, "Z", True))],
    "R51": [("OBF rule_A redecoded.n10 + tau1_only.n10",
             lambda g: g.one("OBF", "rule_A>redecoded>n10") + g.one("OBF", "rule_A>tau1_only>n10")),
            ("OBF rule_A redecoded.n01 + tau1_only.n01",
             lambda g: g.one("OBF", "rule_A>redecoded>n01") + g.one("OBF", "rule_A>tau1_only>n01")),
            ("OBF all_24_leaves redecoded.n10 + tau1_only.n10",
             lambda g: g.one("OBF", "all_24_leaves>redecoded>n10") + g.one("OBF", "all_24_leaves>tau1_only>n10")),
            ("OBF all_24_leaves redecoded.n01 + tau1_only.n01",
             lambda g: g.one("OBF", "all_24_leaves>redecoded>n01") + g.one("OBF", "all_24_leaves>tau1_only>n01"))],
    "4a: decision changes": [("RC primary_m_D RL_wrong_D_right + RL_right_D_wrong",
                              lambda g: g.one("RC", "primary_m_D>RL_wrong_D_right") + g.one("RC", "primary_m_D>RL_right_D_wrong"))],
    "4a: 270 of 270": [("CL3: ML.rl leaves", lambda g: _cl3(g, False)), ("CL3: ML.rl leaves with R > 1", lambda g: _cl3(g, True))],
    "N23": [("NB population C00 + C11", lambda g: g.one("NB", "population>C00", 1) + g.one("NB", "population>C11", 1))],
    "N24": ([("BR per_r.%s.beta.components NC_sum_m_t2_estimated - NC_sum_m_t1" % r,
              (lambda r: lambda g: g.one("BR", "per_r>%s>beta>components>NC_sum_m_t2_estimated" % r)
               - g.one("BR", "per_r>%s>beta>components>NC_sum_m_t1" % r))(r)) for r in ("10", "30")]
            + [("BR per_r.%s.beta.components sum_m_t2_estimated - sum_m_ladder" % r,
                (lambda r: lambda g: g.one("BR", "per_r>%s>beta>components>sum_m_t2_estimated" % r)
                 - g.one("BR", "per_r>%s>beta>components>sum_m_ladder" % r))(r)) for r in ("10", "30")]
            + [("BR per_r.%s.counts D_rows + C_rows" % r,
                (lambda r: lambda g: g.one("BR", "per_r>%s>counts>D_rows" % r) + g.one("BR", "per_r>%s>counts>C_rows" % r))(r))
               for r in ("10", "30", "50")]),
    "M15": [("NB summary stages D_t3_targeted.shots + C_t3_targeted.shots",
             lambda g: g.one("NB", "stages>D_t3_targeted>shots") + g.one("NB", "stages>C_t3_targeted>shots")),
            ("NB summary stages D_t3_random.shots + C_t3_random.shots",
             lambda g: g.one("NB", "stages>D_t3_random>shots") + g.one("NB", "stages>C_t3_random>shots")),
            ("NB summary stages: the four t3 stages' shots",
             lambda g: sum(g.one("NB", "stages>%s>shots" % s) for s in ("D_t3_targeted", "C_t3_targeted", "D_t3_random", "C_t3_random")))],
    "V12": [("V2D3 table3_abs_excess.%s: mean_delta at d = 5 / d = 3" % d, (lambda d: lambda g: _ratio_abs_excess(g, d))(d))
            for d in ("libra", "harmony", "corrmatch", "corr_mwpm", "mwpm")],
    "V22": [("D3R13 aggregate.d5_r13_rl.instructions + D3F merging.aggregate.d5_rl.instructions",
             lambda g: g.one("D3R13", "aggregate>d5_r13_rl>instructions") + g.one("D3F", "merging>aggregate>d5_rl>instructions")),
            ("D3D7 aggregate.d7_r13_rl.instructions + D3F merging.aggregate.d7_rl.instructions",
             lambda g: g.one("D3D7", "aggregate>d7_r13_rl>instructions") + g.one("D3F", "merging>aggregate>d7_rl>instructions"))],
    "N25": [("SDF calibration_R_by_distance.d5_W5.R (the pooled R at d = 5)", lambda g: g.one("SDF", "calibration_R_by_distance>d5_W5>R"))],
    "D20": [("SDF calibration_R_by_distance.d5_W5.R (the pooled R at d = 5)", lambda g: g.one("SDF", "calibration_R_by_distance>d5_W5>R"))],
    "R47": [("FA pooled_counts.d5|libra.rl vs ML.rl: errors_A / (1.01 errors_B) - 1",
             lambda g: g.one("FA", "pooled_counts>d5|libra.rl vs ML.rl>errors_A") / (1.01 * g.one("FA", "pooled_counts>d5|libra.rl vs ML.rl>errors_B")) - 1)],
    "V44": [("R2A mpe_tau_vs_tesseract.resolved: resolved, summed over r",
             lambda g: sum(g.all("R2A", "mpe_tau_vs_tesseract>resolved>*>resolved"))),
            ("R2A mpe_tau_vs_tesseract.resolved: proven, summed over r",
             lambda g: sum(g.all("R2A", "mpe_tau_vs_tesseract>resolved>*>proven"))),
            ("R2A merges: the number of DEMs recorded", lambda g: float(len(g.src.load(KEYMAP["R2A"][0])["merges"])))],
    "V45": ([("R2A mpe_tau_vs_tesseract: the class differs, summed over r",
              lambda g: sum(g.all("R2A", "mpe_tau_vs_tesseract>*>class_differs"))),
             ("R2A mpe_tau_vs_tesseract: the shots, summed over r", lambda g: sum(g.all("R2A", "mpe_tau_vs_tesseract>*>shots"))),
             ("R2A mpe_tau_vs_tesseract: the class differs / the shots, summed over r",
              lambda g: sum(g.all("R2A", "mpe_tau_vs_tesseract>*>class_differs")) / sum(g.all("R2A", "mpe_tau_vs_tesseract>*>shots")))]
            + [("R2A mpe_tau_vs_tesseract.%s: class_differs / shots" % r,
                (lambda r: lambda g: g.one("R2A", "mpe_tau_vs_tesseract>%s>class_differs" % r)
                 / g.one("R2A", "mpe_tau_vs_tesseract>%s>shots" % r))(r)) for r in ("r10", "r13", "r30")]),
    "V46": [("R2A factor: the largest |lambda_ratio(mpe_tau) - lambda_ratio(tesseract)| over the four windows and rules",
             lambda g: max(abs(g.one("R2A", "factor>mpe_tau|%s>lambda_ratio" % w) - g.one("R2A", "factor>tesseract|%s>lambda_ratio" % w))
                           for w in ("10_13_30|ruleA", "10_13_30|no_exclusion", "10_30|ruleA", "10_30|no_exclusion")))],
    "V55": [("R2A mpe_tau_vs_tesseract.r%d: class_differs / shots / %d (per shot and per round)" % (r, r),
             (lambda r: lambda g: g.one("R2A", "mpe_tau_vs_tesseract>r%d>class_differs" % r)
              / g.one("R2A", "mpe_tau_vs_tesseract>r%d>shots" % r) / r)(r)) for r in (10, 13, 30)]
            + [("R2A mpe_tau_vs_tesseract: the class differs, summed over r (V45's 186)",
                lambda g: sum(g.all("R2A", "mpe_tau_vs_tesseract>*>class_differs")))],
    "4a: P1's SE raised": [("SEC full_delta_method_inflated.se / AM3 P1_libra_vs_ML_rl_d3.pooled.se_rel - 1",
                           lambda g: g.one("SEC", "full_delta_method_inflated>se") / g.one("AM3", "P1_libra_vs_ML_rl_d3>pooled>se_rel") - 1)],
}


_R4E = "matched_S_converged>errors>"
_R4M = "scales>median_over_series>*>"


def _r4_sum(g, field):
    return sum(g.all("R4A", "scales>per_series>*>%s" % field))


# R4 (draft 8.1): the ledger's arithmetic on R4's analysis (rows V68, V70, V73, V74 and V75)
DERIVED.update({
    "V68": [("R4A errors.RL_vs_S: errors_B/errors_A - 1 (S-hat's change in ML(RL)'s errors)",
             lambda g: g.one("R4A", _R4E + "RL_vs_S>errors_B") / g.one("R4A", _R4E + "RL_vs_S>errors_A") - 1),
            ("R4A errors.RL_vs_D: 1 - errors_B/errors_A (D-hat's cut in ML(RL)'s errors)",
             lambda g: 1 - g.one("R4A", _R4E + "RL_vs_D>errors_B") / g.one("R4A", _R4E + "RL_vs_D>errors_A"))],
    "V70": [("R4A calibration.S.ML.conf: ratio/sqrt(errors) (R_conf's SE, as V18)",
             lambda g: g.one("R4A", "matched_S_converged>calibration>S>ML>conf>ratio")
             / math.sqrt(g.one("R4A", "matched_S_converged>calibration>S>ML>conf>errors")))],
    "V73": [("R4A scales.median_over_series: the least median of S", lambda g: min(g.all("R4A", _R4M + "S"))),
            ("R4A scales.median_over_series: the largest median of S", lambda g: max(g.all("R4A", _R4M + "S"))),
            ("R4A scales.median_over_series: the least median of D", lambda g: min(g.all("R4A", _R4M + "D"))),
            ("R4A scales.median_over_series: the largest median of D", lambda g: max(g.all("R4A", _R4M + "D")))],
    "V74": [("R4A scales.per_series: n_eval summed over the 18 series", lambda g: _r4_sum(g, "n_eval"))],
    "V75": [("R4A scales.per_series: cpu_seconds_total summed over the 18 series (the guard's counter)",
             lambda g: _r4_sum(g, "cpu_seconds_total"))],
})


DECL_DEC = "notes/decoder/willow_revision_declarations.md"


def _decl_num(g, head, regex):
    """A number from one section of decoder's declarations (the section whose heading starts '## head:')."""
    txt = g.src.load(DECL_DEC)
    i = txt.find("\n## %s:" % head)
    if i < 0:
        raise KeyError(head)
    j = txt.find("\n## ", i + 4)
    m = re.search(regex, txt[i:j if j > 0 else len(txt)])
    if not m:
        raise KeyError("%s: %s" % (head, regex))
    return float(m.group(1).replace(",", ""))


def _post_num(g, key, time_z, regex):
    """A number from one board post (the post whose header holds the time), by a regular expression."""
    txt = board_scope(g.src.load(KEYMAP[key][0]), time_z)
    m = re.search(regex, txt or "")
    if not m:
        raise KeyError("%s %s: %s" % (key, time_z, regex))
    return float(m.group(1).replace(",", ""))


def _d1_N(g, r, strata):
    return sum(g.one("D1B", "by_round>%s>cells>%s>N" % (r, s)) for s in strata)


def _rev_stages(g):
    """S11's basis: R1 + R2 + R4 (reservoir's 01:57Z sum) + A1-R2 and D1 (decoder's 08:00:43Z post)."""
    res = _post_num(g, "RB", "01:57Z", r"R1 [\d.]+ \+ R2 [\d.]+ \+ R4 [\d.]+ = \*\*(\d+\.\d+) core-hours")
    a1r2 = _post_num(g, "DB", "08:00:43Z", r"A1-R2 (\d+\.\d+)\)")
    d1 = _post_num(g, "DB", "08:00:43Z", r"\*\*D1 in all:\*\* (\d+\.\d+)")
    return res + a1r2 + d1


def _rev_total(g):
    """S11's total: the stages, decoder's on-no-counter and scout-and-main estimates, and the small-work allowance
    less D1's analysis (which D1's 28.42 already holds)."""
    nc = _post_num(g, "DB", "08:00:43Z", r"decoder, on no counter \[estimate\] \| (\d+\.\d+)")
    sm = _post_num(g, "DB", "08:00:43Z", r"scout and main \[estimate\][^|]*\| (\d+\.\d+)")
    sw = _post_num(g, "DB", "08:00:43Z", r"small work: its (\d+\.\d+) allowance")
    an = _post_num(g, "DB", "08:00:43Z", r"small work: its [\d.]+ allowance, of which D1's analysis, labels and tables used (\d+\.\d+)")
    return _rev_stages(g) + nc + sm + (sw - an)


# D1 (draft 9): the ledger's arithmetic on D1's files and on the revision's compute (rows V82, V83, V85, V87, V89, V93)
DERIVED.update({
    "V79": [("D1R cells: the sum of N", lambda g: sum(g.all("D1R", "cells>*>N")))],
    "V82a": [("D1-4e's table: rows done by workers 0 and 1 at the restart",
              lambda g: _decl_num(g, "D1-4e", r"\| 0 \| (\d+) of 1,250") + _decl_num(g, "D1-4e", r"\| 1 \| (\d+) of 1,250")),
             ("D1-4: rows done by workers 0 and 1 at the stops of 13 October",
              lambda g: _decl_num(g, "D1-4", r"Worker 0: (\d+) of 1,250") + _decl_num(g, "D1-4", r"Worker 1: (\d+) of 1,250"))],
    "V83": [("D1R audit.all: decision_changed_after_first_fire / fired",
             lambda g: g.one("D1R", "audit>all>decision_changed_after_first_fire") / g.one("D1R", "audit>all>fired"))],
    "V85": [("D1R cells: the sum of N over %s's cells" % s, (lambda s: lambda g: sum(
        g.all("D1R", "cells>%s|*>N" % s)))(s)) for s in ("B", "D", "C_low", "C_high")]
           + [("D1R cells: the sum of N", lambda g: sum(g.all("D1R", "cells>*>N")))],
    "V87": [("D1B by_round.%s.cells: (N_B + N_D) / 80,000, the band and discordant share" % r,
             (lambda r: lambda g: _d1_N(g, r, ("B", "D")) / g.one("D1B", "by_round>%s>population_weighted>mps_vs_paper>N" % r))(r))
            for r in ("10", "30", "50")]
           + [("D1B by_round.%s.cells: N_B + N_D" % r, (lambda r: lambda g: _d1_N(g, r, ("B", "D")))(r)) for r in ("10", "30", "50")]
           + [("D1R agreement.mps_vs_paper: (B + D) disagreements", lambda g: g.one("D1R", "agreement>mps_vs_paper>B>disagree")
               + g.one("D1R", "agreement>mps_vs_paper>D>disagree"))],
    "V89": [("D1L labels.%s: ln(1 + g5) - ln(1 + g3), g3 = V2D3 census_growth.g3 (%s)" % (rd, nm),
             (lambda rd, nm: lambda g: math.log1p(_d1_g5(g, rd, nm)) - math.log1p(g.one("V2D3", "census_growth>g3")))(rd, nm))
            for rd in ("A|cells", "A|pooled") for nm in ("point", "lo", "hi")],
    "V93": [("S11's basis: RB 01:57Z (R1 + R2 + R4) + DB 08:00:43Z (A1-R2, D1 in all)", _rev_stages),
            ("S11's total: the stages + on no counter + scout and main + (small work - D1's analysis)", _rev_total)],
})


def _d1_corr_median(g, rule, var):
    return (g.one("D1R", "rules>%s>%s>g5_correction_only_q025_q50_q975>1" % (rule, var))
            - g.one("D1R", "rules>%s>base>g5>g" % rule))


def _d1_width_ratio(g, printed):
    """The primary reading's interval of g5 with shot noise against the headline's: stored ends, or the ends as
    printed (to 0.01 points)."""
    lo, hi = g.all("D1L", "labels>A|cells>corrected_g5_ci95_with_shot_noise>*")
    blo, bhi = g.all("D1R", "rules>A>base>g5>ci95>*")
    if printed:
        lo, hi, blo, bhi = (round(100 * x, 2) for x in (lo, hi, blo, bhi))
    return (hi - lo) / (bhi - blo)


def _dpj(g, name):
    for s in g.src.load(KEYMAP["DPJ"][0])["scenarios"]:
        if s["name"] == name:
            return s
    raise KeyError(name)


# draft 9.1: the ledger's arithmetic for the fresh-eyes reading of draft 9 (rows V97, V98 and V100-V102)
DERIVED.update({
    "V97": [("D1R rules.%s.%s: the median of g5 from the correction alone less rules.%s.base.g5.g" % (r, v, r),
             (lambda r, v: lambda g: _d1_corr_median(g, r, v))(r, v))
            for r in ("A", "none") for v in ("posterior_diff_cells", "posterior_diff_pooled")],
    "V98": [("D1R rules.A.posterior_diff_pooled.g5_with_shot_noise_q025_q50_q975[1], V2D3 census_growth.g3: "
             "ln(1+g5) - ln(1+g3)",
             lambda g: math.log1p(g.one("D1R", "rules>A>posterior_diff_pooled>g5_with_shot_noise_q025_q50_q975>1"))
             - math.log1p(g.one("V2D3", "census_growth>g3")))],
    "V100": [("D1L labels.A|cells.corrected_g5_ci95_with_shot_noise against D1R rules.A.base.g5.ci95: the ratio "
              "of the widths", lambda g: _d1_width_ratio(g, False)),
             ("the same ratio from the ends as printed (to 0.01 points)", lambda g: _d1_width_ratio(g, True))],
    "V101": [("D1-4: rows done by workers 0 and 1 at the stops of 13 October",
              lambda g: _decl_num(g, "D1-4", r"Worker 0: (\d+) of 1,250") + _decl_num(g, "D1-4", r"Worker 1: (\d+) of 1,250")),
             ("D1R sample: mps_done, less the rows done at the stops of 13 October (D1-4)",
              lambda g: g.one("D1R", "sample>mps_done") - _decl_num(g, "D1-4", r"Worker 0: (\d+) of 1,250")
              - _decl_num(g, "D1-4", r"Worker 1: (\d+) of 1,250"))],
    "V102": [("DPJ scenarios '(a) current allocation x2': cost_core_hours mps + sparse",
              lambda g: sum(_dpj(g, "(a) current allocation x2")["cost_core_hours"].values())),
             ("DPJ scenarios '(c) adverse sides, +250': cost_core_hours mps + sparse",
              lambda g: sum(_dpj(g, "(c) adverse sides, +250")["cost_core_hours"].values())),
             ("DPJ scenarios '(c) adverse sides, +50': cost_core_hours mps + sparse",
              lambda g: sum(_dpj(g, "(c) adverse sides, +50")["cost_core_hours"].values()))],
})


# draft 9.1, corrected (9.1b): main's rule (row V107), the projections' compute (V108) and scout's compute in
# S11's total (V93, V94, V109)
def _headline_width(g):
    """The headline's width, from D1-8e's design of 6 core-hours: its synthetic width over that width's multiple
    of the headline's."""
    s = g.src.load(KEYMAP["DPR"][0])["designs"][6]["synthetic"]
    return s["A_cells_width"] / s["A_cells_width_x_headline"]


def _proj_compute(g):
    """D1-8's compute (decoder's post of 11:26:06Z) and D1-8c's and D1-8e's (12:14:56Z), in core-hours."""
    return (_post_num(g, "DB", "11:26:06Z", r"\*\*Compute\*\* \[measured\]\. (\d+\.\d+) core-hours")
            + _post_num(g, "DB", "12:14:56Z", r"so (\d+\.\d+) in all"))


def _scout_line_91b(g):
    """S11's line for the text's builds and checks and the entry point's runs: draft 9's 0.66 (decoder's post of
    08:00:43Z) and scout's compute since 22:54Z on 23 October ([SCPU])."""
    return (_post_num(g, "DB", "08:00:43Z", r"scout and main \[estimate\][^|]*\| (\d+\.\d+)")
            + g.one("SCPU", "since_cutoff>core_hours"))


def _rev_total_91b(g):
    """S11's total after draft 9.1b: draft 9's, with scout's compute since 22:54Z on 23 October added."""
    return _rev_total(g) + g.one("SCPU", "since_cutoff>core_hours")


_D91B_LINE = ("S11's scout line, draft 9.1b: 0.66 + scout's compute since 22:54Z on 23 October ([SCPU])", _scout_line_91b)
_D91B_TOTAL = ("S11's total, draft 9.1b: draft 9's + scout's compute since 22:54Z on 23 October ([SCPU])", _rev_total_91b)
_D91B_PROJ = ("DB 11:26:06Z (D1-8) + DB 12:14:56Z (D1-8c and D1-8e): the projections' compute", _proj_compute)
# (V93 and V94 take scout's compute from here rather than citing [SCPU], whose other values would meet their
# numbers by chance)
_D91B_Y = ("SCPU since_cutoff.core_hours: scout's compute since 22:54Z on 23 October",
           lambda g: g.one("SCPU", "since_cutoff>core_hours"))
DERIVED.update({
    "V107": [("DPR designs.6.synthetic: A_cells_width / A_cells_width_x_headline, the headline's width", _headline_width),
             ("twice the headline's width, main's bound", lambda g: 2 * _headline_width(g))],
    "V108": [_D91B_PROJ],
    "V109": [_D91B_LINE, _D91B_TOTAL, ("S11's total, draft 9.1", _rev_total)],
    "V93": DERIVED["V93"] + [_D91B_TOTAL, _D91B_LINE, _D91B_PROJ, _D91B_Y],
    "V94": [_D91B_LINE, _D91B_PROJ, _D91B_Y],
})


# draft 9.2: D1-9, the one-off extension of D1 (rows V110-V119): D1-9's own counts as D1 u D1-9's less D1's,
# D1 u D1-9's widths, corrections at the medians and Delta, and the revision's compute with D1-9's
def _d19_diff(g, path):
    return g.one("D1XR", path) - g.one("D1R", path)


def _d1x_corr_median(g, rule, var):
    return (g.one("D1XR", "rules>%s>%s>g5_correction_only_q025_q50_q975>1" % (rule, var))
            - g.one("D1XR", "rules>%s>base>g5>g" % rule))


def _d1x_width(g, rd):
    lo, hi = g.all("D1XL", "labels>%s>corrected_g5_ci95_with_shot_noise>*" % rd)
    return hi - lo


def _d1x_width_ratio(g, printed):
    """D1 u D1-9's primary interval of g5 with shot noise against the headline's: stored ends, or the ends as
    printed (to 0.01 points)."""
    lo, hi = g.all("D1XL", "labels>A|cells>corrected_g5_ci95_with_shot_noise>*")
    blo, bhi = g.all("D1XR", "rules>A>base>g5>ci95>*")
    if printed:
        lo, hi, blo, bhi = (round(100 * x, 2) for x in (lo, hi, blo, bhi))
    return (hi - lo) / (bhi - blo)


def _headline_width_printed(g):
    """The headline's 95% CI of g5 as printed, [4.23, 9.09]%: its width in points."""
    blo, bhi = g.all("D1XR", "rules>A>base>g5>ci95>*")
    return round(100 * bhi, 2) - round(100 * blo, 2)


def _d1x_delta(g, rd, nm):
    lab = g.src.load(KEYMAP["D1XL"][0])["labels"][rd]
    v = lab["corrected_g5"] if nm == "point" else lab["corrected_g5_ci95_with_shot_noise"][0 if nm == "lo" else 1]
    return math.log1p(v) - math.log1p(g.one("V2D3", "census_growth>g3"))


def _post_sum(g, key, time_z, regex):
    """The sum of the numbers that a regular expression's groups take from one board post."""
    txt = board_scope(g.src.load(KEYMAP[key][0]), time_z)
    m = re.search(regex, txt or "")
    if not m:
        raise KeyError("%s %s: %s" % (key, time_z, regex))
    return sum(float(x.replace(",", "")) for x in m.groups())


def _d19_runs(g):
    """D1-9's runs in all, by decoder's counters (its post of 16:47:51Z), in core-hours."""
    return _post_num(g, "DB", "16:47:51Z", r"\*\*D1-9's runs in all:\*\* (\d+\.\d+)")


def _d19_small_work(g):
    """D1-9's work from the small-work allowance: the draw and the analysis after the runs (16:47:51Z) and the
    selection script's synthetic tests (15:01:22Z), in core-hours."""
    return (_post_num(g, "DB", "16:47:51Z", r"\*\*The draw:\*\* \d+ s, about (\d+\.\d+)")
            + _post_num(g, "DB", "16:47:51Z", r"\*\*The post-run work\*\* used about (\d+\.\d+)")
            + _post_num(g, "DB", "15:01:22Z", r"the synthetic tests about (\d+\.\d+) core-hours"))


_D92_DIFFS = [("D1XR %s less D1R's: D1-9's own" % p.replace(">", "."), (lambda p: lambda g: _d19_diff(g, p))(p))
             for p in ("sample>mps_done", "sample>mps_resolved", "sample>mps_done_with_rung_errors",
                       "sample>mps_done_with_nan_rungs", "audit>all>audited", "audit>all>fired",
                       "audit>all>decision_changed_after_first_fire", "agreement>mps_vs_aux>overall>disagree",
                       "agreement>mps_vs_paper>overall>disagree")]
DERIVED.update({
    "V110": [("D1XS sides_d1_9: the sum of n, D1-9's shots", lambda g: sum(g.all("D1XS", "sides_d1_9>*>n")))],
    "V111": _D92_DIFFS,
    "V112": _D92_DIFFS + [("D1XR rules.A.estimate_diff.cells.C_high|50.right.n less D1R's",
                           lambda g: _d19_diff(g, "rules>A>estimate_diff>cells>C_high|50>right>n"))],
    "V113": [("D1XR agreement.aux_vs_paper_in_sample: B + D aux_differs",
              lambda g: g.one("D1XR", "agreement>aux_vs_paper_in_sample>B>aux_differs")
              + g.one("D1XR", "agreement>aux_vs_paper_in_sample>D>aux_differs"))],
    "V114": [("D1XR rules.A.posterior_diff_cells: the median of g5 from the correction alone less rules.A.base.g5.g",
              lambda g: _d1x_corr_median(g, "A", "posterior_diff_cells")),
             ("D1XL labels.A|cells.corrected_g5_ci95_with_shot_noise: the width", lambda g: _d1x_width(g, "A|cells")),
             ("D1XL labels.A|cells.corrected_g5_ci95_with_shot_noise against D1XR rules.A.base.g5.ci95: the ratio of "
              "the widths", lambda g: _d1x_width_ratio(g, False)),
             ("the same ratio from the ends as printed (to 0.01 points)", lambda g: _d1x_width_ratio(g, True)),
             ("D1XR rules.A.base.g5.ci95: the headline's width from the ends as printed", _headline_width_printed),
             ("D1's ratio (D1L, D1R; V100)", lambda g: _d1_width_ratio(g, False))],
    "V114a": [("D1XL labels.%s: ln(1 + g5) - ln(1 + g3), g3 = V2D3 census_growth.g3 (%s)" % (rd, nm),
               (lambda rd, nm: lambda g: _d1x_delta(g, rd, nm))(rd, nm))
              for rd in ("A|cells", "A|pooled") for nm in ("point", "lo", "hi")]
             + [("D1XR rules.A.posterior_diff_pooled.g5_with_shot_noise_q025_q50_q975[1], V2D3 census_growth.g3: "
                 "ln(1+g5) - ln(1+g3)",
                 lambda g: math.log1p(g.one("D1XR", "rules>A>posterior_diff_pooled>g5_with_shot_noise_q025_q50_q975>1"))
                 - math.log1p(g.one("V2D3", "census_growth>g3")))],
    "V115": [("D1XR rules.A.posterior_diff_pooled: the median of g5 from the correction alone less rules.A.base.g5.g",
              lambda g: _d1x_corr_median(g, "A", "posterior_diff_pooled"))],
    "V116": [("D1XR rules.none.posterior_diff_cells: the median of g5 from the correction alone less "
              "rules.none.base.g5.g", lambda g: _d1x_corr_median(g, "none", "posterior_diff_cells"))],
    "V117": [("D1XR rules.none.posterior_diff_pooled: the median of g5 from the correction alone less "
              "rules.none.base.g5.g", lambda g: _d1x_corr_median(g, "none", "posterior_diff_pooled"))],
    "V119": [("DB 16:47:51Z: D1-9's runs in all", _d19_runs),
             ("DB 16:47:51Z: D1-9's MPS, the sum of its three workers",
              lambda g: _post_sum(g, "DB", "16:47:51Z", r"worker 2 (\d+\.\d+), worker 3 (\d+\.\d+), worker 4 (\d+\.\d+)\)")),
             ("DB 16:47:51Z: D1-9's sparse, the sum of its three workers",
              lambda g: _post_sum(g, "DB", "16:47:51Z", r"sparse:\*\* [\d.]+ \((\d+\.\d+), (\d+\.\d+) and (\d+\.\d+)\)")),
             ("DB 16:47:51Z and 15:01:22Z: D1-9's draw, analysis and synthetic tests, from the small-work allowance",
              _d19_small_work),
             ("S11's basis before D1-9: the five analyses (V93)", _rev_stages),
             ("S11's six analyses: the five (V93) + D1-9's runs", lambda g: _rev_stages(g) + _d19_runs(g)),
             ("S11's total, draft 9.2: draft 9.1b's + D1-9's runs", lambda g: _rev_total_91b(g) + _d19_runs(g)),
             _D91B_TOTAL, _D91B_Y],
})


# draft 9.3: the Monte Carlo precision of the labels' interval ends (V120), where D1-9's shots went (V121) and
# scout's compute from 13:45Z on 24 October to draft 9.3's completion (V122, [SCPU2])
def _mc_factor(g):
    """The Monte Carlo SE of the 2.5% (or 97.5%) quantile of n draws as a share of the posterior's SD, by a normal
    approximation: sqrt(p (1 - p) / n) / phi(z), n = D1XR rules.A.posterior_diff_pooled.draws."""
    from statistics import NormalDist
    nd = NormalDist()
    return math.sqrt(0.025 * 0.975 / g.one("D1XR", "rules>A>posterior_diff_pooled>draws")) / nd.pdf(nd.inv_cdf(0.975))


def _mc_lower(g, ref):
    """(the lower end, its Monte Carlo SE) of a stored 95% interval of D1XL, the posterior's SD taken as the
    interval's width / (2 z)."""
    from statistics import NormalDist
    lo, hi = g.all("D1XL", ref + ">*")
    return lo, _mc_factor(g) * (hi - lo) / (2 * NormalDist().inv_cdf(0.975))


_D93_ENDS = (("the pooled correction's lower end, rule A", "labels>A|pooled>correction_ci95"),
             ("the pooled correction's lower end, no exclusion", "labels>none|pooled>correction_ci95"),
             ("the primary reading's lower end of g5", "labels>A|cells>corrected_g5_ci95_with_shot_noise"))


def _scpu2_window(g):
    return g.one("SCPU2", "window>core_hours_unrounded")


def _d93_line(g):
    """S11's scout line, draft 9.3, the sum of its printed parts (each to 0.01): draft 9's 0.66 (decoder's post of
    08:00:43Z), [SCPU]'s since_cutoff and [SCPU2]'s window."""
    return (round(_post_num(g, "DB", "08:00:43Z", r"scout and main \[estimate\][^|]*\| (\d+\.\d+)"), 2)
            + round(g.one("SCPU", "since_cutoff>core_hours"), 2) + round(_scpu2_window(g), 2))


def _d93_total(g):
    """S11's total, draft 9.3, the sum of its printed parts: draft 9.2's (V119) and [SCPU2]'s window, each to 0.01."""
    return round(_rev_total_91b(g) + _d19_runs(g), 2) + round(_scpu2_window(g), 2)


DERIVED.update({
    "V120": ([("the quantile's level, 2.5%", lambda g: 0.025), ("the quantile's level, 97.5%", lambda g: 0.975),
              ("z = the normal's 97.5% quantile", lambda g: __import__("statistics").NormalDist().inv_cdf(0.975)),
              ("sqrt(0.025 x 0.975 / n) / phi(z), n = D1XR rules.A.posterior_diff_pooled.draws", _mc_factor)]
             + [("%s: its Monte Carlo SE (D1XL %s)" % (nm, ref), (lambda ref: lambda g: _mc_lower(g, ref)[1])(ref))
                for nm, ref in _D93_ENDS]
             + [("%s: in Monte Carlo SEs above 0 (D1XL %s)" % (nm, ref),
                 (lambda ref: lambda g: _mc_lower(g, ref)[0] / _mc_lower(g, ref)[1])(ref)) for nm, ref in _D93_ENDS]),
    "V121": [("D1XD design.sides.C_high|*: the sum of n, the extension's shots on C_high's six sides",
              lambda g: sum(g.all("D1XD", "design>sides>C_high|*>n"))),
             ("D1XD design.sides: the sum of n, the extension's shots", lambda g: sum(g.all("D1XD", "design>sides>*>n")))],
    "V122": [("DB 08:00:43Z: S11's scout line of draft 9, 0.66",
              lambda g: _post_num(g, "DB", "08:00:43Z", r"scout and main \[estimate\][^|]*\| (\d+\.\d+)")),
             _D91B_Y,
             ("S11's scout line, draft 9.3: 0.66 + [SCPU]'s 0.20 + [SCPU2]'s window, as printed", _d93_line),
             ("S11's total, draft 9.2 (V119): draft 9.1b's + D1-9's runs", lambda g: _rev_total_91b(g) + _d19_runs(g)),
             ("S11's total, draft 9.3: draft 9.2's + [SCPU2]'s window, as printed", _d93_total)],
})

# draft 9.3: values L4 tries at one scale before a row's cited keys, where a plain match meets another value of
# the same key first: V117's +0.04 points is its lower end 0.000374 x 100, and also its upper end 0.0374 x 1
DERIVED_FIRST = {
    "V117": [("D1XL labels.none|pooled.correction_ci95.%d" % i, 100.0,
              (lambda i: lambda g: g.one("D1XL", "labels>none|pooled>correction_ci95>%d" % i))(i)) for i in (0, 1)],
}


# Submission, section 27 (rows U1-U33): the levels of the intervals, and the arithmetic of rows U21-U33
_CELLS = "runs>A|cells|draws100000_a0.5>"


def _m_cut(g, key, path):
    """1 - 1/(1 + m): the share of the errors that a refit with relative change m in the errors removes."""
    return 1 - 1 / (1 + g.one(key, path))


def _u29_ratio(g, printed):
    g5, g3 = g.one("SDF", "gaps_W5_entry7>libra>g5"), g.one("SDF", "gaps_W5_entry7>libra>g3")
    return round(100 * g5, 2) / round(100 * g3, 2) if printed else g5 / g3


def _u33_ratio(g, printed):
    """The per-cell g5 interval of the 10^5 draws against the headline's (D1XR rules.A.base.g5.ci95): stored or printed ends."""
    lo, hi = g.one("SB4", _CELLS + "g5_with_shot_noise>q2.5"), g.one("SB4", _CELLS + "g5_with_shot_noise>q97.5")
    blo, bhi = g.all("D1XR", "rules>A>base>g5>ci95>*")
    if printed:
        lo, hi, blo, bhi = (round(100 * x, 2) for x in (lo, hi, blo, bhi))
    return (hi - lo) / (bhi - blo)


def _holm_libra(g):
    """Libra's Holm step-down adjusted p over the six decoders' patch-clustered growth p-values (R3, rule A, two-sided t; V9)."""
    ps = {dec: d["ruleA"]["patch_cluster"]["p_two_sided_t"] for dec, d in g.src.load(KEYMAP["R3"][0])["decoders"].items()
          if "ruleA" in d and "patch_cluster" in d["ruleA"]}
    order = sorted(ps, key=ps.get)
    adj, run = {}, 0.0
    for i, dec in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[dec]))
        adj[dec] = run
    return adj["libra"]


_LEVEL = ("the interval's level, 97.5% (LEVELS in sub_b2_b4_summary.py)", lambda g: 97.5)
DERIVED.update({
    "U1": [_LEVEL],
    "U5": [_LEVEL],
    "U13": [("R3 decoders.*.ruleA.patch_cluster.p_two_sided_t: Holm's step-down over the six decoders, Libra's adjusted p", _holm_libra)],
    "U21": [("AM3 P3_calibration_ML_rl_d3.pooled: n / leaves, the shots per run", lambda g: g.one("AM3", "P3_calibration_ML_rl_d3>pooled>n") / g.one("AM3", "P3_calibration_ML_rl_d3>pooled>leaves")),
            ("CL3: the ML.rl leaves (runs) at d = 3", lambda g: _cl3(g, False)),
            ("the runs x the shots per run", lambda g: _cl3(g, False) * g.one("AM3", "P3_calibration_ML_rl_d3>pooled>n") / g.one("AM3", "P3_calibration_ML_rl_d3>pooled>leaves")),
            ("the same in millions", lambda g: _cl3(g, False) * g.one("AM3", "P3_calibration_ML_rl_d3>pooled>n") / g.one("AM3", "P3_calibration_ML_rl_d3>pooled>leaves") / 1e6)],
    "U24": [("F1 primary_m_D.pooled.rel: 1 - 1/(1 + m)", lambda g: _m_cut(g, "F1", "primary_m_D>pooled>rel"))],
    "U26": [("EX heldout.Dm.m_X.rel: 1 - 1/(1 + m)", lambda g: _m_cut(g, "EX", "heldout>Dm>m_X>rel"))],
    "U29": [("SDF gaps_W5_entry7.libra: g5 / g3", lambda g: _u29_ratio(g, False)),
            ("the same ratio from g5 and g3 as printed (to 0.01 points)", lambda g: _u29_ratio(g, True))],
    "U33": [("SB4 g5_with_shot_noise (per cell, 10^5 draws) against D1XR rules.A.base.g5.ci95: the ratio of the widths", lambda g: _u33_ratio(g, False)),
            ("the same ratio from the ends as printed (to 0.01 points)", lambda g: _u33_ratio(g, True)),
            ("D1XL labels.A|cells against D1XR rules.A.base.g5.ci95: the plan's ratio (V114)", lambda g: _d1x_width_ratio(g, False))],
})


# submission: U13's 0.058 is Holm's adjusted p for Libra, which V9 (cited for it) also gives; the plain match would meet
# another stored 0.058 first
DERIVED_FIRST["U13"] = [("R3 decoders.*.ruleA.patch_cluster.p_two_sided_t: Holm's step-down, Libra's adjusted p", 1.0, _holm_libra)]

# Q11's sums: M20's printed items (the ends of its ranges and its single values, 12.84 pending being left out, as M20's
# 'in all' does) and Q10's 9.65
_M20_LOW = 38.9 + 7.2 + 31.7 + 1.2 + 19.81 + 2.10 + 2.24 + 8.49 + 2.12 + 0.48 + 27.47 + 0.5 + 0.24 + 82.85 + 0.85 + 3.86 + 1.8
_M20_HIGH = 53.4 + 7.2 + 54.6 + 2.1 + 19.81 + 2.10 + 2.24 + 8.49 + 2.12 + 0.48 + 27.47 + 0.5 + 0.24 + 82.85 + 0.85 + 3.86 + 1.8
DERIVED.update({"W%d" % i: [_LEVEL] for i in (1, 2, 4, 5, 6)})
DERIVED.update({
    "W20": [("the ceiling of u x 10,000 shots for u = %s%%" % u, (lambda u: lambda g: float(math.ceil(round(u * 1e4, 9))))(u / 100))
            for u in (0.097, 0.129, 0.271)]
           + [("u x 10,000 shots for u = %s%%" % u, (lambda u: lambda g: u / 100 * 1e4)(u)) for u in (0.097, 0.129, 0.271)]
           + [("the shots per run", lambda g: 10000.0)],
    "W21": [("Table S13: R_conf = 721/199.0 (ML(T-hat)) less 675/204.0 (ML(RL DEM))", lambda g: 721 / 199.0 - 675 / 204.0),
            ("Table S13: 721/199.0", lambda g: 721 / 199.0), ("Table S13: 675/204.0", lambda g: 675 / 204.0)],
})
DERIVED.update({
    "Q11": [("M20's items, lower ends (d = 3 38.9, fits 7.2, d = 5 31.7, d = 7 1.2, K2 19.81 + 2.10, entry 13 2.24, F1 8.49, V2 2.12, "
             "V0 0.48, mech 27.47, in-sample 0.5, PR3 0.24 + 82.85, reservoir 0.85 + 3.86 + 1.8)", lambda g: _M20_LOW),
            ("M20's items, upper ends (d = 3 53.4, d = 5 54.6, d = 7 2.1, the rest as above)", lambda g: _M20_HIGH),
            ("M20's lower sum + Q10's 9.65", lambda g: _M20_LOW + 9.65),
            ("M20's upper sum + Q10's 9.65", lambda g: _M20_HIGH + 9.65)],
})


def derived_first(g, rname, tk):
    """('PASS', detail) when one of DERIVED_FIRST's values for the row (its id exactly) meets the token at its
    scale, else (None, '')."""
    for desc, sc, fn in DERIVED_FIRST.get(rname, []):
        try:
            val = fn(g)
        except Exception as e:  # noqa: BLE001 - reported; the row's cited keys are tried next
            say("ERROR L4 %s: %s not formed (%s)" % (rname, desc, e))
            continue
        if abs(val * sc - tk.value) <= tk.half * (1 + 1e-9) + 1e-12 * abs(tk.value):
            return "PASS", "key [%s] %.10g ×%g (the scale fixed, tried first)" % (desc, val, sc)
    return None, ""


def _d1_g5(g, rd, nm):
    lab = g.src.load(KEYMAP["D1L"][0])["labels"][rd]
    return lab["corrected_g5"] if nm == "point" else lab["corrected_g5_ci95_with_shot_noise"][0 if nm == "lo" else 1]


def derived_for(g, rname):
    out = []
    for k, items in DERIVED.items():
        # a key applies to its row and to rows that continue its id with a letter (V114a), not with a digit
        # (draft 9.3: V12's values are not V120's)
        if rname == k or (rname.startswith(k) and not (k[-1:].isdigit() and rname[len(k):len(k) + 1].isdigit())):
            for desc, fn in items:
                try:
                    out.append((fn(g), desc))
                except Exception as e:  # noqa: BLE001 - a missing key is reported, not fatal
                    out.append((None, "%s: not formed (%s)" % (desc, e)))
    return out


def check_ledger(src, ledger_text, results):
    rows, keyrows = ledger_rows(ledger_text)
    check_inputs_md5(src, keyrows, results)
    getter = _Get(src)
    rowsrc = {}
    for _sec, rid, d in rows:
        if rid:
            rowsrc[rid] = " ; ".join(d.get(c, "") for c in SRC_COLS if c in d)
    for sec, rid, d in rows:
        srccell = " ; ".join(d.get(c, "") for c in SRC_COLS if c in d)
        label = d.get("label", "")
        if "value; label" in d and ";" in d["value; label"]:
            label = label + " " + d["value; label"].rsplit(";", 1)[1]
        try:
            specs, lit, via = parse_source_cell(src, srccell, rowsrc)
        except Exception as e:  # a malformed cell must not stop the run
            specs, lit, via = [], False, []
            say("ERROR L4 %s: source cell not parsed (%s)" % (rid or sec[:20], e))
        cands = Candidates(src, specs) if specs else None
        nc_row = bool(NOT_COVERED_LABELS.search(label)) or lit
        rname = rid or ("%s: %s" % (sec.split(".")[0], (d.get("number") or "")[:40]))
        for col in NUM_COLS:
            if col not in d:
                continue
            cell = d[col]
            if col == "value; label" and ";" in cell:
                cell = cell.rsplit(";", 1)[0]
            for tk in tokens(cell):
                if tk.kind == "context":
                    results.append(("L4", "context", rname, tk.text))
                    continue
                st, det = derived_first(getter, rname, tk)
                if st != "PASS":
                    st, det = (cands.match(tk, allow_file=False, allow_text=False) if cands else (None, ""))
                if st != "PASS":
                    for val, desc in derived_for(getter, rname):
                        if val is None:
                            continue
                        for sc in (1.0, 100.0):
                            if abs(val * sc - tk.value) <= tk.half * (1 + 1e-9) + 1e-12 * abs(tk.value):
                                st, det = "PASS", "computed [%s] %.10g ×%g" % (desc, val, sc)
                                break
                        if st == "PASS":
                            break
                if st != "PASS" and cands:
                    st2, det2 = cands.match(tk)
                    if st2 == "PASS" or st is None:
                        st, det = st2, det2
                if st is None:
                    if not specs:
                        st, det = "NOT COVERED", "no result file cited" + (" (reported)" if lit else "")
                    elif nc_row:
                        st, det = "NOT COVERED", "label: %s" % (label.strip()[:60] or "literature")
                    else:
                        st, det = "UNRESOLVED", "not at the cited keys: %s" % ", ".join(sorted({s.key for s in specs}))
                results.append(("L4", st, rname, tk.text, det.split(" [")[0] if st == "PASS" else ""))
                say("%-11s L4 %s: %s  %s" % (st, rname, tk.text, det))


# ------------------------------------------------------------------------------------------------ L1, L2

def run_child(args, record, logf, root):
    cmd = [sys.executable, "-I", "-B", THIS] + args[:1] + [record] + args[1:]
    t0 = time.time()
    with open(logf, "w") as lf:
        r = subprocess.run(cmd, cwd=root, stdout=lf, stderr=subprocess.STDOUT)
    return r.returncode, time.time() - t0


def layer1(root, out, results, reads):
    regen_dir = os.path.join(out, "regenerated")
    os.makedirs(regen_dir, exist_ok=True)
    for key, script, args in REGEN:
        rel_out = KEYMAP[key][0]
        newf = os.path.join(regen_dir, os.path.basename(rel_out))
        a = [x.replace("{OUT}", newf) for x in args]
        rec = os.path.join(out, "records", key + ".json")
        os.makedirs(os.path.dirname(rec), exist_ok=True)
        rc, sec = run_child(["--child", script] + a, rec, os.path.join(out, "logs", key + ".log"), root)
        reads[key] = rec
        if rc != 0 or not os.path.exists(newf):
            results.append(("L1", "FAIL", key, "script exited %d" % rc))
            say("FAIL  L1 [%s] %s exited %d after %.0f s (log: %s)" % (key, script, rc, sec, os.path.join(out, "logs", key + ".log")))
            continue
        diffs, stats = deep_compare(json.load(open(rel_out)), json.load(open(newf)))
        if diffs:
            results.append(("L1", "FAIL", key, "%d differences" % len(diffs)))
            say("FAIL  L1 [%s] %s: %d differences against %s (first: %s)" % (key, script, len(diffs), rel_out, "; ".join(diffs[:3])))
        else:
            results.append(("L1", "PASS", key, "%d numbers" % stats["numbers"]))
            say("PASS  L1 [%s] %s -> %s equals %s: %d numbers, largest relative difference %.1e (%.0f s)"
                % (key, script, os.path.basename(newf), rel_out, stats["numbers"], stats["max_rel"], sec))
    return regen_dir


def compare_npz(a_path, b_path):
    """(differences, number of values) of two npz files: the same arrays, floats to a relative 1e-9, the rest equal."""
    import numpy as np
    a, b = np.load(a_path), np.load(b_path)
    diffs, n = [], 0
    if sorted(a.files) != sorted(b.files):
        diffs.append("arrays only in %s: %s" % ("stored" if len(a.files) > len(b.files) else "regenerated",
                                                sorted(set(a.files) ^ set(b.files))[:5]))
    for k in sorted(set(a.files) & set(b.files)):
        x, y = a[k], b[k]
        n += x.size
        if x.shape != y.shape or x.dtype != y.dtype:
            diffs.append("%s: shape/dtype %s %s against %s %s" % (k, x.shape, x.dtype, y.shape, y.dtype))
        elif x.dtype.kind in "fc":
            if not np.array_equal(x, y, equal_nan=True):
                d = np.abs(x - y)
                ok = (d <= 1e-9 * np.maximum(np.abs(x), np.abs(y))) | (d <= 1e-12) | (np.isnan(x) & np.isnan(y))
                if not ok.all():
                    diffs.append("%s: %d of %d values differ" % (k, int((~ok).sum()), x.size))
        elif not np.array_equal(x, y):
            diffs.append("%s: values differ" % k)
    return diffs, n


def compare_text(a_path, b_path, skip=lambda ln: False, stop=None):
    """Lines of two texts that differ, leaving out lines that skip() names and everything from the line that stop() names."""
    def lines(p):
        out = []
        for ln in open(p, encoding="utf-8").read().split("\n"):
            if stop and stop(ln):
                break
            if not skip(ln):
                out.append(ln)
        return out
    x, y = lines(a_path), lines(b_path)
    num = re.compile(r"[-+]?\d+\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+[eE][-+]?\d+")

    def same(u, v):
        """Equal as text, with the printed decimals compared to a relative 1e-9 (as the JSON files are)."""
        if u == v:
            return True
        if num.sub("#", u) != num.sub("#", v):
            return False
        a, b = [float(t) for t in num.findall(u)], [float(t) for t in num.findall(v)]
        return len(a) == len(b) and all(p == q or abs(p - q) <= max(1e-9 * max(abs(p), abs(q)), 1e-12) for p, q in zip(a, b))
    d = ["line %d: %r against %r" % (i + 1, (u or "")[:60], (v or "")[:60]) for i, (u, v) in enumerate(zip(x, y)) if not same(u, v)]
    if len(x) != len(y):
        d.append("%d lines against %d" % (len(x), len(y)))
    return d


def link_root(base, links):
    """A folder at base whose files are links to the given paths ({relative path: source}); returns base with a slash."""
    import shutil
    if os.path.isdir(base):
        shutil.rmtree(base)
    for rel, src in links.items():
        dest = os.path.join(base, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        os.symlink(os.path.abspath(src), dest)
    return base.rstrip("/") + "/"


def layer1_submission(root, out, draft, results, reads, regen_dir):
    """The submission's analysis scripts. Order: the three posterior runs, then the scripts that read their draws, then the
    collection of the new numbers from the other outputs."""
    import shutil
    d1dir = os.path.join(regen_dir, "d1_rerun")
    os.makedirs(d1dir, exist_ok=True)

    def run(key, script, args, what):
        rec = os.path.join(out, "records", key + ".json")
        rc, sec = run_child(["--child", script] + args, rec, os.path.join(out, "logs", key + ".log"), root)
        reads[key] = rec
        if rc != 0:
            results.append(("L1", "FAIL", key, "script exited %d" % rc))
            say("FAIL  L1 [%s] %s exited %d after %.0f s (log: %s)" % (key, script, rc, sec, os.path.join(out, "logs", key + ".log")))
        return rc == 0, sec

    def verdict(key, script, what, diffs, n, sec, note=""):
        if diffs:
            results.append(("L1", "FAIL", key, "%d differences" % len(diffs)))
            say("FAIL  L1 [%s] %s: %s: %d differences (first: %s)" % (key, script, what, len(diffs), "; ".join(diffs[:3])))
        else:
            results.append(("L1", "PASS", key, "%d numbers" % n))
            say("PASS  L1 [%s] %s -> %s: %d numbers equal%s (%.0f s)" % (key, script, what, n, note, sec))

    def cmp_json(stored, new, ignore=()):
        diffs, st = deep_compare(json.load(open(stored)), json.load(open(new)), ignore=set(ignore))
        return diffs, st["numbers"], st["max_rel"]

    # the posterior at 2,000 and 100,000 draws, Beta(a, a) priors (sub_d1_posterior.py, the patched copy of rev_d1_analyze.py)
    for key, name, n, a in SUB_D1:
        sdir, snpz = os.path.join(d1dir, name), os.path.join(d1dir, name + ".npz")
        ok, sec = run(key, SUBD + "sub_d1_posterior.py", ["--draws", str(n), "--prior-a", a, "--draws-out", snpz] + D1ARGS + ["--out", sdir], name)
        if not ok:
            continue
        stored = SUBR + "d1_rerun/" + name
        # the stored outputs of the 2,000-draw run were made by an earlier copy of the script (md5 dfacd8cf...), whose only
        # difference is the md5 in its json and report; the folder realscipy2000 holds the run of today's copy
        diffs, nn, mr = cmp_json(stored + "/d1_results.json", os.path.join(sdir, "d1_results.json"), ("script_md5",))
        diffs += ["report: " + d for d in compare_text(stored + "/d1_results.md", os.path.join(sdir, "d1_results.md"),
                                                       skip=lambda ln: ln.startswith("Made "))]
        dn, nv = compare_npz(stored + ".npz", snpz)
        diffs += ["draws: " + d for d in dn]
        verdict(key, SUBD + "sub_d1_posterior.py", "d1_results.json, report and %d stored draws equal %s (script_md5 left out; largest relative difference %.1e)"
                % (nv, stored, mr), diffs, nn + nv, sec)
        if key == "D1A":
            ref = SUBR + "d1_rerun/realscipy2000/d1_results.json"
            d2, n2, m2 = cmp_json(ref, os.path.join(sdir, "d1_results.json"))
            d2 += ["report: " + d for d in compare_text(SUBR + "d1_rerun/realscipy2000/d1_results.md", os.path.join(sdir, "d1_results.md"),
                                                        skip=lambda ln: ln.startswith("Made "))]
            verdict(key + "/realscipy2000", SUBD + "sub_d1_posterior.py", "d1_results.json and report equal %s, made by this script (md5 %s; largest relative difference %.1e)"
                    % (ref, md5_file(SUBD + "sub_d1_posterior.py")[:8], m2), d2, n2, sec)

    # the summaries of the draws: it reads the regenerated draws through a folder of links
    droot = link_root(os.path.join(out, "links_b2_b4"), {SUBR + "d1_rerun/%s.npz" % name: os.path.join(d1dir, name + ".npz")
                                                        for _k, name, _n, _a in SUB_D1 if os.path.exists(os.path.join(d1dir, name + ".npz"))})
    jobs = [("B2B4", "sub_b2_b4_summary.py", "b2_b4_posterior_summary.json", droot)] + [(k, sc, o, "./") for k, sc, o in SUB_SCRIPTS]
    for key, script, outname, rt in jobs:
        newf = os.path.join(regen_dir, outname)
        ok, sec = run(key, SUBD + script, [rt, newf], outname)
        if not ok:
            continue
        diffs, nn, mr = cmp_json(SUBR + outname, newf)
        if key == "C4":  # its printout is stored too
            logd = compare_text(SUBR + "c4_log.txt", os.path.join(out, "logs", key + ".log"))
            diffs += ["printout: " + d for d in logd]
        verdict(key, SUBD + script, "%s equals %s%s (largest relative difference %.1e)" % (outname, SUBR + outname,
                " and its printout equals c4_log.txt" if key == "C4" else "", mr), diffs, nn, sec)

    # the collection: reads the four outputs and the figures' md5s, writes next to them; run on links so that it writes under --out
    figdir = os.path.join(draft, "figs")
    links = {SUBR + o: os.path.join(regen_dir, o) for _k, _s, o, _r in jobs if os.path.exists(os.path.join(regen_dir, o))}
    for f in sorted(os.listdir(figdir)):
        links["manuscript/willow/submission/figs/" + f] = os.path.join(figdir, f)
    crbase = os.path.join(out, "links_collect")
    croot = link_root(crbase, links)
    ok, sec = run("COLLECT", SUBD + "sub_collect_numbers.py", [croot], "new_numbers")
    if ok:
        newj, newm = os.path.join(croot, SUBR, "new_numbers.json"), os.path.join(croot, SUBR, "new_numbers.md")
        diffs, nn, mr = cmp_json(SUBR + "new_numbers.json", newj, ("figures_md5",))
        diffs += ["table: " + d for d in compare_text(SUBR + "new_numbers.md", newm, stop=lambda ln: ln.startswith("## Figures (md5)"))]
        verdict("COLLECT", SUBD + "sub_collect_numbers.py", "new_numbers.json (rows) and new_numbers.md (table) equal the stored files", diffs, nn, sec)
        shutil.copy(newj, os.path.join(regen_dir, "new_numbers.json"))
        # the figures' md5s: stored against the figure files now in <draft>/figs (a record made before a figure was redrawn is stale)
        old, new = json.load(open(SUBR + "new_numbers.json"))["figures_md5"], json.load(open(newj))["figures_md5"]
        stale = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        if stale:
            results.append(("L1", "STALE", "COLLECT", "figures_md5 of %d files" % len(stale)))
            say("STALE L1 [COLLECT] the stored new_numbers.json/.md list md5s for %d of %d figure files that differ from the files now in %s "
                "(the record is older than the figures; its rows are not affected): %s"
                % (len(stale), len(set(old) | set(new)), figdir, ", ".join(stale)))
        else:
            results.append(("L1", "PASS", "COLLECT/figures", "%d md5s" % len(new)))
            say("PASS  L1 [COLLECT] the stored figure md5s equal those of the files in %s (%d)" % (figdir, len(new)))


def render_pdf(path, dpi=150):
    import numpy as np
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(path)
    try:
        return [np.asarray(pdf[i].render(scale=dpi / 72.0).to_pil().convert("RGB")) for i in range(len(pdf))]
    finally:
        pdf.close()


def compare_pdf(new, ref, label, results):
    """A figure's PDF by its rendered pages (the files carry creation times, so their bytes are not compared; md5 recorded)."""
    import numpy as np
    if not os.path.exists(new):
        results.append(("L2", "FAIL", label, "not drawn"))
        say("FAIL  L2 %s: not drawn" % label)
        return
    try:
        a, b = render_pdf(ref), render_pdf(new)
    except Exception as e:  # noqa: BLE001 - a missing renderer or a damaged file is a failed check
        results.append(("L2", "FAIL", label, "pages not rendered: %s" % e))
        say("FAIL  L2 %s: pages not rendered (%s)" % (label, e))
        return
    m_new, m_ref = md5_file(new), md5_file(ref)
    if len(a) != len(b) or any(x.shape != y.shape for x, y in zip(a, b)):
        results.append(("L2", "FAIL", label, "pages differ in number or size"))
        say("FAIL  L2 %s: %d page(s) against the stored %d, or different sizes" % (label, len(b), len(a)))
        return
    nd = sum(int(np.any(x != y, axis=2).sum()) for x, y in zip(a, b))
    if nd == 0:
        results.append(("L2", "PASS", label, "rendered pages identical"))
        say("PASS  L2 %s: %d page(s), %dx%d pixels at 150 dpi identical; file md5 %s, the stored file's %s (%s)"
            % (label, len(a), a[0].shape[1], a[0].shape[0], m_new, m_ref, "bytes identical" if m_new == m_ref else "bytes differ: creation times"))
    else:
        results.append(("L2", "FAIL", label, "%d pixels differ" % nd))
        say("FAIL  L2 %s: %d pixels of the rendered pages differ (md5 %s, the stored file's %s)" % (label, nd, m_new, m_ref))


def layer2_submission(root, out, draft, results, reads):
    figs = os.path.join(out, "figs")
    os.makedirs(figs, exist_ok=True)
    for i, (script, args, made) in enumerate(SUB_FIGS):
        a = [x.replace("{FIGS}", figs) for x in args]
        rec = os.path.join(out, "records", "subfig%d.json" % i)
        rc, sec = run_child(["--child", SUBD + script] + a, rec, os.path.join(out, "logs", "subfig%d.log" % i), root)
        reads["subfig%d" % i] = rec
        if rc != 0:
            say("FAIL  L2 %s exited %d (log %s)" % (script, rc, os.path.join(out, "logs", "subfig%d.log" % i)))
        for name in made:
            compare_png(os.path.join(figs, name + ".png"), os.path.join(draft, "figs", name + ".png"),
                        "%s %s.png (%s)" % (FIG_NUMBER[name], name, script), results)
            compare_pdf(os.path.join(figs, name + ".pdf"), os.path.join(draft, "figs", name + ".pdf"),
                        "%s %s.pdf (%s)" % (FIG_NUMBER[name], name, script), results)


def compare_png(new, draft_png, label, results):
    import numpy as np
    from PIL import Image
    if not os.path.exists(new):
        results.append(("L2", "FAIL", label, "not drawn"))
        say("FAIL  L2 %s: not drawn" % label)
        return
    a = np.asarray(Image.open(draft_png).convert("RGBA"))
    b = np.asarray(Image.open(new).convert("RGBA"))
    core = hashlib.md5(png_core(open(draft_png, "rb").read())).hexdigest()
    newmd5 = hashlib.md5(open(new, "rb").read()).hexdigest()
    if a.shape != b.shape:
        results.append(("L2", "FAIL", label, "size %s against %s" % (b.shape, a.shape)))
        say("FAIL  L2 %s: size %s against the draft's %s" % (label, b.shape[:2], a.shape[:2]))
        return
    nd = int(np.any(a != b, axis=2).sum())
    if nd == 0:
        results.append(("L2", "PASS", label, "pixels identical" + ("; bytes identical" if core == newmd5 else "")))
        say("PASS  L2 %s: %dx%d pixels identical; bytes %s (md5 %s, the draft's without caBX %s)"
            % (label, a.shape[1], a.shape[0], "identical" if core == newmd5 else "differ", newmd5, core))
    else:
        results.append(("L2", "FAIL", label, "%d pixels differ" % nd))
        say("FAIL  L2 %s: %d of %d pixels differ (largest channel difference %d)"
            % (label, nd, a.shape[0] * a.shape[1], int(np.abs(a.astype(int) - b.astype(int)).max())))


def layer2(root, out, draft, regen_dir, results, reads):
    figs = os.path.join(out, "figs")
    os.makedirs(figs, exist_ok=True)
    v2d3 = os.path.join(regen_dir, os.path.basename(KEYMAP["V2D3"][0])) if regen_dir else KEYMAP["V2D3"][0]
    if not os.path.exists(v2d3):
        v2d3 = KEYMAP["V2D3"][0]
    for i, (dname, script, args, made) in enumerate(FIGS):
        a = [x.replace("{FIGS}", figs).replace("{V2D3}", v2d3) for x in args]
        rec = os.path.join(out, "records", "fig%d.json" % i)
        rc, sec = run_child(["--child", script] + a, rec, os.path.join(out, "logs", "fig%d.log" % i), root)
        reads["fig%d" % i] = rec
        if rc != 0:
            say("FAIL  L2 %s: %s exited %d" % (dname, script, rc))
        compare_png(os.path.join(figs, made), os.path.join(draft, "figs", dname), "%s (%s)" % (dname, script), results)
    dfig = os.path.join(figs, "decoder")
    rec = os.path.join(out, "records", "decoder_figs.json")
    rc, sec = run_child(["--child-decoder-figs", KEYMAP["FA"][0], KEYMAP["REP"][0], dfig], rec,
                        os.path.join(out, "logs", "decoder_figs.log"), root)
    reads["decoder_figs"] = rec
    if rc != 0:
        say("FAIL  L2 decoder figures(): exited %d (log %s)" % (rc, os.path.join(out, "logs", "decoder_figs.log")))
    for dname, made in DECODER_FIGS:
        compare_png(os.path.join(dfig, made), os.path.join(draft, "figs", dname),
                    "%s (code/decoder/analyze_willow.py figures())" % dname, results)


# ------------------------------------------------------------------------------------------------ manifest

def write_manifest(root, out, reads, parent_reads, path, draft=DRAFT):
    files, incomplete = {}, []
    for key, rec in reads.items():
        try:
            r = json.load(open(rec))
        except (OSError, ValueError) as e:
            incomplete.append((key, "no record (%s)" % e))
            continue
        if r.get("errors"):
            incomplete.append((key, "%d opens not recorded, the first: %s" % (len(r["errors"]), r["errors"][0])))
        for p in r.get("read", []):
            files.setdefault(p, set()).add(key)
    for p in parent_reads:
        files.setdefault(p, set()).add("L2-L4")
    rootabs = os.path.abspath(root)
    outabs = os.path.abspath(out)
    # the published copy of this manifest, which the ledger cites: a manifest cannot list its own md5
    selfpath = os.path.join(rootabs, draft, "reproduce_inputs.md")
    rows, unseen = [], []
    for p, users in files.items():
        if not p.startswith(rootabs + "/") or p.startswith(outabs + "/") or p == THIS or p == selfpath:
            continue
        if "/__pycache__/" in p:
            continue
        found = os.path.isfile(p)
        for _ in range(3):  # the shared folder can fail a lookup for a moment; retry before giving up
            if found or os.path.isdir(p):
                break
            time.sleep(2)
            found = os.path.isfile(p)
        if not found:
            if not os.path.isdir(p):
                unseen.append((os.path.relpath(p, rootabs), ", ".join(sorted(users))))
            continue
        rel = os.path.relpath(p, rootabs)
        rows.append((rel, os.path.getsize(p), md5_file(p), ", ".join(sorted(users))))
    rows.sort()
    code = [r for r in rows if r[0].startswith("code/")]
    data = [r for r in rows if not r[0].startswith("code/")]
    L = ["# Inputs of `code/scout/willow_reproduce.py`", "",
         "Every file under the workspace root that one run of the entry point read (recorded by an audit hook on",
         "file opens, in the entry point and in each script it ran), with its size and md5 at the run. A deposit that",
         "keeps these files at these relative paths reproduces the run. Made %s by `code/scout/willow_reproduce.py`"
         % time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime()),
         "(md5 %s). 'Read by' names the L1 output key, the figure job, or L2-L4 for the entry point itself (the" % md5_file(THIS),
         "draft's figures, its tables and the ledger, and the files they cite). Boards and notes grow by design, so a",
         "later copy of one can differ from the md5 here; the draft's files are those of the draft that was checked;",
         "every result file and every code file must match. The manifest does not list itself: its published copy,",
         "`%sreproduce_inputs.md`, which the ledger cites, is left out." % draft, "",
         "## Data, results and texts (%d files, %.1f MB)" % (len(data), sum(r[1] for r in data) / 1e6), "",
         "| path | bytes | md5 | read by |", "|---|---|---|---|"]
    L += ["| `%s` | %d | %s | %s |" % r for r in data]
    L += ["", "## Code (%d files)" % (len(code) + 1), "", "| path | bytes | md5 | read by |", "|---|---|---|---|"]
    L += ["| `code/scout/willow_reproduce.py` | %d | %s | the entry point |" % (os.path.getsize(THIS), md5_file(THIS))]
    L += ["| `%s` | %d | %s | %s |" % r for r in code]
    if unseen:
        L += ["", "## Read during the run but not found when this manifest was written (%d)" % len(unseen), "",
              "| path | read by |", "|---|---|"]
        L += ["| `%s` | %s |" % r for r in sorted(unseen)]
        say("WARNING manifest: %d recorded reads not found when the manifest was written: %s"
            % (len(unseen), ", ".join(r[0] for r in sorted(unseen))))
    if incomplete:
        L += ["", "## Incomplete records: this manifest may miss files these jobs read (%d)" % len(incomplete), "",
              "| job | record |", "|---|---|"]
        L += ["| %s | %s |" % (k, v.replace("|", "/")) for k, v in sorted(incomplete)]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    return len(data), len(code), incomplete


# ------------------------------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="reproduce_out/")
    ap.add_argument("--draft", default=DRAFT, help="the version's folder: its figs/, numbers.md and (unless --texts) texts; default %s" % DRAFT)
    ap.add_argument("--texts", default=None, help="folder of the assembled manuscript.md and supplement.md (default: <draft>/final/, else --draft)")
    ap.add_argument("--profile", default=None, choices=("submission", "draft93"),
                    help="default: draft93 if --draft is draft 9.3's folder, else submission")
    ap.add_argument("--table-map", default=None,
                    help="renamed tables for L3: 'ID=Table N.;ID2=supplement:Table S<n>.' or @FILE; IDs are the specifications' "
                         "(Tables 2.-4., the supplement's draft 9.3 numbers such as 'Table S7.', and 'old Table 4')")
    ap.add_argument("--ledger", default=None, help="default <draft>/numbers.md")
    ap.add_argument("--skip", default="", help="layers to skip, e.g. L1,L2 (L3 and L4 then read the stored outputs)")
    ap.add_argument("--manifest", default=None, help="default <out>/reproduce_inputs.md")
    a = ap.parse_args()
    root = os.getcwd()
    if not (os.path.isdir("code/scout") and os.path.isdir("results") and os.path.isdir(a.draft)):
        sys.exit("run from the workspace root (it must hold code/scout/, results/ and %s)" % a.draft)
    profile = a.profile or ("draft93" if os.path.normpath(a.draft) == os.path.normpath(DRAFT_93) else "submission")
    texts = a.texts or (os.path.join(a.draft, "final") if profile == "submission"
                        and os.path.exists(os.path.join(a.draft, "final", "manuscript.md")) else a.draft)
    for d in ("manuscript.md", "supplement.md"):
        if not os.path.exists(os.path.join(texts, d)):
            sys.exit("%s is not in %s; name the folder of the assembled texts with --texts (e.g. %sfinal/)"
                     % (d, texts, DRAFT))
    table_map = parse_table_map(a.table_map)
    try:
        if os.nice(0) < 10:
            os.nice(10 - os.nice(0))
    except OSError:
        pass
    skip = {s.strip().upper() for s in a.skip.split(",") if s.strip()}
    out = a.out
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    parent_reads = set()
    rootabs = os.path.abspath(root)

    def hook(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            mode = args[1]
            if isinstance(mode, str) and not any(c in mode for c in "wax+"):
                p = _absolute(os.fsdecode(args[0]), rootabs)
                if p.startswith(rootabs + "/"):
                    parent_reads.add(p)
    sys.addaudithook(hook)
    t0 = time.time()
    results, reads = [], {}
    say("willow_reproduce.py: root %s, draft %s (profile %s), texts %s, out %s, started %s"
        % (root, a.draft, profile, texts, out, time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime())))
    regen_dir = None
    if "L1" not in skip:
        say("\n== L1: scout's derivation scripts%s, re-run on the stored result files" % (" and the submission's analysis scripts" if profile == "submission" else ""))
        regen_dir = layer1(root, out, results, reads)
        if profile == "submission":
            layer1_submission(root, out, a.draft, results, reads, regen_dir)
    if "L2" not in skip:
        say("\n== L2: figures")
        if profile == "submission":
            layer2_submission(root, out, a.draft, results, reads)
        else:
            layer2(root, out, a.draft, regen_dir, results, reads)
    src = Sources(root, regen_dir, profile)
    if "L3" not in skip:
        say("\n== L3: tables of %s%s" % (os.path.join(texts, "manuscript.md"), " and supplement.md"))
        check_tables(src, texts, results, profile, table_map)
    if "L4" not in skip:
        say("\n== L4: the ledger (%s), row by row" % (a.ledger or os.path.join(a.draft, "numbers.md")))
        check_ledger(src, open(a.ledger or os.path.join(a.draft, "numbers.md"), encoding="utf-8").read(), results)
    # the manifest before the summary, so that an incomplete record of a job's reads counts as a FAIL
    man_path = a.manifest or os.path.join(out, "reproduce_inputs.md")
    nd, ncode, incomplete = write_manifest(root, out, reads, parent_reads, man_path, a.draft)
    why = dict(incomplete)
    for key in reads:
        results.append(("MANIFEST", "FAIL" if key in why else "PASS", key, why.get(key, "record complete")))
        if key in why:
            say("FAIL  MANIFEST [%s]: %s" % (key, why[key]))
    # summary
    from collections import Counter
    say("\n== Summary")
    c = Counter((r[0], r[1]) for r in results)
    for layer in ("INPUT", "L1", "L2", "L3", "L4", "MANIFEST"):
        parts = ["%s %d" % (st, n) for (ly, st), n in sorted(c.items()) if ly == layer]
        if parts:
            say("%-5s %s" % (layer, ", ".join(parts)))
    for layer in ("L3", "L4"):
        how = Counter(r[4] for r in results if r[0] == layer and r[1] == "PASS" and len(r) > 4)
        if how:
            say("%s PASS by strength: %s" % (layer, ", ".join("%s %d" % (k or "?", n) for k, n in how.most_common())))
    if src.missing:
        say("files cited but not found: %s" % ", ".join(sorted(src.missing)))
    say("manifest: %d data files and %d code files -> %s" % (nd, ncode + 1, man_path))
    bad = sum(n for (ly, st), n in c.items() if ly in ("L1", "L2", "L3", "MANIFEST") and st == "FAIL")
    say("done in %.0f s; %s" % (time.time() - t0, "no FAIL in L1-L3 or the manifest" if not bad
                                 else "%d FAIL in L1-L3 or the manifest" % bad))
    json.dump({"results": results, "counts": {"%s %s" % k: v for k, v in c.items()}, "seconds": time.time() - t0},
              open(os.path.join(out, "reproduce_report.json"), "w"), indent=0)
    with open(os.path.join(out, "reproduce_log.txt"), "w") as f:
        f.write("\n".join(LOG) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("--child", "--child-decoder-figs"):
        child_main(sys.argv[1:])
    else:
        sys.exit(main())
