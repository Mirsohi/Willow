# Willow: Google's surface-code decoders against maximum likelihood

Code for the paper "Maximum-likelihood benchmarks of Willow's shipped decoders: gaps, calibration and refitted priors" (version prepared for journal submission, December 2026).

It decodes Google's public Willow surface-code data ([Google Quantum AI, arXiv:2408.13687](https://arxiv.org/abs/2408.13687); [Zenodo record 13273331](https://zenodo.org/records/13273331)) with exact and approximate maximum-likelihood (tensor-network) decoders under the noise models shipped with the data. It then compares Google's shipped decoders (Libra, Harmony, correlated matching) and other baselines with them, paired on the same shots, and refits the noise model to the data.

## Layout

| folder | what it holds |
|---|---|
| `code/decoder/` | The ML decoders (exact variable elimination, a sparse-frontier approximation, boundary MPS), the baseline wrappers, the data loaders, the real-data pipeline of the analysis plans (`queue_real.sh`), the round-2 refits (`round2/`), the distance-7 run (`pr3/`), the supplementary analyses (`supplementary/`) and the tests. Its README maps every script. |
| `code/reservoir/` | Independent checks of the decoder analyses, the mechanism and degeneracy tests, and the simulation with Google's prior as the true noise (`willow_*` folders). `qrc/outpaths.py` is the small path helper they import. |
| `code/scout/` | The scripts behind the paper's derived numbers and figures, an independent exact-ML cross-check (`ml_dp.py`) and the reproducibility entry point `willow_reproduce.py`. Its README maps every script. |
| `code/scout/submission/` | The analyses and figure scripts added for the submitted version (all post hoc and descriptive; nothing is decoded): the independent contraction's posterior at 10^5 draws (`sub_d1_posterior.py`, `sub_b2_b4_summary.py`), the patch-clustered and series-clustered intervals (`sub_b12_patch_cluster.py`, `sub_c4_p1_series_cluster.py`), Libra against ML under the refitted prior (`sub_c9_libra_vs_dmech.py`), the collection of the new numbers (`sub_collect_numbers.py`) and the scripts of Figs. 1-4 and S1-S5 (`sub_fig*.py`, with the plotting layer `sub_plotlib.py`). |

The folder names are the roles of the AI research agents that wrote the code.

## Requirements

Python 3 with stim, numpy, scipy, numba, pymatching (2.3 or later, for correlated matching), beliefmatching, ldpc, tesseract-decoder and sinter, plus matplotlib for the figures. The submission's figure scripts also need reportlab and pypdfium2 (and the DejaVu Sans fonts). Run one thread per process (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1`) and point `NUMBA_CACHE_DIR` at a local folder.

## Paths and data

The scripts were written for a workspace where `code/` sits next to `results/`, `notes/` and `shared/data/willow/`. Most paths are relative to that root, so they work from a checkout with the same layout. A few scripts have absolute defaults (`/mnt/project-files/...`, `/home/claude/work/...`); pass those paths explicitly elsewhere.

`code/decoder/fetch_willow.sh` downloads the dataset with md5 checks. The archive is treated as untrusted, so every script that reads it runs with `python3 -I -B`.

## Reproducing the numbers

The entry point `code/scout/willow_reproduce.py` runs no decoder. From the stored result files alone it re-derives the numbers of the paper in four layers: (L1) it re-runs the derivation and analysis scripts of `code/scout/` and `code/scout/submission/` and compares their outputs with the stored ones, (L2) it redraws the figures and compares them with the submitted ones, (L3) it regenerates the cells of the paper's tables, and (L4) it checks the numbers of the ledger `numbers.md` against the files and keys that the ledger cites. It checks the paper's numbers against their source files; values quoted from cited papers are not machine-checked. Run it from the workspace root with the thread variables above set:

```
nice -n 10 python3 -I -B code/scout/willow_reproduce.py --out reproduce_out/
```

The result files, the ledger, the manuscript sources, the analysis plans and the workspace's notes are not in this repository: they are in the data deposit ([DOI to be added]), whose root has the workspace's layout and holds `reproduce.py`, which checks the Python packages, sets the thread variables and runs the entry point with the submission's defaults.

### Figure files and the figures of the submitted version

The figure scripts keep their file names; the submitted version numbers the figures as follows.

| file | figure | script |
|---|---|---|
| `fig1_gaps` | Fig. 1 | `code/scout/submission/sub_fig1_gaps.py` |
| `fig2_forest_d5` | Fig. 2 | `code/scout/submission/sub_fig2_forest_d5.py` |
| `fig3_calibration` | Fig. 3 | `code/scout/submission/sub_fig3_calibration.py` |
| `fig4_calibration_vs_accuracy` | Fig. 4 | `code/scout/submission/sub_fig4_s4_s5.py` |
| `figS4_lambda_d3d5` | Fig. S1 | `code/scout/submission/sub_fig4_s4_s5.py` |
| `figS1_r10` | Fig. S2 | `code/scout/submission/sub_figS1_S2_S3.py` |
| `figS2_syndrome_ll` | Fig. S3 | `code/scout/submission/sub_figS1_S2_S3.py` |
| `figS5_decomposition` | Fig. S4 | `code/scout/submission/sub_fig4_s4_s5.py` |
| `figS3_eps_d3` | Fig. S5 | `code/scout/submission/sub_figS1_S2_S3.py` |

## Analysis plans

The confirmatory tests were fixed in three internal analysis plans before the analyses they concern were run. The plans are internal records: their dates and md5 checksums identify the versions, and they record the md5 of the frozen scripts (frozen copies of the round-1 pipeline are in `code/decoder/superseded/frozen_2026-10-08/`). They are deposited with the data, together with their amendments and deviation logs, and are not in this repository.

## Licence

No licence has been chosen yet; the author will add one.
