# STRIPES — end-to-end test report and fixes

Date: 2026-12-22 · macOS (arm64), Python 3.13.15, torch 2.16.0, rdkit 2026.09.3,
scikit-learn 1.10.0, optuna 5.1.0, pandas 3.1.2 · CPU only.

Every step of the pipeline was run, the failures below were found, and all of
them except the ones listed under "Left alone deliberately" are fixed in this
branch. Runs happened in a scratch directory; results committed to the
repository were only ever read, never overwritten.

Deep-learning steps were run with a reduced model (d_model 64, 2 layers),
subsampled data and few epochs — the goal was to exercise every code path, not
to reproduce paper numbers.

## Network use during testing

Testing was done **offline**, with two exceptions, both at the start of the
session and neither repeated afterwards:

- `pip install` of the dependencies (PyPI) into a throwaway virtual environment.
- `PubChem_analysis/pubchem_search.py`, whose whole purpose is to query the
  PubChem and ChEMBL REST APIs — it cannot be tested offline. Four SMILES
  strings taken from the repository's own committed
  `PubChem_analysis/results/PPAR_bioactivity_results.csv` were sent, and the
  rows that came back matched the committed file.

Nothing else left the machine; no credentials, paths or personal data were sent
anywhere. **That module is untouched by this branch**, so nothing here needs a
network to review, and the rest of the verification below is local-only.

---

## Verified working (before and after the fixes)

| Step | Result |
|---|---|
| 0 — token vocabulary | regenerated file **byte-identical** to the committed `data/stripes_tokens2label.json` (265 tokens) |
| 2 — pairwise similarity | PPAR 60 mols, 1830 pairs, ~550 pairs/s; similarity column **identical before and after the fixes** |
| 3a — pretraining | all 4 documented artifacts; **loss values identical before and after the fixes** (tokenisation unchanged) |
| 3b — finetuning | all 8 documented artifacts + `smiles_vocab.pkl`, `summary.json` |
| 3c — sweep + merging | `generated_*.csv` + `_metrics.json` per combination; dedup to `all_unique_molecules.csv` |
| 3d/3e — generation | single sequence, CSV and txt inputs |
| 3f — MD similarity | **reproduces the committed `stripes_sim` exactly** for all 4 targets (AR 100, JAK1 136, PIM1 316, PPAR 187 rows; max abs diff 0.0), before and after the fixes |
| 4 — t-SNE | 36 configurations, 432 SVGs, metrics + summary |
| 5 — PubChem | output rows match the committed results (run once, online — see above) |
| figures/analyses | all 9 misc scripts produce their tables and figures |
| docs | README's "26 to 95 composite tokens missing per dataset" verified exactly: AR 34, PPAR 26, JAK1 69, PIM1 95 |

---

## Fixed in this branch

### Crashes

| # | Problem | Fix |
|---|---|---|
| A1 | `causal_generation/PIM1/stripes.txt` had no CSV header, so the README §3e command died with `ValueError: must contain a 'stripes' column` — and pandas ate the first of the 9 sequences as a header row | added the `mol_id,STRIPES` header; the documented command now loads all 9 sequences |
| A2 | Generation crashed on STRIPES longer than 3000 tokens (`predict()` never truncated, `PositionalEncoding` is built for 3000) — 40 MISATO sequences are over the limit | `SMILESTranslator` truncates to the model limit and warns once; training already truncated, so this only aligns inference with it |
| A3 | `misc/max_sim_gen_dataset.py` died with a bare `FileNotFoundError` traceback | checks each input and names the flag to pass |
| A4 | `stripes_similarity_distribution.py` died with `KeyError: 'predicted_smiles'` when a dataset yielded no multi-input group | empty frame is built with its columns; per-dataset notice, and a clear message if no dataset has any pair |
| A5 | `box_plots_generatedVS_groundtruth.py` hung forever on `plt.show()` after saving the figure | `plt.show()` removed; the script prints where it saved and exits (1.7 s) |
| A6 | `misc/for_figures/molecules4fig2.py` was notebook-style (bare `df` expressions) and printed nothing | rewritten as a real script: CLI thresholds, prints the selected pairs, optional `--output` CSV |

### Paths and documentation

- **B1** — the 10 analysis/figure scripts hardcoded `STRIPES2SMILES/results_finetune/`,
  `STRIPES_similarity/results/<DS>/results.csv` and `t-SNE/results_tsne/`, none of
  which the documented pipeline creates. They now take `--results_dir`,
  `--similarity_dir`, `--tsne_results`, `--data_dir`, `--md_dir`,
  `--figures_dir` / `--output_dir`, keeping the old locations as defaults, and a
  missing input is reported with the flag that fixes it. Documented in a new
  table in `misc/README.md`.
- **B2** — README §3b/§3d/§3e pointed at `results_fine/<DS>_model.pth`; the code
  writes `results_fine/<DS>_finetuned/<DS>_model.pth`. README corrected, and the
  outputs list now separates the per-dataset folder from `smiles_vocab.pkl` /
  `summary.json`.
- **B3** — `generate.py`'s docstring listed 4 of the 7 output columns; completed.

### Silent failures and silent data loss

- **C1** — `input_output_tanimoto.py` printed "Done." and exited 0 when it had
  found nothing. It now warns per dataset and exits 1 with an explanation if no
  dataset produced output.
- **C2** — pretraining dropped atoms with fewer than 11 frames and
  over-long sequences without saying so (**821 / 13458 MISATO sequences, 6.1%**).
  Tokenisation is unchanged — the released checkpoints depend on it — but the
  counts are now printed, the behaviour is documented in the docstring, and the
  unreachable `<MISSING>` branch is gone.
- **C3** — the pairwise similarity script filtered on `str.len()` (characters)
  while `parse_stripe` capped tokens, both at "3000". Both limits are now
  explicit CLI options (`--max-chars`, `--max-tokens`) with the published
  defaults, and anything dropped is reported.
- **C4** — Optuna returned `inf` for datasets under 100 usable rows with no log
  line; it now says so.
- **C5** — t-SNE silently skipped tokens absent from the vocabulary; it now
  tallies them and prints a warning naming the most frequent ones.

### Usability

- **D1** — `run_finetuning.py` hardcoded 25 epochs per Optuna trial and 500 for
  the final training, so a CPU smoke test on 130 molecules was still running
  after an hour. Added `--trial_epochs`, `--epochs`,
  `--early_stopping_patience`, `--optuna_timeout`, all defaulting to the
  previous values; the same run now finishes in minutes.
- **D2** — `table1_and_S5.py` overwrote the generation CSV it read; it writes
  `<name>_tan_sim.csv` instead (verified: input md5 unchanged).
- **D3** — dead `metrics_path` assignment in `generate.py` removed.
- **D4** — the decoder no longer assumes 8 attention heads; it mirrors the
  pretrained encoder unless told otherwise.
- **D6** — the similarity progress line counted only valid sequences, so it
  repeated itself; it counts everything seen.
- **D8** — `add_canonical_smiles.py` was hardcoded to PPAR; it takes
  `--dataset` and `--output` and checks the `smiles` column exists.
- **D9** — `merging_generated_mols.py` gained `--min-heavy-atoms` (default 0, so
  published behaviour is unchanged) to drop fragments such as `C` or `CC`, and
  it now errors instead of silently writing an empty file when the folder holds
  no `generated_*.csv`.

---

## Left alone deliberately

- **D5 — pretraining LR reaching 0 at the last step.** Linear decay to zero at
  the end of training is the standard BERT schedule, not a defect.
- **D7 — the length mismatch penalty in `hungarian_similarity()`** counts twice
  (once in the `max(n_A, n_B)` denominator, once in the
  `(max - |Δ|)/max` factor). Changing it would change every published
  similarity number, and both copies of the function agree, so the behaviour is
  documented in the docstring instead.
- **Tokenisation of short atoms (C2)** — padding them with `<MISSING>` instead
  of dropping them would invalidate the released checkpoints.
- **Degenerate molecules in the committed PubChem results** (`C` methane, `CC`
  ethane listed as novel generated molecules) — a data question for the
  authors; the new `--min-heavy-atoms` flag is the tool to re-run it, but no
  committed result file was touched.
- **The Zenodo DOI placeholder** (`**Zenodo:** <DOI>`) — only the authors can
  fill it in.
