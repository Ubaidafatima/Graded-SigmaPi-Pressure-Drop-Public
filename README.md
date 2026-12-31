# Dimensionally Graded Sigma–Pi Learning for Experimental Pressure Drop Prediction

## Associated Preprint

**Graded Sigma-Pi Layers: Optimal Width and Sharp Quadratic Approximation**

Ubaida Fatima and Tanush Shaska (2026).

- [arXiv:2612.48013](https://arxiv.org/abs/2612.48013)
- [Software archive (Zenodo), v1.0.0](https://doi.org/10.5281/zenodo.25782770)

Experimental companion to *Graded Sigma–Pi Layers: Optimal Width and Sharp Quadratic Approximation* (Ubaida Fatima and Tanush Shaska), Section 9.9.

**Scope:** This repository provides the reproducible experimental companion for the measured-data experiments in Section 9.9. The original research software is released under the MIT License. The original third-party dataset, manuscript and synthetic algebraic experiments are not included.

## Objective

The study evaluates a physically motivated weighted grading as a structural prior for pressure-drop regression and cross-system generalization. The five inputs have grades `(1, 2, 3, 1, 1)` and the output has weighted degree `D = 3`. Exact homogeneity is enforced in the graded models. It is not assumed that the reduced physical mapping is exactly homogeneous.

Models:

- Graded Sigma–Pi (36 stored trainable scalars).
- Scaling-aware wrapped tanh MLP (36).
- Ordinary tanh MLP (36).
- Complete graded polynomial ridge diagnostic (14 coefficients, not parameter-matched).

The dataset contains 1,170 real observations across five air–liquid systems. See [data provenance](data/README.md) for the citation, supplementary workbook and checksum.

## Repository contents

| Path | Contents |
|---|---|
| `code/repeated_seeds/` | Original ten-seed fitting, ridge diagnostic and aggregation scripts |
| `code/cross_system/` | Original nested leave-one-fluid-system-out (LOFSO) experiment |
| `code/optimization_sensitivity/` | Original optimization cap and initialization sensitivity experiment |
| `code/reproduce.py` | Portable entry point that runs the original experiment scripts in a fresh directory |
| `code/summarize_sensitivity.py` | Portable regeneration of sensitivity summary tables |
| `code/verify_results.py` | Verification of partitions, predictions and metrics against the independently acquired source workbook |
| `code/plot_figure.py` | Reproduces the two-panel manuscript figure from archived tables |
| `results/repeated_seeds/` | Ten split results, diagnostic coefficients, weights, convergence and summaries |
| `results/cross_system/` | Nested-validation selections, metrics, predictions, dilation tests and saved fold weights |
| `results/optimization_sensitivity/` | Checkpoint trials, validation selections, outer results, predictions and summary |
| `figures/` | Vector PDF and 400-DPI PNG of the manuscript figure |
| `data/README.md` | Original dataset citation, acquisition instructions and checksum |

The original neural fitting, ridge and grouped/sensitivity optimization scripts are preserved unchanged. In this public-release preparation, the four archived prediction CSVs retain model predictions, identifiers and partition metadata but omit the original measured-pressure column. The verifier retrieves those targets from the independently acquired workbook in memory. All reported aggregate results are unchanged. Repeated-seed CSVs are concatenated by seed for convenient navigation; their numerical entries and columns are preserved. Seed-specific weights/scales remain separate. Archived results are not overwritten by the new runner. The portable sensitivity summarizer replaces only the summary-table portion of the original report-building workflow.

## Experimental protocols

1. **Within-system:** ten paired seeds (42–51); each system supplies 164/35/35 train/validation/test observations (820/175/175 total). Model selection uses only validation data. Neural fits use two starts, L-BFGS-B with a cap of 2,000 iterations and three regularization candidates.
2. **Unseen-system:** one full system (234 measurements) is held out at a time. Nested leave-one-system-out validation among the four development systems selects hyperparameters before refitting on all 936 development rows; training scales are recomputed for each fit.
3. **Sensitivity:** same five outer systems; caps of 2,000 and 4,000 iterations, initialization pools of two and four seeds. There are 720 unique inner neural trajectories, 1,440 checkpoint evaluations and 60 final outer evaluations across the four settings. Graded ridge is unchanged.
4. **Dilation:** the same held-out observations are transformed with the imposed weighted law, with normalization constants fixed; these are numerical equivariance checks, not new physical measurements.

Primary metric: NMSE = sum of squared prediction errors divided by sum of squared observed targets. Results also include RMSE and MAE in Pa and R². Means are arithmetic means over the relevant splits/systems; sample standard deviations describe split/system variation, not independent population uncertainty.

## Main archived findings

| Model | Within-system mean NMSE (10 splits) | Unseen-system mean NMSE (5 systems, original budget) | Unseen-system mean NMSE (expanded budget) |
|---|---:|---:|---:|
| Graded Sigma–Pi | 0.03061 | 0.06339 | 0.06339 |
| Wrapped MLP | 0.01280 | 0.11069 | 0.10164 |
| Ordinary MLP | 0.01192 | 0.11014 | 0.11014 |
| Graded ridge | 0.03067 | 0.07178 | 0.07178 |

Both MLPs outperform the graded layer on every within-system split. The graded layer has lower NMSE than the ordinary MLP on all five unseen systems across the tested sensitivity configurations. In the expanded configuration, its mean NMSE is 42.45% lower than the ordinary MLP and 37.63% lower than the wrapped MLP. However, the wrapped comparison is sensitive to the glycerin fold, and graded ridge does not isolate the benefit of factorization. The results provide preliminary evidence of an interpolation–transfer trade-off, not a universal generalization guarantee.

![Test NMSE across within-system splits and unseen fluid systems](figures/pressure_drop_transfer_figure.png)

The two panels use different iteration caps, start counts and horizontal scales. The original ten within-system splits were not repeated at the expanded budget. Only five distinct fluid-property combinations in a fixed geometry are represented. These empirical cubic-layer results are outside the direct scope of the sharp quadratic approximation theorem.

## Reproduce and verify

The original experiments used Python 3.13.5. Numerical optimization may vary slightly with OS, BLAS implementation and Python/platform versions. Create a virtual environment and install the pinned dependencies (Matplotlib is additionally included for plotting):

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

All commands below are run from the repository root.

### Regenerate the figure (no dataset required)

```bash
python code/plot_figure.py
```

Figure outputs default to `reruns/figures/`. The archived figure remains in `figures/`.

### Verify archived predictions and metrics (original workbook required)

Obtain the workbook as described in [data/README.md](data/README.md). Then run:

```bash
python code/verify_results.py "data/1-s2.0-S2352340921006788-mmc1.xlsx"
```

The verifier checks the workbook checksum, row identities, partitions and system membership, and recomputes NMSE, RMSE, MAE and R² from the archived model predictions and source targets loaded in memory. It does not retrain models or write measured targets to disk.

### Rerun experiments (original workbook required)

Read [data/README.md](data/README.md), obtain the correct supplementary workbook and place it in `data/`. Use quotes around paths, especially when they contain spaces.

```bash
python code/reproduce.py "data/1-s2.0-S2352340921006788-mmc1.xlsx" --stage all --out reruns/full --workers 4
```

To run a single stage, choose `--stage within`, `--stage cross` or `--stage sensitivity` and a fresh `--out` directory. Sensitivity-only replay uses the archived grouped results unless you pass `--prior path/to/LOFSO/results`. Every run writes to the fresh output directory; archived results remain unchanged. The within-system original runner uses four concurrent processes; the worker option controls the grouped and sensitivity runners. A different workbook checksum is rejected by default. Full reruns can be computationally expensive, especially the 720 optimization trajectories.

### Files and research use

The raw source workbook and row-level observed pressure values are not included. Obtain the workbook separately from the cited article's supplementary material. Archived model outputs, aggregate metrics, fitted parameters, and experimental partition identifiers are retained. Local reruns may generate files containing source targets; these should not be redistributed unless the applicable permissions have been confirmed.

The original research software is released under the MIT License. This license does not extend to the third-party dataset or the companion manuscript. Citation metadata is provided in `CITATION.cff`. The archival DOI will be added following the Zenodo release.
