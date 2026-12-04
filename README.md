# LIGO Parameter Inference

**Testing uncertainty calibration across observing runs — UC Berkeley, DATASCI 207**

Can a neural posterior estimator trained on simulated black-hole mergers in **O3a Hanford noise** provide trustworthy uncertainty estimates when applied to **O4a noise**?

We inject simulated binary-black-hole waveforms into real LIGO H1 background strain, condition the observations, and compare simple point estimators with neural posterior estimation. The final study uses a mean baseline, Ridge regression, and a Masked Autoregressive Flow (MAF). Evaluation distinguishes parameter accuracy, interval coverage, posterior width, and cross-run behavior.

**Team:** Ali Lordifar, Kennedy Goliman, Noah Fonck, and Aaron Rassiq.

## Start here

| Read in order | Purpose |
| --- | --- |
| [Final project report](output/pdf/ligo_parameter_inference_project_report.pdf) | Consolidated methods, results, figures, and limitations |
| [Preprocessing — Kennedy](notebooks/data_preprocessing_kennedy.ipynb) | Why whitening/filtering/cropping are needed; reproduction, provenance, and source-overlap checks |
| [Part 2: EDA — Noah](notebooks/02_exploratory_data_analysis.ipynb) | Final dataset integrity, parameter coverage, strain examples, and processed-input comparisons |
| [Part 3: modeling — Aaron](notebooks/03_modelling.ipynb) | Mean/Ridge baselines, NPE training, posterior sampling, coverage, and matched-size rank diagnostics |
| [Part 4: Results and conclusions — Ali](notebooks/ligo_estimation_completed.ipynb) | Final model comparisons, posterior coverage and width, matched-size rank diagnostics, limitations, and presentation narrative |
| [Proposal](PROPOSAL.md) | Original scientific question and related work |

The notebooks above are the current team presentation path. The [original pipeline notebook](notebooks/main.ipynb), [background explanation](BACKGROUND.md), and [pipeline tutorial](TUTORIAL.md) remain available as historical implementation and learning references. The original notebook's S3 demonstration is not required to read the final results or analyze the shared processed dataset.

## Architecture

```mermaid
flowchart TD
    A[GWOSC H1 strain: O3a and O4a] --> B[Availability, quality and event exclusions]
    B --> C[Background noise and per-source PSD]
    D[Physical draws: masses, spins, distance] --> E[IMRPhenomD simulated waveform]
    C --> F[Add waveform to a padded noise buffer]
    E --> F
    F --> G[Whiten with background PSD]
    G --> H[35–350 Hz bandpass]
    H --> I[Crop: 2 seconds on each side of merger]
    I --> J[Processed strain and four physical targets]
    J --> K[O3a development: 600 fit, 150 validation]
    J --> L[Held-out injections: 50 O3a, 800 O4a]
    K --> M[Mean baseline and Ridge]
    K --> N[NPE with a MAF normalizing flow]
    M --> O[Per-parameter MAE, RMSE and R²]
    N --> O
    N --> P[Posterior samples, coverage, widths and ranks]
    L --> O
    L --> P
    O --> Q[Within-run vs cross-run interpretation]
    P --> Q
```

**Important:** this diagram describes the executed study, whose O3a split is by injection row. It does **not** imply independent source-noise groups between O3a fitting, validation, and test sets. All 50 O3a test examples share source noise segments with training. A group-disjoint split is a future improvement, not a property of the reported experiment.

| Component | Responsibility |
| --- | --- |
| `config.py` | Original pipeline paths, physical ranges, seeds, processing and inference settings |
| `ligo_pipeline/noise.py` | GWOSC acquisition, background selection, quality checks and noise summaries |
| `ligo_pipeline/injections.py` | Parameter draws, waveform placement, SNR selection and injection generation |
| `ligo_pipeline/preprocessing.py` | PSD estimation, whitening, filtering, cropping and target derivation |
| `ligo_pipeline/evaluation.py` | Original rank/SBC utilities, subsampling and PSD-shift diagnostics |
| `ligo_pipeline/utils.py` | Validation, logging, retries and checkpoint metadata |
| Final team notebooks | Independently narrated analysis and final modeling/evaluation workflows |
| `scripts/` | Build the milestone and final report PDFs from recorded results |

## Dataset and splits

Each observation contains a simulated signal in real detector noise. These are **parameter-estimation examples**, not binary classification labels.

- **Input:** four seconds at 4096 Hz, or **16,384 processed strain samples**.
- **Targets, in order:** `chirp_mass` (solar masses), `mass_ratio` (dimensionless), `chi_eff` (dimensionless), `distance` (luminosity distance in Mpc).
- **Generation:** IMRPhenomD injections with an SNR acceptance threshold of 8 in the original pipeline; source parameters and acceptance rules define a selected simulation population.
- **Original source inventory:** eight 1024-second background segments per run. Counts of injections do not equal counts of independent noise recordings.

| Stored arrays | Examples | Shape of inputs / targets | Final modeling use |
| --- | ---: | --- | --- |
| `X_train`, `theta_train` | 750 | `(750, 16384)` / `(750, 4)` | Split into 600 fitting and 150 validation rows, seed 7 |
| `X_test_o3a`, `theta_test_o3a` | 50 | `(50, 16384)` / `(50, 4)` | Within-run evaluation |
| `X_test_o4a`, `theta_test_o4a` | 800 | `(800, 16384)` / `(800, 4)` | Cross-run evaluation |
| **Total** | **1,600** | | |

The NPE implementation splits the 600 fitting rows again into **540 optimization / 60 early-stopping rows**. Its external 150-row validation set remains separate. The mean and Ridge models use all 600 fitting rows. Report these differing training budgets when comparing methods.

`crop_window_sec = 2.0` in the legacy metadata means the **half-window**: two seconds before and two after merger, not a two-second final input.

### Data identity and handoff

The final EDA expects a **locally supplied `aaron_dataset.zip` at the repository root**. The ZIP is not included in Git. The EDA loader reads it directly and verifies its embedded checksum and saved development indices.

Required archive members for that loader:

```text
artifacts/data/training_data/
├── training_data.pkl
├── training_data.pkl.meta.json
├── metadata.json
└── modelling_split_indices.npz
```

The final modeled `training_data.pkl` has SHA-256:

```text
a1ce81f1f52286844dc59c03070513297502d16ad30a8662fc8b06905997e727
```

The modeling notebook instead reads `artifacts/data/training_data/training_data.pkl` and its sidecar from disk. If using the ZIP to reproduce modeling, extract the needed members into a **separate checkout or backed-up artifact directory**; do not overwrite a different local dataset without checking its identity.

Kennedy's saved comparison shows that the older pipeline file and Aaron's regenerated file have different byte hashes but matching shapes and numerical values to floating-point rounding (maximum strain differences roughly 2e-9 of peak scale). For reproducible results, still use the final archive and its recorded split. Do not mix results from Ali's learning split (seed 42) with the final modeling split (seed 7).

The archive lacks per-row noise-group IDs, raw noise, PSDs and retained injection SNR. The EDA notebook explicitly marks those audits unavailable from the ZIP alone. Kennedy's checks provide separate evidence from the original pipeline artifacts; do not silently join unrelated artifacts by row order.

## Results in the saved final run

The modeling notebook selected Ridge **alpha = 100,000** using mean validation R² and trained the MAF for **27 epochs**. It drew **512 posterior samples** for each of 50 O3a and 800 O4a test observations, with no recorded sampling failures.

- Ridge provides modest point-estimation improvements, primarily for chirp mass and mass ratio.
- NPE posterior-median predictions do not consistently outperform Ridge or the mean baseline.
- Posterior uncertainty is imperfect in both runs. Broad intervals can achieve high coverage without useful precision.

| Parameter | Observed O3a coverage of nominal 90% intervals | Observed O4a coverage |
| --- | ---: | ---: |
| Chirp mass | 100% | 99.5% |
| Mass ratio | 86% | 85.25% |
| Effective spin | 98% | 97% |
| Distance | 68% | 71.5% |

**Conclusion:** the study does not establish clear, consistent additional calibration degradation on O4a. It also does not establish robustness or equivalent calibration. O3a has only 50 test observations, examples share noise sources, and accepted SNR/target populations differ across runs.

Further limitations include high-dimensional inputs, a small simulation budget, simplified single-detector injections, SNR selection, and a configured posterior-support box that is not the actual induced simulator prior. Negative-spin posterior samples occur despite nonnegative simulated training spins. The final notebook therefore describes held-out coverage/rank diagnostics cautiously; these are not a formal prior-predictive SBC guarantee.

These values are **recorded notebook outputs**, not a claim that training was rerun in the current environment. The report generator embeds audited numbers; it does not automatically refit models or discover updated metrics.

## Run and reproduce

### 1. Read or analyze the final dataset

Use an isolated Python environment and start Jupyter from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy scipy pandas matplotlib jupyter
jupyter notebook
```

Place `aaron_dataset.zip` at the root and open `notebooks/02_exploratory_data_analysis.ipynb`. Confirm the mode indicates the real archive and the checksum/split checks pass. The EDA notebook retains a synthetic smoke-test fallback; synthetic figures are **not project findings**. Its committed revision documents a real-data verification run, but does not embed all executed plot outputs.

### 2. Reproduce final modeling

Use `notebooks/03_modelling.ipynb` with the exact data identity above. It needs scikit-learn, joblib, PyTorch, `sbi`, and TensorBoard in addition to the analysis stack. For exact reproduction, request the team's `run_settings.json` and match its recorded package versions.

**Dependency caveat:** `requirements.txt` records the **original pipeline environment**, including NumPy `<2` and Torch `2.2.x`. The final modeling notebook uses the newer `sbi.inference.NPE_C` and `sbi.neural_nets.posterior_nn` interfaces, plus `hashlib.file_digest` (Python 3.11+). The legacy requirements are not a verified lockfile for this final notebook. Do not assume an unqualified fresh install reproduces Aaron's environment. See the [reproduction notes](docs/REPRODUCIBILITY.md) for the artifact checklist and environment boundaries.

Do not retune on the two test sets. Saved final-run outputs are exported under:

```text
artifacts/results/part3_modelling/
├── run_settings.json
├── point_metrics.csv
├── paired_point_metrics.csv
├── interval_coverage.csv
├── matched_rank_comparison.csv
├── sampling_summary.csv
├── ridge_validation_search.csv
├── fitting_outlier_diagnostics.csv
├── point_predictions.npz
├── posterior_ranks.npz
├── posterior_samples_O3a.npz
├── posterior_samples_O4a.npz
├── mean_baseline.joblib
├── ridge.joblib
├── neural_posterior.pkl
└── figures/
```

These generated artifacts are ignored by Git and must be shared separately. Only load trusted team pickle/joblib files.

### 3. Original acquisition/preprocessing pipeline

The original path remains available through `notebooks/main.ipynb`, `config.py` and `ligo_pipeline/`. Install its dependencies with `python -m pip install -r requirements.txt` in a separate compatible environment. GWOSC access is needed to acquire new noise; PyCBC is needed for simulation. AWS credentials are needed only for the original notebook's optional S3-specific demonstration, not the final shared-dataset analysis.

### 4. Tests and reports

From an environment containing the original pipeline's test dependencies:

```bash
python -m pytest tests/ -q
```

To rebuild the final report from its recorded numerical constants:

```bash
python -m pip install reportlab
python scripts/build_project_report.py
```

Output: `output/pdf/ligo_parameter_inference_project_report.pdf`. Review/update the generator's recorded values if scientific results change. The [milestone report builder](scripts/build_milestone_report.py) and historical PDFs are retained.

## Repository map

```text
ligo-parameter-inference/
├── README.md
├── PROPOSAL.md / PROPOSAL.pdf       original proposal
├── BACKGROUND.md / TUTORIAL.md      science and original-pipeline references
├── MILESTONE_REPORT.pdf            historical team deliverable
├── LICENSE
├── config.py / requirements.txt    original pipeline configuration/environment
├── ligo_pipeline/                  reusable scientific pipeline
├── notebooks/
│   ├── data_preprocessing_kennedy.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_modelling.ipynb
│   ├── main.ipynb                  original end-to-end pipeline
│   ├── milestone_preprocessing_roles/  all team milestone work, preserved
│   ├── baseline_eda.ipynb          historical team EDA
│   ├── ligo_estimation.ipynb       Ali's local learning/modeling notebook, if present
│   └── ligo_estimation_completed.ipynb  Ali's final results/conclusions
├── scripts/                        milestone/final report generators
├── output/pdf/                     generated team reports
├── tests/                          pipeline unit tests
├── docs/                           notebook index and reproduction notes
├── artifacts/                      local datasets/checkpoints/results; ignored
└── aaron_dataset.zip               separately shared final archive; local only
```

See the [notebook index](docs/NOTEBOOKS.md) for the final presentation path and supporting references. For an independent, executable modeling walkthrough, see [Ali’s training notebook](notebooks/ligo_estimation_training.ipynb); it trains its own models and keeps its seed-42 results separate from the final team run.

## References and license

- [GWOSC open data](https://gwosc.org/data/)
- [Original proposal and research references](PROPOSAL.md)
- [MIT license](LICENSE)
