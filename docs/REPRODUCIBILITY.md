# Reproduction and artifact handoff

## Three workflows, three boundaries

1. **Original pipeline:** `notebooks/main.ipynb`, `ligo_pipeline/`, `config.py`, and the legacy `requirements.txt`. Reacquiring noise and regenerating simulations can be expensive. Existing original artifacts support Kennedy's executed diagnostic notebook.
2. **Final EDA:** `notebooks/02_exploratory_data_analysis.ipynb` reads `aaron_dataset.zip` at the root without manual extraction. Core dependencies are NumPy, SciPy, pandas and Matplotlib. Check the selected mode; synthetic fallback output is only a smoke test.
3. **Final modeling:** `notebooks/03_modelling.ipynb` reads an extracted `artifacts/data/training_data/training_data.pkl` and sidecar. Use Python 3.11+ and the package versions exported in the team's `run_settings.json`. This notebook's newer sbi API is not guaranteed by the legacy requirements file.

The final dataset SHA-256 is `a1ce81f1f52286844dc59c03070513297502d16ad30a8662fc8b06905997e727`. Use its saved fit/validation indices, not a newly chosen random split. The split seed is 7. Ali's personal learning notebook uses seed 42 and an older artifact; its scores are separate experiments.

## Obtain these from the team

- `aaron_dataset.zip`, containing the processed data, metadata/checksum and `modelling_split_indices.npz`.
- `artifacts/results/part3_modelling/`, including run settings, exported metrics, posterior draws, predictions/truth, successful-row masks, model files and figures.
- Original raw noise/injection artifacts and sidecars if rerunning Kennedy's full diagnostics. The processed ZIP alone does not supply these.

Archives and generated result folders are not supplied by Git. Their absence does not mean the notebook code is missing. Do not overwrite an older local dataset merely to satisfy a path: use a separate checkout/artifact backup and verify identity first.

## What the saved evidence establishes

- Kennedy's latest saved comparison checks numerical equivalence between original and regenerated arrays despite differing pickle hashes. It does not create missing per-example provenance in the final archive.
- The EDA revision documents verification on Aaron's archive. Its source-level checks remain unavailable without matching raw/PSD/ID artifacts; its committed cells do not embed all execution outputs.
- Aaron's notebook contains saved model and test results. Reading these is different from reproducing training in a new environment.
- The final report script embeds the recorded numbers. Rebuilding its PDF is not an independent rerun of the analysis.

## Evaluation cautions to retain

- The O3a row split shares source noise recordings across development and testing.
- O4a has more test examples and different accepted SNR/parameter populations. Use matched-size descriptive comparisons and report the limits on independence.
- The configured prior box differs from the simulator-induced, SNR-selected population. Held-out rank/coverage checks should not be presented as a formal prior-predictive SBC guarantee.
- Compare parameter errors within physical units; inspect interval width as well as coverage.
