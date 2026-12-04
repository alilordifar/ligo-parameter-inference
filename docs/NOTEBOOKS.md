# Notebook index

## Final team workflow

| Notebook | Contributor | Purpose |
| --- | --- | --- |
| [Preprocessing methods](../notebooks/data_preprocessing_kennedy.ipynb) | Kennedy | Whitening, filtering, cropping, reproduction checks and source-noise limitations |
| [Part 2 — EDA](../notebooks/02_exploratory_data_analysis.ipynb) | Noah | Reads Aaron's archive, verifies its identity and saved split, and examines target coverage and conditioned strain |
| [Part 3 — Modeling](../notebooks/03_modelling.ipynb) | Aaron | Mean/Ridge baselines, MAF training, posterior sampling and held-out evaluation |
| [Part 4 — Results and conclusions](../notebooks/ligo_estimation_completed.ipynb) | Ali | Final accuracy comparison, posterior example, coverage and interval widths, matched-size ranks, limitations and conclusions |

Ali's final notebook evaluates the agreed seed-7 team run without retuning models. It loads matching exports when present and recomputes coverage/ranks from posterior samples. Without those files, it builds source-attributed tables and figures from the recorded outputs in Aaron's committed notebook, explicitly labels that evidence mode, and does not claim a new training run. The original personal seed-42 learning notebook remains separate.

## Independent training notebook

[Ali's end-to-end training experiment](../notebooks/ligo_estimation_training.ipynb) fits its own mean, Linear, Ridge and NPE/MAF models on the local processed dataset, using development seed 42 and fixed Ridge alpha 10010. It saves its own model checkpoints, posterior samples, metrics, figures and provenance under `artifacts/results/ali_training/<run_id>/`. This is an independent experiment, separate from the final seed-7 team run. No recorded team metric is substituted for its computations.

## Supporting references

- [Ali's original estimation notebook](../notebooks/ligo_estimation.ipynb): unchanged personal EDA, regression and tensor-learning work; a local file when supplied.
- [Original pipeline](../notebooks/main.ipynb): acquisition through original inference and evaluation; retained for reproducibility.
- [Milestone role notebooks](../notebooks/milestone_preprocessing_roles/README.md): all team contributions, ownership and handoff contracts.
- [Historical baseline EDA](../notebooks/baseline_eda.ipynb): team milestone analysis.
- [Science background](../BACKGROUND.md) and [original pipeline tutorial](../TUTORIAL.md): concepts and implementation references used by the pipeline.

Use the same final dataset and saved split for presentation comparisons. Results from different development splits should remain separately labeled.
