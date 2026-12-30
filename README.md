# Translation and cross-lingual classification

We compare source-language BERT with English BERT trained on translations
from OPUS-MT or NLLB-200. The experiments cover sentiment analysis (SA), hate
speech detection (HSD), and natural language inference (NLI) in Bulgarian,
Chinese, Dutch, Italian, and Russian.

## Find the input data

Start with the [data guide](data/README.md). It links to the original corpus
releases and to the version of the thesis archive used in this project. It
also lists the prepared datasets expected by the training jobs. The corpus
downloads are upstream inputs; they do not in general contain the final
splits, translations, or exclusions from the paper.

## Check the published results

No datasets, model weights, or GPU are needed for this step. With Python
3.10 or later, run from the repository root:

```sh
python Analysis/check_paper_results.py
```

The script checks agreement between the archived tables. It does not retrain
models or recompute bootstrap intervals from individual predictions.

- [Mean scores on the shared test sets](Analysis/paper_results_three_conditions/paper_scores_shared_test.csv)
- [Shared test set sizes](Analysis/paper_results_three_conditions/test_coverage.csv)
- [Scores by training seed (Table S3)](Analysis/Supplementary/table_s3_seed_scores.csv)
- [Paired contrasts and bootstrap settings (Table S4)](Analysis/Supplementary/table_s4_paired_bootstrap.csv)

## Recompute the three-condition analysis

Open [Analysis/full_results.ipynb](Analysis/full_results.ipynb) in a Jupyter
kernel with NumPy, pandas, and SciPy. Run it from this checkout, or set
`TRANSLATION_PROJECT` to a project directory containing `Analysis/`,
`SA/`, `HSD/`, and `NLI/`. The scoring cells expect the individual
`test_predictions.csv` files under
`<task>/<language>/<condition>/seed_<seed>/`, with columns `source_id`,
`true_label`, and `predicted_label`. Use the configuration cell to set
`RUN_OVERRIDES` if those runs are stored elsewhere.

The prediction CSVs are not included. Some run folders contain
`test_logits.npz` outputs, which the notebook does not read directly. The
grouped bootstrap also needs the original group IDs; see [the data guide](data/README.md#grouped-bootstrap-inputs).

The paper compares conditions on shared test examples. Training and validation
inputs can differ after filtering; the final Dutch SA runs use matched splits.
The older standalone scripts in `Analysis/` compare only the source-language
and OPUS-MT conditions.

## Prepare data and rerun training

The [SHARK notebooks](Analysis/analysis_notebooks_SHARK/) document
preparation, filtering, and translation checks. Translation and training
scripts are in [Input/](Input/), under `Input/<task>/scripts/`.
The Slurm jobs use `data/<task>/<language>/` under the project directory.
Set `TRANSLATION_PROJECT` and `TRANSLATION_PYTHON` if the defaults
(`$HOME/giulia-translation` and the Python executable under
`$HOME/scriptie-310/bin/`) do not match your setup. Submit from the
directory containing the job and its Python script. Create `logs/` there
before submission. Check the partition and GPU request for your cluster.

Use the run manifests under `SA/`, `HSD/`, and `NLI/` to identify the
model revisions and, where recorded, the input checksums. In archived
invocation and completion records, `<SHARK_HOME>` marks the original
cluster home directory. If a rebuilt dataset does not match the recorded
input, treat it as a new run rather than assuming it reproduces the archived
result.
