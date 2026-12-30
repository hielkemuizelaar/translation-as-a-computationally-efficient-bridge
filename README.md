# Translation-based and source-language BERT classification

Code and results for the revised *Applied Sciences* manuscript by Hielke
Muizelaar, Giulia Rivetti, Marco Spruit, and Marcel Haas. The study compares
three conditions: language-specific BERT trained on source-language text,
English BERT trained on OPUS-MT translations, and English BERT trained on
NLLB-200 distilled 600M translations.

The experiments cover sentiment analysis (SA), hate speech detection (HSD),
and natural language inference (NLI) in Bulgarian, Chinese, Dutch, Italian,
and Russian. Each of the 15 benchmarks was run with seeds `42`, `123`, and
`456` per condition. Within each benchmark, the three conditions were scored
on the same retained test examples. Training and validation sets could differ
after filtering. For Dutch SA, the main results use the same training and
validation examples across all three conditions. The earlier source-language
and OPUS-MT runs under [`SA/nl/non-matched/`](SA/nl/non-matched/) are used
only for the sensitivity analysis in Appendix C.

The [earlier preprint](https://arxiv.org/abs/2607.12612v1) reports a different
set of experiments. The result files below correspond to the revised
three-condition study. The study compares classification performance;
it does not measure end-to-end computational costs.

## Check the archived results

With Python 3.10 or later, run this from the repository root:

```sh
python Analysis/check_paper_results.py
```

This checks the archived means, seed scores, and paired contrasts against each
other. It uses only tracked CSVs and the Python standard library. No GPU,
training data, or model weights are needed. It checks the stored intervals for
agreement across files; it does not rerun the bootstrap.

| In the manuscript | File in this repository |
| --- | --- |
| Table 4: mean macro-F1 on the shared test sets | [Mean scores](Analysis/paper_results_three_conditions/paper_scores_shared_test.csv) |
| Shared test set sizes | [Test coverage](Analysis/paper_results_three_conditions/test_coverage.csv) |
| Table B1: macro-F1 and accuracy by seed | [Seed scores](Analysis/Supplementary/table_s3_seed_scores.csv) |
| Figure 2: paired macro-F1 differences and 95% intervals | [Contrasts and bootstrap settings](Analysis/Supplementary/table_s4_paired_bootstrap.csv) |

The `table_s3_*` and `table_s4_*` filenames predate the current manuscript
numbering. The bootstrap intervals describe uncertainty from sampling test
examples or groups, conditional on the models trained with the three fixed
seeds.

## Recompute scores from run outputs

Open [the results notebook](Analysis/full_results.ipynb) in Jupyter with
NumPy, pandas, and SciPy. Set `TRANSLATION_PROJECT` if the analysis files and
run directories are outside this checkout. The scoring cells expect
`test_predictions.csv` under `<task>/<language>/<condition>/seed_<seed>/`,
with columns `source_id`, `true_label`, and `predicted_label`. Use
`RUN_OVERRIDES` for runs stored elsewhere. The grouped bootstrap also needs
[group IDs for the relevant test sets](data/README.md#grouped-bootstrap-inputs).

The public repository includes run manifests, training histories, and summary
metrics, but does not include per-example prediction files, test logits, or
fine-tuned model weights. A fresh clone can check the archived tables. To
recompute the scores and intervals from individual predictions, use a local
copy of the run outputs or rerun the experiments to generate them. The older
standalone analysis scripts compare source-language BERT with OPUS-MT only.

## Prepare the data and rerun training

Start with the [data guide](data/README.md) for the original corpora, the
pinned thesis archive, and the prepared directories expected by each job.
The final prepared datasets are not included. The source downloads do not
necessarily reproduce the paper's splits, translations, or exclusions.

The [SHARK notebooks](Analysis/analysis_notebooks_SHARK/) document data
preparation and filtering, and the [translation and training scripts](Input/)
are under `Input/<task>/scripts/`. For Slurm jobs, set `TRANSLATION_PROJECT`
and `TRANSLATION_PYTHON` where supported, and check the remaining paths,
partition, and GPU settings in the submission script. Create `logs/` before
submission if the script writes Slurm logs there.

The run manifests under [`SA/`](SA/), [`HSD/`](HSD/), and [`NLI/`](NLI/)
record model revisions and, where available, input checksums. Compare these
with your prepared files before rerunning a job. Some notebooks expect
intermediate exports from the thesis archive or prior preparation steps;
a download of the original corpus alone is not always enough.
