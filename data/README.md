# Data sources and local setup

The final prepared training datasets are not included in this repository.
This guide distinguishes the original corpus, the archived inputs, and the
prepared files used by the revised experiments. A corpus download may have
different splits, preprocessing, or translations from the paper.

## Original corpora

Codes used in paths are `bg` (Bulgarian), `ch` (Chinese), `nl` (Dutch),
`it` (Italian), and `ru` (Russian).

| Language | Sentiment analysis (SA) | Hate speech detection (HSD) | Natural language inference (NLI) |
| --- | --- | --- | --- |
| Bulgarian | [Cinexio movie reviews][cinexio] | [Archived Bulgarian files][bg-hsd] | [XNLI and translated MultiNLI][xnli] |
| Chinese | [Weibo Senti 100k][weibo] | [COLDataset][cold] | [XNLI and translated MultiNLI][xnli] |
| Dutch | [Dutch Book Reviews Dataset (DBRD)][dbrd] | [Multilingual HateCheck, Dutch cases][mhc-nl] | [SICK-NL][sick] |
| Italian | [BetSentiment Italian tweets][bet] | [HaSpeeDe 2, Task A][haspeede] | [LingNLI-Multi, Italian][lingnli] |
| Russian | [RuReviews][ru] | [Archived Russian files][ru-hsd] | [XNLI and translated MultiNLI][xnli] |

For the Bulgarian and Russian HSD datasets, the links point to the files
in the thesis archive. An equivalent upstream release has not been verified.
Check the source terms before redistributing any text, including translations.

## Archived inputs

Use the [thesis archive at commit
`fa3bea56a64e97ab60af1379bbd99268f6d03c75`][archive] when a preparation
notebook expects archived rows or translations. The archive contains:

- [SA ZIP archives by language][archive-sa], including earlier experimental inputs.
- [HSD files by language][archive-hsd], with `raw/` and `cleaned/` versions. Read the
  notebook's `FILES` setting to identify the required version. The revised Dutch HSD
  benchmark starts from the [upstream Dutch HateCheck cases][mhc-nl].
- [NLI archives by language][archive-nli], with separate `original.zip` and
  `translated.zip` files. For Bulgarian, Chinese, and Russian, the revised
  experiments used archived partitions, not the official XNLI evaluation splits.

These are starting points, not downloads of the final exports. Keep the
archived inputs unchanged, especially the row order if a notebook derives IDs
from split names and row numbers.

## Prepared training inputs

The [preparation notebooks](../Analysis/analysis_notebooks_SHARK/) show the
filtering and split checks. Most SHARK path settings read
`TRANSLATION_PROJECT` and default to `~/giulia-translation`. Adjust the
configuration cells if the data use another layout. Several notebooks begin
from an intermediate archive or a paired export rather than the pristine corpus. The following directories are common inputs
for the original or OPUS jobs, or sources for the NLLB export. They are relative
to `data/<task>/<language>/` on SHARK.

| Language | SA | HSD | NLI |
| --- | --- | --- | --- |
| Bulgarian | `paired_grouped_v1` | `paired_filtered_v1` for source/OPUS; `opus_nllb_shared_v1` for the NLLB training job | `paired_filtered_v1` |
| Chinese | `markerless_paired_filtered_v1` | `ch_hsd_opus_translated_v1` as used by the source/OPUS launcher, before training-time filtering | `paired_filtered_v1` |
| Dutch | `paired_filtered_v1` before NLLB preparation; `nllb_training_v1` for the final matched runs | `paired_grouped_v1` | `paired_unordered_v1` |
| Italian | `paired_filtered_v1` | `paired_filtered_v1` | `paired_filtered_v1` |
| Russian | `paired_filtered_v1` | `paired_filtered_v2` for source/OPUS | `paired_filtered_v1` |

For SA and NLI, the NLLB training jobs read `nllb_training_v1/` under each
language. Review the [SA](../Analysis/analysis_notebooks_SHARK/nllb_sa_translation.ipynb)
or [NLI](../Analysis/analysis_notebooks_SHARK/nllb_nli_translation.ipynb)
notebook and the corresponding jobs under `Input/<task>/scripts/`. HSD uses
separate export and run settings; see the [HSD
scripts](../Input/HSD/scripts/) and the `HSD/<language>/<condition>/seed_<seed>/manifest.json`
files.

A prepared directory typically contains `train.csv`, `validation.csv`, and
`test.csv`, plus a preparation or training manifest. Use the files as written
for each condition. Keep IDs, labels, and splits intact; match input checksums
against the run manifest where available. The recipe is not a guarantee of
byte-for-byte reproduction where historical intermediate files are missing.

Keep the data in any location you already use. SHARK jobs commonly read
`data/<task>/<language>/`; some analysis notebooks default to
`Input/<task>/<language>/` for data and can be pointed to your local exports.
The notebooks and job scripts live in this repository; the local data CSVs do
not need to be copied into the checkout.

## Grouped bootstrap inputs

The [three-condition results notebook](../Analysis/full_results.ipynb)
uses group IDs in the prediction CSVs when available, or reads them by
`source_id` from the following prepared test exports. Set the paths in
`GROUPS` to their actual locations; the notebook defaults are under `Input/`.

| Benchmark | Required group column | Prepared test file, relative to the data root |
| --- | --- | --- |
| Bulgarian SA | `group_id` | `SA/bg/paired_grouped_v1/test.csv` |
| Dutch HSD | `paired_group_id` | `HSD/nl/paired_grouped_v1/test.csv` |
| Dutch NLI | `group_id` | `NLI/nl/paired_unordered_v1/test.csv` |

[archive]: https://github.com/GiuliaRivets01/Master-Thesis/tree/fa3bea56a64e97ab60af1379bbd99268f6d03c75
[archive-sa]: https://github.com/GiuliaRivets01/Master-Thesis/tree/fa3bea56a64e97ab60af1379bbd99268f6d03c75/Sentiment%20Analysis/data
[archive-hsd]: https://github.com/GiuliaRivets01/Master-Thesis/tree/fa3bea56a64e97ab60af1379bbd99268f6d03c75/Hate%20Speech%20Detection/data
[archive-nli]: https://github.com/GiuliaRivets01/Master-Thesis/tree/fa3bea56a64e97ab60af1379bbd99268f6d03c75/NLI/data
[bg-hsd]: https://github.com/GiuliaRivets01/Master-Thesis/tree/fa3bea56a64e97ab60af1379bbd99268f6d03c75/Hate%20Speech%20Detection/data/Bulgarian/raw
[ru-hsd]: https://github.com/GiuliaRivets01/Master-Thesis/tree/fa3bea56a64e97ab60af1379bbd99268f6d03c75/Hate%20Speech%20Detection/data/Russian/raw
[cinexio]: https://bgglue.github.io/tasks/task_info/cinexio/
[xnli]: https://github.com/facebookresearch/XNLI
[weibo]: https://github.com/SophonPlus/ChineseNlpCorpus/tree/master/datasets/weibo_senti_100k
[cold]: https://github.com/thu-coai/COLDataset
[dbrd]: https://benjaminvdb.github.io/DBRD/
[mhc-nl]: https://github.com/rewire-online/multilingual-hatecheck/blob/main/MHC%20Final%20Cases/hatecheck_cases_final_dutch.csv
[sick]: https://github.com/gijswijnholds/sick_nl
[bet]: https://github.com/charlesmalafosse/open-dataset-for-sentiment-analysis#italian-tweets-dataset
[haspeede]: https://valeriobasile.github.io/evalita/paper162.pdf
[lingnli]: https://huggingface.co/datasets/maximoss/lingnli-multi
[ru]: https://github.com/sismetanin/rureviews
