"""Check the paper tables against the published seed scores and bootstrap CSV."""
import csv
from itertools import product
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

TASKS = ("SA", "HSD", "NLI")
LANGUAGES = ("bg", "ch", "nl", "it", "ru")
SEEDS = ("42", "123", "456")
CONDITIONS = ("original", "opus", "nllb")
METRICS = ("macro_f1", "accuracy")
CONTRASTS = (("opus", "original"), ("nllb", "original"), ("nllb", "opus"))


def read_table(path, columns, expected_keys):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            key = tuple(row[column] for column in columns)
            if key in rows:
                raise ValueError(f"{path.name}: duplicate row {key}")
            rows[key] = row
    if rows.keys() != expected_keys:
        missing = sorted(expected_keys - rows.keys())
        extra = sorted(rows.keys() - expected_keys)
        raise ValueError(f"{path.name}: missing rows {missing}; unexpected rows {extra}")
    return rows


def check_number(reported, expected, key, column):
    if not isclose(float(reported), expected, rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"{key}: {column} is {reported}; expected {expected}")


def check_tables(analysis_dir):
    supplement = analysis_dir / "Supplementary"
    results = analysis_dir / "paper_results_three_conditions"
    benchmark_keys = ("task", "language")
    benchmarks = set(product(TASKS, LANGUAGES))
    seed_keys = set(product(TASKS, LANGUAGES, SEEDS, CONDITIONS))
    contrast_names = [f"{left} - {right}" for left, right in CONTRASTS]
    contrast_keys = set(product(TASKS, LANGUAGES, contrast_names))

    seeds = read_table(supplement / "table_s3_seed_scores.csv",
                       (*benchmark_keys, "seed", "condition"), seed_keys)
    scores = read_table(results / "paper_scores_shared_test.csv",
                        benchmark_keys, benchmarks)
    intervals = read_table(results / "paper_contrasts_bootstrap.csv",
                           (*benchmark_keys, "contrast"), contrast_keys)
    table_s4 = read_table(supplement / "table_s4_paired_bootstrap.csv",
                          (*benchmark_keys, "contrast"), contrast_keys)

    for benchmark in sorted(benchmarks):
        score = scores[benchmark]
        test_count = int(score["shared_test_n"])
        if test_count < 1:
            raise ValueError(f"{benchmark}: empty shared test set")

        averages = {}
        for condition in CONDITIONS:
            rows = [seeds[(*benchmark, seed, condition)] for seed in SEEDS]
            for row in rows:
                if int(row["shared_test_n"]) != test_count:
                    raise ValueError(f"{benchmark}, {condition}, seed {row['seed']}: test count differs")
            for metric in METRICS:
                values = [float(row[metric]) for row in rows]
                if not all(0 <= value <= 1 for value in values):
                    raise ValueError(f"{benchmark}, {condition}: invalid {metric}")
                average = averages[condition, metric] = mean(values)
                column = f"{condition}_{metric}"
                check_number(score[column], average, benchmark, column)

        for left, right in CONTRASTS:
            key = (*benchmark, f"{left} - {right}")
            row = intervals[key]
            if int(row["shared_test_n"]) != test_count:
                raise ValueError(f"{key}: test count differs")
            for metric in METRICS:
                delta = 100 * (averages[left, metric] - averages[right, metric])
                column = f"delta_{metric}_pp"
                check_number(row[column], delta, key, column)

            low, high = float(row["ci95_low_pp"]), float(row["ci95_high_pp"])
            if not (isfinite(low) and isfinite(high) and low <= high):
                raise ValueError(f"{key}: invalid confidence interval")

            supplemental = table_s4[key]
            for column, value in row.items():
                if column not in supplemental:
                    raise ValueError(f"{key}: Table S4 is missing {column}")
                if column in {"ci95_low_pp", "ci95_high_pp", "delta_macro_f1_pp", "delta_accuracy_pp"}:
                    check_number(supplemental[column], float(value), key, column)
                elif supplemental[column] != value:
                    raise ValueError(f"{key}: Table S4 differs on {column}")
            if supplemental["excludes_zero"] != str(low > 0 or high < 0):
                raise ValueError(f"{key}: Table S4 has the wrong zero-exclusion flag")

    print(f"Checked {len(seeds)} seed scores, {len(scores)} benchmark rows, "
          f"and {len(intervals)} paired contrasts.")


if __name__ == "__main__":
    try:
        check_tables(Path(__file__).resolve().parent)
    except (OSError, KeyError, ValueError) as error:
        raise SystemExit(f"Results check failed: {error}")
