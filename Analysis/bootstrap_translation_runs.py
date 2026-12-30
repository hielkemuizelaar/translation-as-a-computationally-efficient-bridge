"""Bootstrap the archived OPUS-MT minus source comparison. See full_results.ipynb for the paper analysis."""
import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

TASKS = ("HSD", "NLI", "SA")
LANGUAGES = ("bg", "ch", "it", "nl", "ru")
SEEDS = (42, 123, 456)
CONDITIONS = ("original", "opus")
SA_CLASSES = {"bg": 3, "ch": 2, "it": 4, "nl": 2, "ru": 3}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def load_predictions(path, classes, clustered):
    rows = {}
    try:
        for row in read_rows(path):
            sid = row["source_id"]
            gold, pred = int(row["true_label"]), int(row["predicted_label"])
            group = row["paired_group_id"] if clustered else ""
            if not sid.strip() or sid in rows:
                raise ValueError("blank or duplicate source_id")
            if min(gold, pred) < 0 or max(gold, pred) >= classes:
                raise ValueError("label outside expected class range")
            if clustered and not group.strip():
                raise ValueError("blank paired_group_id")
            rows[sid] = (gold, pred, group)
        if not rows:
            raise ValueError("no prediction rows")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return rows


def macro_f1(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    denom = cm.sum(axis=-1) + cm.sum(axis=-2)
    return np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float),
                     where=denom != 0).mean(axis=-1)


def estimate(matrix, probabilities, units, replicates, rng):
    # Each row of matrix contributes to all six confusion matrices.
    flat = matrix.reshape(len(matrix), -1).astype(float)
    result = np.empty(replicates)
    for start in range(0, replicates, 128):
        size = min(128, replicates - start)
        weights = rng.multinomial(units, probabilities, size=size)
        counts = (weights @ flat).reshape(size, *matrix.shape[1:])
        f1 = macro_f1(counts)  # replicate x seed x condition
        result[start:start + size] = 100 * (f1[..., 1] - f1[..., 0]).mean(axis=-1)
    return np.quantile(result, [0.025, 0.975])


def analyse(task, lang, runs, replicates, rng):
    classes = SA_CLASSES[lang] if task == "SA" else (3 if task == "NLI" else 2)
    clustered = (task, lang) == ("HSD", "nl")
    ids = gold = groups = None
    predictions = []
    for seed, cond in itertools.product(SEEDS, CONDITIONS):
        run = runs[task, lang, cond, seed]
        path = Path(run["path"]) / "test_predictions.csv"
        data = load_predictions(path, classes, clustered)
        if len(data) != int(run["test_rows"]):
            raise ValueError(f"{path}: test size differs from inventory")
        if ids is None:
            ids = sorted(data)
            gold = np.array([data[i][0] for i in ids])
            groups = [data[i][2] for i in ids]
        elif len(data) != len(ids) or any(i not in data for i in ids):
            raise ValueError(f"{path}: test IDs differ across conditions or seeds")
        if any((data[i][0], data[i][2]) != (g, h) for i, g, h in zip(ids, gold, groups)):
            raise ValueError(f"{path}: gold labels or group IDs differ")
        predictions.append([data[i][1] for i in ids])

    if clustered:
        group_names, index = np.unique(groups, return_inverse=True)
        units = len(group_names)
        if units < 2:
            raise ValueError("Dutch HSD requires at least two paired groups")
        matrix = np.zeros((units, 6, classes, classes), dtype=np.int64)
        for j, pred in enumerate(predictions):
            np.add.at(matrix[:, j], (index, gold, pred), 1)
        total = matrix.sum(axis=0)
        probabilities = np.full(units, 1 / units)
    else:
        # Collapse identical gold/prediction tuples across all six runs.
        # Multinomial weights on these patterns equal example resampling.
        patterns, frequency = np.unique(np.column_stack([gold, *predictions]),
                                        axis=0, return_counts=True)
        units = len(ids)
        matrix = np.zeros((len(patterns), 6, classes, classes), dtype=np.int64)
        for j in range(6):
            matrix[np.arange(len(patterns)), j, patterns[:, 0], patterns[:, j+1]] = 1
        total = np.einsum("i,ijkl->jkl", frequency, matrix)
        probabilities = frequency / units

    f1 = macro_f1(total)
    for j, (seed, cond) in enumerate(itertools.product(SEEDS, CONDITIONS)):
        saved = float(runs[task, lang, cond, seed]["macro_f1"])
        if not np.isclose(saved, f1[j], rtol=0, atol=1e-8):
            raise ValueError(f"{cond} seed {seed}: macro-F1 differs from inventory")
    f1 = f1.reshape(3, 2)
    low, high = estimate(matrix.reshape(-1, 3, 2, classes, classes),
                         probabilities, units, replicates, rng)
    return dict(task=task, language=lang, test_rows=len(ids), resampling_units=units,
                resampling_unit="paired_group_id" if clustered else "source_id",
                model_seeds="42;123;456", bootstrap_replicates=replicates,
                original_macro_f1_mean=f1[:, 0].mean(),
                opus_macro_f1_mean=f1[:, 1].mean(),
                delta_macro_f1_pp=100 * (f1[:, 1] - f1[:, 0]).mean(),
                ci95_low_pp=low, ci95_high_pp=high)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--rng-seed", type=int, default=2026)
    args = parser.parse_args()
    if args.replicates < 100 or args.rng_seed < 0:
        parser.error("Use at least 100 replicates and a nonnegative RNG seed")
    if args.out.resolve() == args.inventory.resolve():
        parser.error("Output must not overwrite inventory")
    runs = {}
    try:
        for row in read_rows(args.inventory):
            key = row["task"], row["language"], row["condition"], int(row["seed"])
            if key in runs:
                raise ValueError(f"Duplicate run: {key}")
            if row["status"] != "predictions_checked" or row["complete_marker"] != "True":
                raise ValueError(f"Run is not complete and checked: {key}")
            runs[key] = row
        expected = set(itertools.product(TASKS, LANGUAGES, CONDITIONS, SEEDS))
        if runs.keys() != expected:
            raise ValueError(f"Missing: {sorted(expected-runs.keys())}; "
                             f"unexpected: {sorted(runs.keys()-expected)}")
        results = []
        for task, lang in itertools.product(TASKS, LANGUAGES):
            print(f"Bootstrapping {task}/{lang} ...", flush=True)
            rng = np.random.default_rng(np.random.SeedSequence(
                [args.rng_seed, TASKS.index(task), LANGUAGES.index(lang)]))
            results.append(dict(analyse(task, lang, runs, args.replicates, rng),
                                bootstrap_rng_seed=args.rng_seed))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Wrote {len(results)} comparisons to {args.out}")


if __name__ == "__main__":
    main()
