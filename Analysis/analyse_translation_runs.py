"""Read archived source and OPUS-MT runs. For all three conditions, see full_results.ipynb."""
import argparse
import csv
import itertools
import json
import os
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

TASKS = ('HSD', 'NLI', 'SA')
LANGUAGES = ('bg', 'ch', 'it', 'nl', 'ru')
CONDITIONS = ('original', 'opus')
SA_CLASSES = {'bg': 3, 'ch': 2, 'it': 4, 'nl': 2, 'ru': 3}
FILES = {'test_metrics.json', 'test_predictions.csv', 'COMPLETE.json', 'manifest.json'}


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else {}


def predictions(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'source_id', 'true_label', 'predicted_label'} <= set(reader.fieldnames or []):
            raise ValueError('Expected source_id, true_label, predicted_label')
        result = {}
        for row in reader:
            sid = row['source_id']
            if not sid or not sid.strip() or sid in result:
                raise ValueError('Blank or duplicate source_id')
            result[sid] = int(row['true_label']), int(row['predicted_label'])
    if not result:
        raise ValueError('Empty predictions')
    return result


def scores(pred, task, language):
    counts = Counter(pred.values())
    class_count = SA_CLASSES[language] if task == 'SA' else {'NLI': 3, 'HSD': 2}[task]
    labels = range(class_count)
    if any(t not in labels or p not in labels for t, p in counts):
        raise ValueError('Label outside expected range')
    f1 = {}
    for k in labels:
        denominator = sum(n * ((t == k) + (p == k)) for (t, p), n in counts.items())
        f1[f'f1_label_{k}'] = 2 * counts[k, k] / denominator if denominator else 0.0
    return dict(accuracy=sum(n for (t, p), n in counts.items() if t == p) / len(pred),
                macro_f1=statistics.mean(f1.values()), **f1)


def identity(meta, rel):
    parts = [p.lower() for p in rel.parts]
    condition = str(meta.get('condition', '')).lower()
    if not condition:
        condition = next((x for x in reversed(parts) if x in CONDITIONS), '')
    seed = meta.get('seed')
    if seed is None:
        seed = next((m[1] for x in reversed(parts)
                     if (m := re.fullmatch(r'seed[_-]?(\d+)', x))), None)
    if condition not in CONDITIONS or seed is None:
        raise ValueError('Cannot determine condition or seed')
    return condition, int(seed)


def write(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=Path('E:/PhD/Giulia Translation Project'))
    cli.add_argument('--out', type=Path, default=Path('translation_analysis'))
    cli.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 456])
    args = cli.parse_args()
    if not args.root.is_dir():
        cli.error(f'Input folder does not exist: {args.root}')
    if args.out.resolve().is_relative_to(args.root.resolve()):
        cli.error('Choose an output folder outside the input tree')

    inventory, issues, paired, errors, summary = [], [], [], [], []
    candidates = defaultdict(list)

    def issue(task, language, condition, seed, path, code, detail=''):
        issues.append(dict(task=task, language=language, condition=condition,
                           seed=seed, path=str(path), code=code, detail=detail))

    for task, lang in itertools.product(TASKS, LANGUAGES):
        base = args.root / task / lang
        if not base.is_dir():
            issue(task, lang, '', '', base, 'missing_language_directory')
            continue
        for folder, dirs, names in os.walk(base):
            dirs[:] = sorted(d for d in dirs if not d.startswith(('checkpoint', '.'))
                             and d not in {'selected_model', 'best_model', 'model'})
            path = Path(folder)
            if not (FILES.intersection(names) or re.fullmatch(r'seed[_-]?\d+', path.name.lower())):
                continue
            row = dict(task=task, language=lang, path=str(path),
                       complete_marker='COMPLETE.json' in names)
            inventory.append(row)
            try:
                meta = load_json(path / 'manifest.json')
                complete = load_json(path / 'COMPLETE.json')
                meta = {**complete, **meta}
                cond, seed = identity(meta, path.relative_to(base))
                row.update(condition=cond, seed=seed, model=meta.get('model', ''),
                           protocol=meta.get('protocol', ''))
                candidates[task, lang, cond, seed].append(row)
                if seed not in args.seeds:
                    issue(task, lang, cond, seed, path, 'unexpected_seed')
                saved = load_json(path / 'test_metrics.json') or complete.get('test_metrics', {})
                row.update(saved_macro_f1=saved.get('test_macro_f1', ''),
                           saved_accuracy=saved.get('test_accuracy', ''))
                if not row['complete_marker']:
                    issue(task, lang, cond, seed, path, 'no_complete_marker')
                pred = predictions(path / 'test_predictions.csv')
                row.update(test_rows=len(pred), **scores(pred, task, lang))
                for k in ('macro_f1', 'accuracy'):
                    value = row['saved_' + k]
                    if value != '' and abs(float(value) - row[k]) > 1e-6:
                        issue(task, lang, cond, seed, path, 'saved_score_differs', k)
                row['status'] = 'predictions_checked'
            except (OSError, ValueError, TypeError, KeyError) as exc:
                row['status'] = 'needs_review'
                issue(task, lang, row.get('condition', ''), row.get('seed', ''),
                      path, 'run_needs_review', str(exc))

    for task, lang, seed in itertools.product(TASKS, LANGUAGES, sorted(set(args.seeds))):
        sides = []
        for cond in CONDITIONS:
            found = candidates[task, lang, cond, seed]
            if len(found) != 1:
                issue(task, lang, cond, seed, ' | '.join(r['path'] for r in found),
                      'duplicate_run' if found else 'missing_run', str(len(found)))
            sides.append(found)
        if any(len(s) != 1 or s[0]['status'] != 'predictions_checked' for s in sides):
            continue
        a, b = (s[0] for s in sides)
        p, q = (predictions(Path(r['path']) / 'test_predictions.csv') for r in (a, b))
        common = p.keys() & q.keys()
        gold_diff = sum(p[i][0] != q[i][0] for i in common)
        if p.keys() != q.keys() or gold_diff:
            issue(task, lang, 'paired', seed, '', 'test_pair_mismatch',
                  f'original_only={len(p.keys()-q.keys())}; opus_only={len(q.keys()-p.keys())}; gold_diff={gold_diff}')
            continue
        row = dict(task=task, language=lang, seed=seed, test_rows=len(p))
        for metric in ('macro_f1', 'accuracy'):
            row.update({f'original_{metric}': a[metric], f'opus_{metric}': b[metric],
                        f'delta_{metric}_pp': 100 * (b[metric] - a[metric])})
        for sid, (gold, orig) in p.items():
            opus = q[sid][1]
            if (orig == gold) != (opus == gold):
                errors.append(dict(task=task, language=lang, seed=seed, source_id=sid,
                                   gold=gold, original=orig, opus=opus,
                                   correct='original' if orig == gold else 'opus'))
        paired.append(row)

    for task, lang in itertools.product(TASKS, LANGUAGES):
        rows = [r for r in paired if (r['task'], r['language']) == (task, lang)]
        row = dict(task=task, language=lang, paired_seeds=len(rows),
                   expected_seeds=len(set(args.seeds)), all_seeds_verified=len(rows)==len(set(args.seeds)))
        for metric in ('original_macro_f1', 'opus_macro_f1', 'delta_macro_f1_pp'):
            values = [r[metric] for r in rows]
            row[metric+'_mean'] = statistics.mean(values) if values else ''
            row[metric+'_sd'] = statistics.stdev(values) if len(values) > 1 else ''
        summary.append(row)

    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out/'run_inventory.csv', inventory,
          'task language condition seed path status complete_marker model protocol test_rows saved_macro_f1 saved_accuracy macro_f1 accuracy f1_label_0 f1_label_1 f1_label_2 f1_label_3'.split())
    write(args.out/'validation_report.csv', issues, 'task language condition seed path code detail'.split())
    write(args.out/'paired_results.csv', paired,
          'task language seed test_rows original_macro_f1 opus_macro_f1 delta_macro_f1_pp original_accuracy opus_accuracy delta_accuracy_pp'.split())
    write(args.out/'paper_summary.csv', summary, list(summary[0]))
    write(args.out/'discordant_predictions.csv', errors, 'task language seed source_id gold original opus correct'.split())
    print(f'{len(inventory)} run candidates; {len(paired)}/{15*len(set(args.seeds))} verified seed pairs; '
          f'{len(issues)} audit messages. Outputs: {args.out.resolve()}')


if __name__ == '__main__':
    main()
