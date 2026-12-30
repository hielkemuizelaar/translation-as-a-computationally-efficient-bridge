#!/usr/bin/env python3
"""Resumable, ID-preserving OPUS translation. Requires audited source export."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.replace(path)


def save_csv(frame, path):
    """Atomic, lossless CSV export including bare carriage returns."""
    import pandas as pd
    tmp = path.with_suffix('.tmp.csv')
    frame.to_csv(tmp, index=False, quoting=csv.QUOTE_ALL, lineterminator='\r\n')
    check = pd.read_csv(tmp, dtype=str, keep_default_na=False)
    expected = frame.fillna('').astype(str).reset_index(drop=True)
    pd.testing.assert_frame_equal(expected, check.reset_index(drop=True))
    tmp.replace(path)


def classify_translation(tokens, decoded, eos_id):
    # tokens exclude decoder-start; padded tokens after EOS are harmless.
    if eos_id not in tokens:
        return 'generation_limit_reached'
    if not decoded.strip():
        return 'empty_translation'
    return 'ok'


def main():
    p = argparse.ArgumentParser()
    root = Path(os.getenv("TRANSLATION_PROJECT", "~/giulia-translation")).expanduser()
    p.add_argument('--source', type=Path, default=root/'data/SA/ch/markerless_source_v1/opus_source_v1.csv')
    p.add_argument('--output', type=Path, default=root/'data/SA/ch/opus_markerless_v1')
    p.add_argument('--mode', choices=['benchmark', 'full'], default='benchmark')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--benchmark-size', type=int, default=1024)
    args = p.parse_args()
    if args.batch_size < 1 or args.benchmark_size < 1:
        p.error('Batch and benchmark sizes must be positive.')

    import pandas as pd
    import torch
    import transformers
    from huggingface_hub import HfApi
    from transformers import MarianTokenizer, MarianMTModel, GenerationConfig

    assert torch.cuda.is_available(), 'Run inside a GPU allocation.'
    df = pd.read_csv(args.source, dtype=str, keep_default_na=False)
    required = {'source_id', 'split', 'source_text', 'text', 'label'}
    assert required.issubset(df.columns), required - set(df.columns)
    assert df.source_id.is_unique
    assert set(df.split) == {'train', 'validation', 'test'}
    assert df.source_text.str.strip().ne('').all()
    assert set(df.label) == {'0', '1'}
    assert df.source_id.str.strip().ne('').all()
    assert df.source_text.equals(df.text), 'source_text must equal markerless text.'
    import re
    marker_regex = re.compile(r'\[[^\[\]\r\n]{1,40}\]')
    assert not df.source_text.map(lambda t: bool(marker_regex.search(t))).any()
    parent_path = args.source.parent/'preparation_manifest.json'
    parent = json.loads(parent_path.read_text())
    assert parent['protocol'] == 'chinese_sa_markerless_source_v1'
    assert digest(args.source) == parent['output_sha256'][args.source.name]
    assert parent['rows_after'] == len(df)
    assert parent['rows_per_split'] == df.groupby('split').size().to_dict()
    keys = df.source_text.str.replace(r'\s+', ' ', regex=True).str.strip()
    assert df.assign(key=keys).groupby('key').split.nunique().le(1).all()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = open(args.output/'job.lock', 'a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest_path = args.output/'translation_manifest.json'
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    model_name = 'Helsinki-NLP/opus-mt-zh-en'
    revision = previous['revision'] if previous else HfApi().model_info(model_name).sha
    manifest = {
        'protocol': 'ch_opus_markerless_v1', 'model': model_name,
        'revision': revision, 'source_sha256': digest(args.source),
        'preparation_manifest_sha256': digest(parent_path),
        'script_sha256': digest(Path(__file__)),
        'sentencepiece': __import__('sentencepiece').__version__,
        'pandas': pd.__version__,
        'source_preprocessing': 'already markerless; no further cleaning',
        'torch': torch.__version__, 'transformers': transformers.__version__,
        'batch_size': args.batch_size, 'precision': 'float32',
        'num_beams': 4, 'max_new_tokens': 511, 'do_sample': False,
        'input_truncation': False, 'english_cleaning': 'none',
        'rows': len(df),
    }
    if previous:
        assert previous == manifest, 'Protocol/input/environment changed; use a new output directory.'
    else:
        if (args.output/'translations.sqlite').exists():
            raise RuntimeError('Database exists without its original manifest.')
        write_json(manifest_path, manifest)
    tokenizer = MarianTokenizer.from_pretrained(model_name, revision=revision)
    model = MarianMTModel.from_pretrained(
        model_name, revision=revision, torch_dtype=torch.float32
    ).to('cuda').eval()
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    # Explicit decoding configuration; no inherited forced EOS at the length cap.
    gen = GenerationConfig(
        max_new_tokens=511, num_beams=4, do_sample=False, early_stopping=True,
        length_penalty=1.0, decoder_start_token_id=model.config.decoder_start_token_id,
        eos_token_id=model.config.eos_token_id, pad_token_id=model.config.pad_token_id,
        forced_eos_token_id=None, use_cache=True,
    )
    db = sqlite3.connect(args.output/'translations.sqlite')
    db.execute('PRAGMA synchronous=FULL')
    db.execute('CREATE TABLE IF NOT EXISTS translations (source_id TEXT PRIMARY KEY, translation TEXT NOT NULL, seconds REAL)')
    db.execute('CREATE TABLE IF NOT EXISTS failures (source_id TEXT PRIMARY KEY, status TEXT NOT NULL, partial_translation TEXT NOT NULL, source_tokens INTEGER)')
    db.commit()
    completed = {row[0] for row in db.execute('SELECT source_id FROM translations')}
    completed |= {row[0] for row in db.execute('SELECT source_id FROM failures')}
    assert completed.issubset(set(df.source_id)), 'Unknown IDs in cache.'
    print(f'Source rows: {len(df)} | cached attempts: {len(completed)}', flush=True)
    write_json(args.output/'failure_policy.json', {
        'version': 2, 'script_sha256': digest(Path(__file__)),
        'policy': 'Keep successful rows; record input_length_exceeded, generation_limit_reached and empty_translation separately. Do not silently exclude rows.',
        'fatal_errors': 'CUDA, disk, model and unexpected errors still stop the job.',
    })
    if args.mode == 'benchmark':
        # Fixed random sample, translated afresh for unbiased timing on reruns.
        work = df.sample(n=min(args.benchmark_size, len(df)), random_state=42)
    else:
        work = df.loc[~df.source_id.isin(completed)]
    work = work.reset_index(drop=True)

    def translate(texts):
        lengths = [len(ids) for ids in tokenizer(texts, truncation=False)['input_ids']]
        limit = min(512, model.config.max_position_embeddings)
        results = [dict(status='input_length_exceeded', partial_translation='',
                        source_tokens=n, translated_text='') for n in lengths]
        valid = [i for i, n in enumerate(lengths) if n <= limit]
        if valid:
            encoded = tokenizer([texts[i] for i in valid], padding=True,
                                truncation=False, return_tensors='pt')
            encoded = {k: v.to('cuda') for k, v in encoded.items()}
            with torch.inference_mode():
                generated = model.generate(**encoded, generation_config=gen)
            token_rows = generated[:, 1:].tolist()
            decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
            for i, tokens, text_out in zip(valid, token_rows, decoded):
                status = classify_translation(tokens, text_out, model.config.eos_token_id)
                results[i] = dict(status=status, source_tokens=lengths[i],
                                  translated_text=text_out if status == 'ok' else '',
                                  partial_translation=text_out if status != 'ok' else '')
        return results

    benchmark_records = []

    if len(work):
        translate(['这是一个简短的例子。'] * min(args.batch_size, 4))
        torch.cuda.synchronize()
    start = time.perf_counter()
    for offset in range(0, len(work), args.batch_size):
        batch = work.iloc[offset:offset+args.batch_size]
        batch_start = time.perf_counter()
        try:
            outputs = translate(batch.source_text.tolist())
        except Exception as exc:
            save_csv(batch, args.output/'failed_batch.csv')
            write_json(args.output/'last_error.json', {'error': str(exc), 'source_ids': batch.source_id.tolist()})
            raise
        seconds = time.perf_counter() - batch_start
        if args.mode == 'full':
            with db:
                for sid, out in zip(batch.source_id, outputs):
                    if out['status'] == 'ok':
                        db.execute('INSERT INTO translations VALUES (?,?,?)',
                                   (sid, out['translated_text'], seconds/len(batch)))
                    else:
                        db.execute('INSERT INTO failures VALUES (?,?,?,?)',
                                   (sid, out['status'], out['partial_translation'], out['source_tokens']))
                        print(f"Recorded failure: {sid}: {out['status']}", flush=True)
        else:
            for row, out in zip(batch.to_dict('records'), outputs):
                benchmark_records.append({**row, **out})
        done = offset + len(batch)
        if done % (args.batch_size*20) == 0 or done == len(work):
            elapsed = time.perf_counter()-start
            print(f'{done}/{len(work)} | {done/elapsed:.2f} tweets/s | remaining {(len(work)-done)*elapsed/done/3600:.2f} h', flush=True)
    elapsed = time.perf_counter()-start
    if args.mode == 'benchmark':
        records = pd.DataFrame(benchmark_records)
        save_csv(records.loc[records.status.ne('ok')], args.output/'benchmark_failures.csv')
        rate = len(work)/elapsed
        result = {'gpu': torch.cuda.get_device_name(0), 'sample_rows': len(work),
                  'seconds': elapsed, 'tweets_per_second': rate,
                  'status_counts': records.status.value_counts().to_dict(),
                  'estimated_full_translation_hours': len(df)/rate/3600,
                  'note': 'Estimate excludes model download, queue and export; allow 20-30% margin.'}
        write_json(args.output/'benchmark.json', result)
        print(json.dumps(result, indent=2), flush=True)
        db.close()
        return
    translations = dict(db.execute('SELECT source_id, translation FROM translations'))
    failures = {r[0]: {'status': r[1], 'partial_translation': r[2], 'source_tokens': r[3]}
                for r in db.execute('SELECT source_id, status, partial_translation, source_tokens FROM failures')}
    assert not set(translations) & set(failures)
    assert set(translations) | set(failures) == set(df.source_id)
    df['translated_text'] = df.source_id.map(translations).fillna('')
    df['translation_status'] = df.source_id.map(
        lambda sid: failures[sid]['status'] if sid in failures else 'ok')
    failed_output = df.loc[df.translation_status.ne('ok')].copy()
    failed_output['partial_translation'] = failed_output.source_id.map(lambda sid: failures[sid]['partial_translation'])
    failed_output['source_tokens'] = failed_output.source_id.map(lambda sid: failures[sid]['source_tokens'])
    save_csv(failed_output, args.output/'translation_failures.csv')
    counts = df.groupby(['split', 'label', 'translation_status']).size().rename('rows').reset_index()
    save_csv(counts, args.output/'translation_status_counts.csv')
    good = df.loc[df.translation_status.eq('ok')].copy()
    assert good.translated_text.str.strip().ne('').all()
    good['english_key'] = good.translated_text.str.replace(r'\s+', ' ', regex=True).str.strip()
    crossing = good.groupby('english_key').split.nunique()
    collision_keys = crossing.index[crossing.gt(1)]
    save_csv(good.loc[good.english_key.isin(collision_keys)], args.output/'english_cross_split_collisions.csv')
    hashes = {}
    for split in ['train', 'validation', 'test']:
        path = args.output/f'{split}.csv'
        save_csv(df.loc[df.split.eq(split)], path)
        hashes[split] = digest(path)
    report = {'rows': len(df), 'successful_rows': len(translations),
              'failed_rows': len(failures), 'output_sha256': hashes,
              'english_cross_split_groups': len(collision_keys),
              'status': 'TRANSLATION_ATTEMPTS_COMPLETE_REVIEW_REQUIRED',
              'note': 'All source rows preserved. Failed rows have blank translated_text and explicit status. Review failures, paired exclusions, collisions and preprocessing before classification.'}
    write_json(args.output/'TRANSLATION_COMPLETE.json', report)
    print(json.dumps(report, indent=2), flush=True)
    db.close()


if __name__ == '__main__':
    main()
