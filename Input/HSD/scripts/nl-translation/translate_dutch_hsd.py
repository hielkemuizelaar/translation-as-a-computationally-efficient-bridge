#!/usr/bin/env python3
"""Translate MHC Dutch locally with OPUS; resumable SQLite cache, immutable inputs."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time

MODEL = 'Helsinki-NLP/opus-mt-nl-en'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    if not fields or len(fields) != len(set(fields)):
        raise ValueError(f'Invalid columns: {path}')
    if any(None in r or any(v is None for v in r.values()) for r in rows):
        raise ValueError(f'Malformed CSV: {path}')
    return fields, rows

def atomic_json(path, obj):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)

def export_csv(path, fields, rows):
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)
    loaded_fields, loaded = read_csv(tmp)
    if loaded_fields != fields or loaded != rows:
        raise RuntimeError('CSV roundtrip mismatch')
    tmp.replace(path)

def validate(source):
    manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['status'] != 'SOURCE_GROUPED_TRANSLATION_PENDING':
        raise ValueError('Unexpected source manifest status')
    hashes = {}
    for name in ('opus_translation_input.csv', 'source_with_metadata.csv'):
        hashes[name] = sha(source / name)
        if hashes[name] != manifest['outputs'][name]['sha256']:
            raise ValueError(f'Input hash mismatch: {name}')
    fields, rows = read_csv(source / 'source_with_metadata.csv')
    _, inputs = read_csv(source / 'opus_translation_input.csv')
    if len(rows) != manifest['rows'] or not rows:
        raise ValueError('Unexpected input count')
    if len({r['source_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate source IDs')
    if inputs != [{k: r[k] for k in ('source_id', 'text_nl')} for r in rows]:
        raise ValueError('Translation input not aligned with metadata')
    for r in rows:
        if not r['source_id'].strip() or not r['text_nl'].strip():
            raise ValueError('Blank ID or source text')
        if r['label'] != {'hateful': '1', 'non-hateful': '0'}[r['label_gold']]:
            raise ValueError('Label mismatch')
    if 'text_en' in fields:
        raise ValueError('Input already contains text_en')
    return fields, rows, hashes

def run(args):
    fields, rows, hashes = validate(args.source_dir)
    print(f'Validated {len(rows):,} paired source rows', flush=True)
    if args.validate_only:
        return
    import torch
    import transformers
    from huggingface_hub import HfApi
    from transformers import MarianMTModel, MarianTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; submit the GPU sbatch job')
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    # Lock lifetime spans loading, translation and exports; OS releases it on exit.
    with (out / '.translation.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another translation job is using this output directory')
        protocol = dict(input_hashes=hashes, model=MODEL, batch_size=args.batch_size,
                        num_beams=4, max_length=512, do_sample=False,
                        precision='float32', seed=42,
                        torch_version=torch.__version__, transformers_version=transformers.__version__)
        settings_path = out / 'settings.json'
        if settings_path.exists():
            settings = json.loads(settings_path.read_text())
            if settings['protocol'] != protocol:
                raise ValueError('Resume settings/input changed; use a new output directory')
            revision = settings['revision']
        else:
            revision = HfApi().model_info(MODEL).sha
            settings = {'protocol': protocol, 'revision': revision}
            atomic_json(settings_path, settings)
        transformers.set_seed(42)
        torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        db = sqlite3.connect(out / 'translations.sqlite')
        db.execute('CREATE TABLE IF NOT EXISTS translations (text_nl TEXT PRIMARY KEY, text_en TEXT NOT NULL, hit_limit INTEGER NOT NULL)')
        db.commit()
        cached = {a: (b, c) for a, b, c in db.execute('SELECT * FROM translations')}
        unique = list(dict.fromkeys(r['text_nl'] for r in rows))
        pending = [t for t in unique if t not in cached]
        print(f'Unique texts: {len(unique)}; cached: {len(unique)-len(pending)}; pending: {len(pending)}', flush=True)
        if pending:
            tokenizer = MarianTokenizer.from_pretrained(MODEL, revision=revision)
            model = MarianMTModel.from_pretrained(MODEL, revision=revision, use_safetensors=False).float().to('cuda').eval()
            # Never silently truncate the deliberately perturbed test cases.
            lengths = [len(tokenizer(t, truncation=False)['input_ids']) for t in pending]
            max_source = int(model.config.max_position_embeddings)
            if max(lengths) > max_source:
                raise ValueError(f'Source exceeds model limit {max_source}; inspect before translating')
            start = time.monotonic()
            for i in range(0, len(pending), args.batch_size):
                texts = pending[i:i + args.batch_size]
                batch = tokenizer(texts, return_tensors='pt', padding=True, truncation=False).to('cuda')
                with torch.inference_mode():
                    generated = model.generate(**batch, num_beams=4, do_sample=False,
                                               max_length=512, num_return_sequences=1)
                english = tokenizer.batch_decode(generated, skip_special_tokens=True)
                for source, target, ids in zip(texts, english, generated.tolist()):
                    # forced EOS can mask a length-cap stop: flag all cap-length outputs.
                    eos_positions = [j for j, token in enumerate(ids) if j > 0 and token == tokenizer.eos_token_id]
                    length = eos_positions[0] + 1 if eos_positions else len(ids)
                    hit_limit = int(length >= 512)
                    cached[source] = (target, hit_limit)
                    db.execute('INSERT INTO translations VALUES (?, ?, ?)', (source, target, hit_limit))
                db.commit()
                print(f'{min(i+args.batch_size,len(pending))}/{len(pending)} newly translated | {time.monotonic()-start:.1f}s', flush=True)
        db.close()
        translated, paired, audit = [], [], []
        for r in rows:
            en, capped = cached[r['text_nl']]
            translated.append({'source_id': r['source_id'], 'text_en': en})
            paired.append({**r, 'text_en': en})
            audit.append({'source_id': r['source_id'], 'blank_translation': str(not en.strip()),
                          'hit_length_limit': str(bool(capped)),
                          'unchanged_text': str(en.strip() == r['text_nl'].strip())})
        for name, digest in hashes.items():
            if sha(args.source_dir / name) != digest:
                raise RuntimeError('Source changed while translating')
        export_csv(out / 'translations.csv', ['source_id', 'text_en'], translated)
        export_csv(out / 'paired_translated.csv', fields + ['text_en'], paired)
        export_csv(out / 'translation_audit.csv', list(audit[0]), audit)
        flags = {key: sum(r[key] == 'True' for r in audit) for key in list(audit[0])[1:]}
        atomic_json(out / 'manifest.json', {
            **settings, 'status': 'TRANSLATED_REVIEW_REQUIRED', 'rows': len(rows),
            'unique_source_texts': len(unique), 'quality_flags': flags,
            'splits_assigned': False, 'labels_modified': False,
            'english_cross_group_overlap_checked': False,
            'files': {n: sha(out/n) for n in ('translations.csv', 'paired_translated.csv', 'translation_audit.csv')},
        })
        print(f'Completed: {out}\nQuality flags: {flags}\nReview English overlap before splitting.', flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    base = Path(os.getenv("TRANSLATION_PROJECT", "~/giulia-translation")).expanduser() / "data/HSD/nl"
    p.add_argument('--source-dir', type=Path, default=base/'mhc_source_grouped_v1')
    p.add_argument('--output-dir', type=Path, default=base/'mhc_opus_translated_v1')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--validate-only', action='store_true')
    args = p.parse_args()
    if args.batch_size < 1:
        p.error('--batch-size must be positive')
    run(args)
