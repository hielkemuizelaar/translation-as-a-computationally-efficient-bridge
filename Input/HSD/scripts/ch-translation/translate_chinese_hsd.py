#!/usr/bin/env python3
"""Translate Chinese HSD locally with OPUS; resumable SQLite cache, immutable inputs."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time

MODEL = 'Helsinki-NLP/opus-mt-zh-en'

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
    input_file = source / 'opus_translation_input.csv'
    hashes = {input_file.name: sha(input_file)}
    fields, inputs = read_csv(input_file)
    expected_columns = ['source_id', 'text_zh']
    if fields != expected_columns or not inputs:
        raise ValueError(f'Expected a non-empty CSV with header {expected_columns}')
    if any(not r['source_id'].strip() or not r['text_zh'].strip() for r in inputs):
        raise ValueError('Blank ID or source text')
    if len({r['source_id'] for r in inputs}) != len(inputs):
        raise ValueError('Duplicate source IDs')
    manifest_path = source / 'manifest.json'
    metadata_path = source / 'source_with_metadata.csv'
    rows = inputs
    if metadata_path.is_file():
        hashes[metadata_path.name] = sha(metadata_path)
        fields, rows = read_csv(metadata_path)
        if not set(expected_columns) <= set(fields) or 'text_en' in fields:
            raise ValueError('Unexpected metadata columns')
        if inputs != [{k: row[k] for k in expected_columns} for row in rows]:
            raise ValueError('Translation input not aligned with metadata')
    if manifest_path.is_file():
        hashes[manifest_path.name] = sha(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if (manifest.get('status') != 'TRANSLATION_PENDING'
                or manifest.get('rows') != len(inputs)):
            raise ValueError('Unexpected source manifest status or row count')
        for name, digest in hashes.items():
            if name != manifest_path.name and digest != manifest['files'][name]['sha256']:
                raise ValueError(f'Input hash mismatch: {name}')
    if any(sha(source / name) != digest for name, digest in hashes.items()):
        raise RuntimeError('Source changed during validation')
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
    if out.resolve() == args.source_dir.resolve():
        raise ValueError('Output directory must differ from source directory')
    print(f'Output directory: {out}', flush=True)
    out.mkdir(parents=True, exist_ok=True)
    # Lock lifetime spans loading, translation and exports; OS releases it on exit.
    with (out / '.translation.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another translation job is using this output directory')
        protocol = dict(input_hashes=hashes, model=MODEL, batch_size=args.batch_size,
                        num_beams=4, max_length=512, do_sample=False,
                        long_source_policy="token_chunks_v1",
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
        db.execute('CREATE TABLE IF NOT EXISTS translations (text_zh TEXT PRIMARY KEY, text_en TEXT NOT NULL, hit_limit INTEGER NOT NULL, chunks INTEGER NOT NULL)')
        db.commit()
        cached = {a: (b, c, d) for a, b, c, d in db.execute('SELECT * FROM translations')}
        unique = list(dict.fromkeys(r['text_zh'] for r in rows))
        pending = [t for t in unique if t not in cached]
        print(f'Unique texts: {len(unique)}; cached: {len(unique)-len(pending)}; pending: {len(pending)}', flush=True)
        if pending:
            tokenizer = MarianTokenizer.from_pretrained(MODEL, revision=revision)
            model = MarianMTModel.from_pretrained(MODEL, revision=revision, use_safetensors=False).float().to('cuda').eval()
            max_source = int(model.config.max_position_embeddings)
            budget = max_source - tokenizer.num_special_tokens_to_add(pair=False)
            if budget <= 0:
                raise ValueError("Invalid source token budget")
            start = time.monotonic()
            for i in range(0, len(pending), args.batch_size):
                texts = pending[i:i + args.batch_size]
                encoded = tokenizer(texts, add_special_tokens=False,
                                    truncation=False, verbose=False)["input_ids"]
                chunks, owners = [], []
                for owner, ids in enumerate(encoded):
                    if not ids:
                        raise ValueError("Source tokenized to an empty sequence")
                    for offset in range(0, len(ids), budget):
                        piece = tokenizer.build_inputs_with_special_tokens(
                            ids[offset:offset + budget]
                        )
                        if len(piece) > max_source:
                            raise ValueError("Chunk exceeds model limit")
                        chunks.append(piece)
                        owners.append(owner)

                outputs = [[] for _ in texts]
                flags = [False] * len(texts)
                for j in range(0, len(chunks), args.batch_size):
                    pieces = chunks[j:j + args.batch_size]
                    batch = tokenizer.pad(
                        {"input_ids": pieces}, padding=True,
                        return_attention_mask=True, return_tensors="pt",
                    ).to("cuda")
                    with torch.inference_mode():
                        generated = model.generate(
                            **batch, num_beams=4, do_sample=False,
                            max_length=512, num_return_sequences=1,
                        )
                    decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
                    for owner, target, ids in zip(
                        owners[j:j + len(pieces)], decoded, generated.tolist(), strict=True
                    ):
                        length = next(
                            (k + 1 for k, token in enumerate(ids)
                             if k > 0 and token == tokenizer.eos_token_id),
                            len(ids),
                        )
                        outputs[owner].append(target)
                        flags[owner] |= length >= 512
                for source, parts, capped in zip(texts, outputs, flags, strict=True):
                    result = (" ".join(parts), int(capped), len(parts))
                    cached[source] = result
                    db.execute("INSERT INTO translations VALUES (?, ?, ?, ?)", (source, *result))
                db.commit()
                print(f'{min(i+args.batch_size,len(pending))}/{len(pending)} newly translated | {time.monotonic()-start:.1f}s', flush=True)
        db.close()
        translated, paired, audit = [], [], []
        for r in rows:
            en, capped, chunks = cached[r['text_zh']]
            translated.append({'source_id': r['source_id'], 'text_en': en})
            paired.append({**r, 'text_en': en})
            audit.append({'source_id': r['source_id'], 'blank_translation': str(not en.strip()),
                          'hit_length_limit': str(bool(capped)),
                          'chunked_source': str(chunks > 1),
                          'unchanged_text': str(en.strip() == r['text_zh'].strip())})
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
            'archive_splits_preserved': 'archive_split' in fields, 'labels_modified': False,
            'english_cross_split_overlap_checked': False,
            'files': {n: sha(out/n) for n in ('translations.csv', 'paired_translated.csv', 'translation_audit.csv')},
        })
        print(f'Completed: {out}\nQuality flags: {flags}\nReview English cross-split overlap before final export.', flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    base = Path(os.getenv("TRANSLATION_PROJECT", "~/giulia-translation")).expanduser() / "data/HSD/ch"
    p.add_argument('--source-dir', type=Path, default=base/'ch_hsd_opus_input_v1')
    p.add_argument('--output-dir', type=Path, default=base/'ch_hsd_opus_translated_v1')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--validate-only', action='store_true')
    args = p.parse_args()
    if args.batch_size < 1:
        p.error('--batch-size must be positive')
    run(args)
