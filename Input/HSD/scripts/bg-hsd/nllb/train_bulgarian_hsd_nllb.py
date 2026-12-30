#!/usr/bin/env python3
"""Bulgarian HSD on NLLB translations, with paired OPUS evaluation."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
os.environ.setdefault('DISABLE_SAFETENSORS_CONVERSION', 'true')
from pathlib import Path
import platform
import time
import math

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
import shutil
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainerCallback, TrainingArguments, set_seed)
from safetensors.torch import save_file, load_file

LABEL_NAMES = ['non-hateful', 'hateful']
MODEL = 'google-bert/bert-base-uncased'
PROTOCOL = 'bulgarian_hsd_nllb_shared_training_v1'
SEEDS = (42, 123, 456)



def save_json(path, obj):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def metrics(prediction):
    logits = prediction.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    predicted = logits.argmax(-1)
    p, r, f, _ = precision_recall_fscore_support(
        prediction.label_ids, predicted, labels=list(range(2)), average='macro', zero_division=0)
    _, _, weighted, _ = precision_recall_fscore_support(
        prediction.label_ids, predicted, labels=list(range(2)), average='weighted', zero_division=0)
    return dict(accuracy=float(accuracy_score(prediction.label_ids, predicted)),
                macro_precision=float(p), macro_recall=float(r), macro_f1=float(f),
                weighted_f1=float(weighted))


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        inputs = dict(inputs)
        labels = inputs.pop('labels')
        outputs = model(**inputs)
        loss = torch.nn.functional.cross_entropy(
            outputs.logits, labels, weight=self.class_weights.to(outputs.logits.device))
        return (loss, outputs) if return_outputs else loss


class BestWeightsOnly(TrainerCallback):
    """One best model; atomic replacement uses at most two weight files."""
    def __init__(self, run, tokenizer):
        self.run = run
        self.folder = run / 'selected_model'
        self.tokenizer = tokenizer
        self.best = float('inf')
        self.best_step = None

    def on_log(self, args, state, control, logs=None, **kwargs):
        save_json(self.run / 'progress.json', dict(step=state.global_step,
            max_steps=state.max_steps, epoch=state.epoch, updated_at=time.time(), metrics=logs or {}))
        return control

    def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
        loss = float(metrics['eval_loss'])
        if not math.isfinite(loss):
            raise RuntimeError('Non-finite validation loss; inspect training before continuing.')
        save_json(self.run / 'training_history.json', state.log_history)
        if loss >= self.best:
            return control
        self.folder.mkdir(parents=True, exist_ok=True)
        model.config.save_pretrained(str(self.folder))
        self.tokenizer.save_pretrained(str(self.folder))
        # Embed selection metadata in the same atomic file as the weights.
        weights = {k: v.detach().cpu().contiguous().clone()
                   for k, v in model.state_dict().items()}
        temporary = self.folder / 'model.safetensors.tmp'
        try:
            needed = sum(t.numel() * t.element_size() for t in weights.values()) + 512 * 1024**2
            if shutil.disk_usage(self.folder).free < needed:
                raise RuntimeError('Insufficient free storage for atomic model save.')
            save_file(weights, str(temporary), metadata={
                'format': 'pt', 'best_step': str(state.global_step),
                'best_validation_loss': str(loss)})
            temporary.replace(self.folder / 'model.safetensors')
        finally:
            temporary.unlink(missing_ok=True)
        self.best, self.best_step = loss, state.global_step
        save_json(self.run / 'best_selection.json', dict(
            best_step=self.best_step, best_validation_loss=self.best))
        print(f'Best model replaced: step={self.best_step}, validation loss={loss:.6f}', flush=True)
        return control


SPLITS = ('train', 'validation', 'test')
LABEL_MAP = {'0': 'non-hateful', '1': 'hateful'}


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def text_key(series):
    return series.map(lambda t: ' '.join(t.split()))


def check_pairs(frame):
    if not frame.source_id.is_unique or frame.source_id.str.strip().eq('').any():
        raise ValueError('Invalid source IDs')
    for col in ('text_bg', 'text_en_opus', 'text_en_nllb'):
        key = text_key(frame[col])
        if key.eq('').any() or frame.groupby(key).archive_split.nunique().gt(1).any():
            raise ValueError(f'Blank text or cross-split overlap: {col}')


def load_shared(data_dir):
    preparation_path = data_dir.resolve() / 'manifest.json'
    preparation = json.loads(preparation_path.read_text())
    if (preparation.get('status') != 'EXPORT_VERIFIED'
            or preparation.get('dataset') != 'bulgarian_hsd_opus_nllb_shared_v1'
            or preparation.get('rows') != 101501
            or preparation.get('excluded_rows') != 605):
        raise ValueError('Expected verified Bulgarian HSD export')
    if preparation.get('model_input_columns') != {'opus': ['text_en_opus'], 'nllb': ['text_en_nllb']}:
        raise ValueError('Unexpected model input mapping')
    frames, hashes = {}, {}
    expected_counts = {
        'train': {'0': 69928, '1': 1282},
        'validation': {'0': 14845, '1': 297},
        'test': {'0': 14903, '1': 246},
    }
    for split in SPLITS:
        name = f'{split}.csv'
        path = data_dir / name
        hashes[split] = sha256(path)
        if hashes[split] != preparation['files'][name]['sha256']:
            raise ValueError(f'Hash mismatch: {name}')
        frame = read_csv(path)
        actual = {k: int(v) for k, v in frame.label.value_counts().items()}
        if actual != preparation['label_counts_per_split'][split] or actual != expected_counts[split] or len(frame) != preparation['rows_per_split'][split]:
            raise ValueError(f'Unexpected labels in {split}')
        frame['labels'] = frame.label.astype('int64')
        if not frame.archive_split.eq(split).all():
            raise ValueError(f'Unexpected split: {split}')
        frames[split] = frame
        print(split, actual, flush=True)
    check_pairs(pd.concat(frames.values(), ignore_index=True))
    return frames, hashes, preparation_path, preparation


def aligned_predictions(folder, target, exact=False):
    path = folder / 'test_predictions.csv'
    pred = read_csv(path)
    if pred.source_id.str.strip().eq('').any():
        raise ValueError(f'Blank source_id in {path}')
    pred = pred.set_index('source_id', verify_integrity=True)
    if not target.index.isin(pred.index).all() or (exact and len(pred) != len(target)):
        raise ValueError(f'Test IDs do not match expected selection in {path}')
    for field in ('true_label', 'predicted_label'):
        if not pred[field].isin({'0', '1'}).all():
            raise ValueError(f'Invalid {field} in {path}')
    pred = pred.loc[target.index]
    if not pred.true_label.eq(target).all():
        raise ValueError(f'Gold labels differ in {path}')
    return pred.predicted_label.astype(int).to_numpy()


def load_opus(root, test, preparation):
    target = test.set_index('source_id').label
    reference = Path(preparation['opus_reference_dir'])
    full = read_csv(reference / 'test.csv').set_index('source_id', verify_integrity=True)
    expected_hashes = {split: preparation['opus_reference_files_sha256'][f'{split}.csv']
                       for split in SPLITS}
    if sha256(reference / 'test.csv') != expected_hashes['test']:
        raise ValueError('Original OPUS evaluation CSV hash differs from export manifest')
    predictions, revisions = {}, set()
    for seed in SEEDS:
        folder = root / f'seed_{seed}'
        meta = json.loads((folder / 'manifest.json').read_text())
        if not (folder / 'COMPLETE.json').is_file():
            raise ValueError(f'OPUS run incomplete: {folder}')
        if ((meta['task'], meta['language'], meta['condition'], meta['seed'], meta['model'])
                != ('HSD', 'bg', 'opus', seed, MODEL)
                or meta['file_sha256'] != expected_hashes):
            raise ValueError(f'Wrong OPUS reference run: {folder}')
        revisions.add(meta['model_revision'])
        all_predictions = aligned_predictions(folder, full.label, exact=True)
        if not full.loc[target.index, 'label'].eq(target).all():
            raise ValueError('Shared gold labels differ from OPUS reference')
        predictions[seed] = pd.Series(all_predictions, index=full.index).loc[target.index].to_numpy()
    if len(revisions) != 1:
        raise ValueError('OPUS seeds used different encoder revisions')
    return revisions.pop(), predictions


def macro_from_counts(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    denom = cm.sum(axis=-1) + cm.sum(axis=-2)
    return np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float),
                     where=denom != 0).mean(axis=-1)


def paired_bootstrap(gold, predicted):
    # Collapse joint outcome patterns; multinomial weights exactly reproduce
    # sampling test IDs with replacement, shared across all seeds/conditions.
    patterns, frequency = np.unique(np.column_stack([gold, *predicted]),
                                    axis=0, return_counts=True)
    hist = np.zeros((len(patterns), 6, 4))
    for j in range(6):
        hist[np.arange(len(patterns)), j, patterns[:, 0] * 2 + patterns[:, j+1]] = 1
    weights = np.random.default_rng(2026).multinomial(
        len(gold), frequency / len(gold), size=10_000)
    cm = (weights @ hist.reshape(len(patterns), 24)).reshape(-1, 3, 2, 2, 2)
    scores = macro_from_counts(cm)
    return np.quantile(100 * (scores[..., 1] - scores[..., 0]).mean(axis=1), [.025, .975])


def compare(root, test, baseline, hashes, revision):
    target = test.set_index('source_id').label
    gold = target.astype(int).to_numpy()
    rows, prediction_columns = [], []
    for seed in SEEDS:
        folder = root / 'HSD' / 'bg' / 'nllb' / f'seed_{seed}'
        if not (folder / 'COMPLETE.json').is_file():
            raise ValueError(f'NLLB run incomplete: {folder}')
        meta = json.loads((folder / 'manifest.json').read_text())
        if (meta['file_sha256'] != hashes or meta['model_revision'] != revision
                or meta['seed'] != seed or meta['condition'] != 'nllb'):
            raise ValueError(f'NLLB prediction provenance mismatch: {folder}')
        nllb = aligned_predictions(folder, target, exact=True)
        opus = baseline[seed]
        prediction_columns.extend([opus, nllb])
        row = dict(seed=seed, test_rows=len(gold))
        for condition, pred in [('opus', opus), ('nllb', nllb)]:
            score = metrics(argparse.Namespace(predictions=np.eye(2)[pred], label_ids=gold))
            row.update({f'{condition}_{key}': value for key, value in score.items()})
            _, _, label_f1, _ = precision_recall_fscore_support(
                gold, pred, labels=[0, 1], average=None, zero_division=0)
            row.update({f'{condition}_f1_label_{i}': float(x) for i, x in enumerate(label_f1)})
        row['delta_macro_f1_pp'] = 100 * (row['nllb_macro_f1'] - row['opus_macro_f1'])
        rows.append(row)
    low, high = paired_bootstrap(gold, prediction_columns)
    scores = pd.DataFrame(rows)
    summary = dict(test_rows=len(gold), seeds=list(SEEDS), bootstrap_replicates=10000,
                   bootstrap_rng_seed=2026, opus_macro_f1_mean=float(scores.opus_macro_f1.mean()),
                   nllb_macro_f1_mean=float(scores.nllb_macro_f1.mean()),
                   delta_macro_f1_pp=float(scores.delta_macro_f1_pp.mean()),
                   ci95_low_pp=float(low), ci95_high_pp=float(high),
                   interpretation='Shared test set; training and validation selections differ.')
    temporary = root / 'paired_opus_nllb_results.tmp.csv'
    scores.to_csv(temporary, index=False)
    temporary.replace(root / 'paired_opus_nllb_results.csv')
    save_json(root / 'paired_opus_nllb_summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--opus-runs', type=Path, required=True,
                        help='Existing OPUS folder containing seed_42, seed_123, seed_456')
    parser.add_argument('--mode', choices=('check', 'train', 'compare'), default='train')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--restart-incomplete', action='store_true',
        help='Explicitly restart interrupted training from pretrained weights, discarding its best weights.')
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    frames, hashes, preparation_path, preparation = load_shared(args.data_dir)
    protocol_root = args.output_root.resolve() / PROTOCOL
    revision, baseline = load_opus(args.opus_runs, frames['test'], preparation)
    if args.mode == 'check':
        print('Shared export and all three OPUS prediction files validated.')
        return
    if args.mode == 'compare':
        compare(protocol_root, frames['test'], baseline, hashes, revision)
        return
    if args.seed not in SEEDS:
        parser.error('Use seed 42, 123 or 456')
    text_columns = ['text_en_nllb']
    if importlib.metadata.version('transformers') != '4.57.1':
        raise RuntimeError('This script targets transformers==4.57.1; use the environment described in README.')
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU: submit with sbatch, not directly on a login node.')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise RuntimeError('This script is intended for one process / one GPU.')
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    protocol_root = args.output_root.resolve() / PROTOCOL
    run = protocol_root / 'HSD' / 'bg' / 'nllb' / f'seed_{args.seed}'
    run.mkdir(parents=True, exist_ok=True)
    # Keep the file descriptor alive until process exit; prevents duplicate seed jobs.
    lock = (run / '.run.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('This condition and seed are already running.')
    # Fail early if this GPU cannot execute kernels with the installed torch build.
    probe = torch.nn.Linear(4, 2).cuda()
    probe(torch.ones(2, 4, device='cuda')).sum().backward()
    torch.cuda.synchronize()
    del probe
    torch.cuda.empty_cache()

    shared_path = protocol_root / 'shared_data.json'
    shared = dict(file_sha256=hashes, preparation_sha256=sha256(preparation_path))
    with (protocol_root / '.metadata.lock').open('a') as metadata_lock:
        fcntl.flock(metadata_lock, fcntl.LOCK_EX)
        if shared_path.exists() and json.loads(shared_path.read_text()) != shared:
            raise RuntimeError('Dataset differs from other runs in this protocol.')
        save_json(shared_path, shared)
    counts = frames['train'].labels.value_counts().reindex(range(2), fill_value=0)
    if (counts == 0).any():
        raise ValueError('Training data must contain both labels.')
    weights = torch.tensor(len(frames['train']) / (2 * counts.to_numpy()), dtype=torch.float32)
    versions = {name: importlib.metadata.version(name) for name in
                ('torch', 'transformers', 'datasets', 'accelerate', 'tokenizers', 'numpy', 'pandas', 'scikit-learn', 'huggingface-hub')}
    existing = json.loads((run / 'manifest.json').read_text()) if (run / 'manifest.json').exists() else None
    settings = dict(learning_rate=1e-5, num_train_epochs=5, per_device_train_batch_size=16,
                    per_device_eval_batch_size=16, weight_decay=0.05,
                    logging_steps=50, metric_for_best_model='eval_loss',
                    greater_is_better=False, fp16=False, bf16=False, seed=args.seed,
                    data_seed=args.seed, gradient_accumulation_steps=1,
                    optim='adamw_torch', lr_scheduler_type='linear', warmup_steps=0,
                    max_grad_norm=1.0, group_by_length=False)
    manifest = dict(protocol=PROTOCOL, task='HSD', language='bg', condition='nllb',
                    model=MODEL, model_revision=revision, seed=args.seed, file_sha256=hashes,
                    text_columns=text_columns, preparation_sha256=sha256(preparation_path),
                    script_sha256=sha256(Path(__file__)),
                    class_weighting='balanced_train_only',
                    translation_policy='paired_archived_translations_preserved',
                    tokenizer_policy='pretrained_tokenizer_unchanged',
                    label_names=LABEL_NAMES, semantic_label_mapping_verified=True,
                    preparation_label_mapping=LABEL_MAP,
                    class_weights=weights.tolist(), versions=versions,
                    max_length=128, padding='max_length', truncation='longest_first', evaluation='epoch', settings=settings,
                    storage_policy='best_weights_only_no_training_resume',
                    reference_repo_commit='fa3bea56a64e97ab60af1379bbd99268f6d03c75')
    if existing and existing != manifest:
        raise RuntimeError('Manifest differs from saved run (data/settings/packages). Use the original environment or a new output root.')
    if (run / 'COMPLETE.json').exists():
        print(f'Already complete and manifest verified: {run}', flush=True)
        return
    if (run / 'TRAINING_STARTED.json').exists() and not (run / 'training_finished.json').exists():
        if not args.restart_incomplete:
            raise RuntimeError('Interrupted weights-only run cannot resume. Use --restart-incomplete to explicitly restart all five epochs.')
        for old in (run / 'selected_model/model.safetensors',
                    run / 'selected_model/model.safetensors.tmp', run / 'best_selection.json'):
            old.unlink(missing_ok=True)

    save_json(run / 'manifest.json', manifest)
    stamp = str(time.time_ns())
    save_json(run / f'invocation_{stamp}.json', dict(python=platform.python_version(),
        gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
        slurm_job_id=os.environ.get('SLURM_JOB_ID'), data_dir=str(args.data_dir.resolve())))

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision, use_fast=True)
    datasets = {}
    token_audit = {}
    for split, frame in frames.items():
        dataset = Dataset.from_pandas(frame[text_columns + ['labels']], preserve_index=False)
        # Inspect pre-truncation pair lengths without changing any text.
        over_limit, max_tokens = 0, 0
        for start in range(0, len(frame), 1024):
            part = frame.iloc[start:start + 1024]
            raw = tokenizer(part[text_columns[0]].tolist(),
                            truncation=False, padding=False, return_length=True, verbose=False)
            lengths = np.asarray(raw['length'])
            over_limit += int((lengths > 128).sum())
            max_tokens = max(max_tokens, int(lengths.max()))
        del raw
        token_audit[split] = dict(rows=len(frame), texts_over_128=over_limit,
                                 max_text_tokens=max_tokens)
        datasets[split] = dataset.map(lambda batch: tokenizer(
            batch[text_columns[0]], truncation='longest_first',
            max_length=128, padding='max_length'), batched=True,
            remove_columns=text_columns, keep_in_memory=True,
            load_from_cache_file=False, desc=f'Tokenising {split}')
    save_json(run / 'tokenization_audit.json', token_audit)

    finished = run / 'training_finished.json'
    selected = run / 'selected_model'
    model = AutoModelForSequenceClassification.from_pretrained(
        str(selected) if finished.exists() else MODEL,
        **({} if finished.exists() else dict(revision=revision, num_labels=2, torch_dtype=torch.float32, use_safetensors=False,
            id2label=dict(enumerate(LABEL_NAMES)), label2id={v: k for k, v in enumerate(LABEL_NAMES)})))
    if model.config.num_labels != 2:
        raise RuntimeError('Classifier must have two output classes.')
    vocab_size = model.get_input_embeddings().num_embeddings
    if len(tokenizer) != vocab_size:
        raise RuntimeError('Unexpected tokenizer/embedding size; do not resize silently.')
    if model.config.max_position_embeddings < 128:
        raise RuntimeError('Model position limit below requested 128.')
    model.config.pad_token_id = tokenizer.pad_token_id
    if model.get_input_embeddings().padding_idx != tokenizer.pad_token_id:
        raise RuntimeError('Model embedding padding index differs from tokenizer.')
    if not finished.exists():
        weight_bytes = sum(t.numel() * t.element_size() for t in model.state_dict().values())
        existing_bytes = (selected / 'model.safetensors').stat().st_size if (selected / 'model.safetensors').exists() else 0
        required_free = max(4 * 1024**3, 2 * weight_bytes - existing_bytes + 1024**3)
        free = shutil.disk_usage(run).free
        print(f'Storage: free={free/1024**3:.2f} GiB; needed for atomic best-weight saves={required_free/1024**3:.2f} GiB', flush=True)
        if free < required_free:
            raise RuntimeError('Insufficient free space for atomic best-model replacement. Free storage before training.')
    for split, dataset in datasets.items():
        for ids in dataset['input_ids']:
            if not ids or min(ids) < 0 or max(ids) >= vocab_size:
                raise ValueError(f'{split}: token ID outside model embedding table.')
    best_callback = BestWeightsOnly(run, tokenizer)
    training_args = TrainingArguments(output_dir=str(run / 'checkpoints'), **settings,
        eval_strategy='epoch', save_strategy='no', logging_strategy='steps',
        load_best_model_at_end=False, report_to='none',
        dataloader_num_workers=0, eval_accumulation_steps=32, disable_tqdm=True)
    trainer = WeightedTrainer(model=model, args=training_args, class_weights=weights,
        train_dataset=datasets['train'], eval_dataset=datasets['validation'],
        callbacks=[best_callback], processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=metrics)
    started = time.monotonic()
    if not finished.exists():
        save_json(run / 'TRAINING_STARTED.json', dict(seed=args.seed, started_at=time.time()))
        print(f'Fresh training, condition=nllb, seed={args.seed}; best weights only; output={run}', flush=True)
        result = trainer.train()
        if trainer.state.global_step < trainer.state.max_steps:
            raise RuntimeError('Training did not reach the planned final step; no test evaluation performed.')
        if best_callback.best_step is None:
            raise RuntimeError('No validation-selected model was saved.')
        trainer.model.load_state_dict(load_file(str(selected / 'model.safetensors'), device='cpu'))
        save_json(run / 'training_history.json', trainer.state.log_history)
        save_json(run / 'train_metrics.json', result.metrics)
        save_json(finished, dict(best_model=str(selected), best_step=best_callback.best_step,
                                best_validation_loss=best_callback.best,
                                global_step=trainer.state.global_step))
    else:
        print('Training already finished: evaluating saved selected model.', flush=True)
    prediction = trainer.predict(datasets['test'], metric_key_prefix='test')
    logits = prediction.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    true = prediction.label_ids
    if not np.array_equal(true, frames['test'].labels.to_numpy()):
        raise RuntimeError('Prediction row ordering differs from test CSV.')
    predicted = logits.argmax(-1)
    probabilities = torch.softmax(torch.as_tensor(logits, dtype=torch.float32), dim=-1).numpy()
    output = pd.DataFrame(dict(source_id=frames['test'].source_id.to_numpy(),
                               true_label=true, predicted_label=predicted))
    for index in range(2):
        output[f'probability_{index}'] = probabilities[:, index]
    temporary = run / 'test_predictions.tmp.csv'
    output.to_csv(temporary, index=False)
    temporary.replace(run / 'test_predictions.csv')
    np.savez_compressed(run / 'test_logits.npz', logits=logits, labels=true,
                        source_ids=output.source_id.to_numpy(dtype=str))
    save_json(run / 'test_metrics.json', prediction.metrics)
    save_json(run / 'classification_report.json', classification_report(true, predicted,
        labels=list(range(2)), target_names=LABEL_NAMES, output_dict=True, zero_division=0))
    save_json(run / 'COMPLETE.json', dict(task='HSD', language='bg', condition='nllb',
        seed=args.seed, gpu=torch.cuda.get_device_name(0),
        training=json.loads(finished.read_text()), test_metrics=prediction.metrics,
        training_and_evaluation_seconds_this_invocation=time.monotonic() - started))
    print(json.dumps(prediction.metrics, indent=2), flush=True)
    print(f'Completed and saved: {run}', flush=True)


if __name__ == '__main__':
    main()
