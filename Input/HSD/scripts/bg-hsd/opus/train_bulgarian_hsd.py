#!/usr/bin/env python3
"""Paired Bulgarian HSD original/OPUS, Transformers 4.57.1; see README.md."""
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
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast
import shutil
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainerCallback, TrainingArguments, set_seed)
from safetensors.torch import save_file, load_file

LABEL_NAMES = ['non-hateful', 'hateful']
MODELS = {'original': 'rmihaylov/bert-base-bg', 'opus': 'google-bert/bert-base-uncased'}
MODEL_ID = MODELS['original']
MODEL_REVISION = '985c9aa785a4573f7d7915f49c0a3a6ff911a110'
PROTOCOL = 'bulgarian_hsd_notebook_training_v1'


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


def corrected_tokenizer(run):
    path = Path(hf_hub_download(MODEL_ID, 'tokenizer.json', revision=MODEL_REVISION))
    data = json.loads(path.read_text(encoding='utf-8'))
    model_spec = data['model']
    if model_spec['type'] != 'Unigram' or len(model_spec['vocab']) != 119547:
        raise RuntimeError('Unexpected pretrained tokenizer structure.')
    if [entry[0] for entry in model_spec['vocab'][:5]] != ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]']:
        raise RuntimeError('Unexpected special-token IDs.')
    removed = [t for t in data.get('added_tokens', []) if t['id'] >= 119547]
    if {(t['content'], t['id']) for t in removed} != {('<pad>', 119547), ('<unk>', 119548)}:
        raise RuntimeError('Unexpected out-of-range added tokens.')
    data['added_tokens'] = [t for t in data['added_tokens'] if t['id'] < 119547]
    data['model']['unk_id'] = 1
    data['padding'] = None
    data['truncation'] = None
    backend = Tokenizer.from_str(json.dumps(data, ensure_ascii=False))
    backend.post_processor = TemplateProcessing(
        single='[CLS] $A [SEP]', pair='[CLS] $A [SEP] $B:1 [SEP]:1',
        special_tokens=[('[CLS]', 2), ('[SEP]', 3)])
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token='[PAD]', unk_token='[UNK]',
        cls_token='[CLS]', sep_token='[SEP]', mask_token='[MASK]',
        bos_token='[CLS]', eos_token='[SEP]', model_max_length=512,
        padding_side='right', truncation_side='right',
    )
    tokenizer.model_input_names = ['input_ids', 'token_type_ids', 'attention_mask']
    if len(tokenizer) != 119547 or tokenizer.pad_token_id != 0 or tokenizer.unk_token_id != 1:
        raise RuntimeError('Corrected special-token IDs are inconsistent.')
    if json.loads(tokenizer.backend_tokenizer.to_str())['model']['unk_id'] != 1:
        raise RuntimeError('Unigram backend unknown-token ID is inconsistent.')
    probe = tokenizer(['Това е хубав филм.', 'Филм.', '<pad> <unk>'], padding=True)
    for ids, mask in zip(probe['input_ids'], probe['attention_mask']):
        if min(ids) < 0 or max(ids) >= 119547:
            raise RuntimeError('Tokenizer probe produced out-of-range IDs.')
        if any(token != 0 for token, active in zip(ids, mask) if not active):
            raise RuntimeError('Padding probe failed.')
    pair = tokenizer('Това е изречение.', 'Това е хипотеза.')
    if pair['input_ids'][0] != 2 or pair['input_ids'][-1] != 3 or 1 not in pair['token_type_ids']:
        raise RuntimeError('Invalid BERT pair formatting.')
    save_json(run / 'tokenizer_audit.json', dict(
        model=MODEL_ID, revision=MODEL_REVISION, original_json_sha256=sha256(path),
        corrected_json_sha256=hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        removed_added_tokens=removed, vocabulary_size=len(tokenizer),
        pad_token_id=0, unk_token_id=1, normalizer_and_segmentation_preserved=True))
    print('Corrected tokenizer: vocab=119547, PAD=0, UNK=1', flush=True)
    return tokenizer


SPLITS = ('train', 'validation', 'test')
LABEL_MAP = {'0': 'non-hateful', '1': 'hateful'}
INPUT_COLUMNS = {'original': ['text_bg'], 'opus': ['text_en']}


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def text_key(series):
    return series.map(lambda t: ' '.join(t.split()))


def check_pairs(frame):
    if not frame.source_id.is_unique or frame.source_id.str.strip().eq('').any():
        raise ValueError('Invalid source IDs')
    if not frame.label.eq(frame.Type.str.strip().map(
        {'0': '0', **{str(i): '1' for i in range(1, 6)}}
    )).all():
        raise ValueError('Invalid Type-to-label mapping')
    for col in ('text_bg', 'text_en'):
        key = text_key(frame[col])
        if key.eq('').any() or frame.groupby(key).archive_split.nunique().gt(1).any():
            raise ValueError(f'Blank text or cross-split overlap: {col}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--condition', choices=['original', 'opus'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--restart-incomplete', action='store_true',
        help='Explicitly restart interrupted training from pretrained weights, discarding its best weights.')
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    if args.condition is None:
        parser.error('--condition is required for training')
    if args.seed not in (42, 123, 456):
        parser.error('Use one of the agreed seeds: 42, 123, 456.')
    MODEL = MODELS[args.condition]
    language = 'bg' if args.condition == 'original' else 'en'
    text_columns = [f'text_{language}']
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
    run = protocol_root / 'HSD' / 'bg' / args.condition / f'seed_{args.seed}'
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

    preparation_path = args.data_dir.resolve() / 'manifest.json'
    preparation = json.loads(preparation_path.read_text())
    if (preparation.get('status') != 'EXPORT_VERIFIED'
            or preparation.get('dataset') != 'bulgarian_hsd'
            or preparation.get('preparation') != 'notebook_v1'
            or preparation.get('rows') != 102106
            or preparation.get('excluded_rows') != 595):
        raise ValueError('Expected verified Bulgarian HSD export')
    if preparation.get('model_input_columns') != {'original': ['text_bg'], 'opus': ['text_en']}:
        raise ValueError('Unexpected model input mapping')
    if preparation.get('label_mapping') != {'0': 'non-hateful', '1': 'hateful'}:
        raise ValueError('Unexpected label mapping')
    frames, hashes = {}, {}
    expected_counts = {
        'train': {'0': 70276, '1': 1288},
        'validation': {'0': 14975, '1': 299},
        'test': {'0': 15020, '1': 248},
    }
    for split in SPLITS:
        name = f'{split}.csv'
        path = args.data_dir / name
        hashes[split] = sha256(path)
        if hashes[split] != preparation['files'][name]['sha256']:
            raise ValueError(f'Hash mismatch: {name}')
        frame = read_csv(path)
        actual = {k: int(v) for k, v in frame.label.value_counts().items()}
        if actual != preparation['counts'][split] or actual != expected_counts[split] or len(frame) != preparation['rows_per_split'][split]:
            raise ValueError(f'Unexpected labels in {split}')
        frame['labels'] = frame.label.astype('int64')
        if not frame.archive_split.eq(split).all() or not frame['split'].eq(split).all():
            raise ValueError(f'Unexpected split: {split}')
        frames[split] = frame
        print(split, actual, flush=True)
    check_pairs(pd.concat(frames.values(), ignore_index=True))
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
    pin_path = protocol_root / f'{args.condition}_model_revision.json'
    with (protocol_root / '.metadata.lock').open('a') as metadata_lock:
        fcntl.flock(metadata_lock, fcntl.LOCK_EX)
        if pin_path.exists():
            pin = json.loads(pin_path.read_text())
            if pin['model'] != MODEL:
                raise RuntimeError('Model pin mismatch.')
        else:
            pin = dict(model=MODEL, revision=MODEL_REVISION if args.condition == 'original' else HfApi().model_info(MODEL).sha)
            save_json(pin_path, pin)
    revision = pin['revision']
    settings = dict(learning_rate=1e-5, num_train_epochs=5, per_device_train_batch_size=16,
                    per_device_eval_batch_size=16, weight_decay=0.05,
                    logging_steps=50, metric_for_best_model='eval_loss',
                    greater_is_better=False, fp16=False, bf16=False, seed=args.seed,
                    data_seed=args.seed, gradient_accumulation_steps=1,
                    optim='adamw_torch', lr_scheduler_type='linear', warmup_steps=0,
                    max_grad_norm=1.0, group_by_length=False)
    manifest = dict(protocol=PROTOCOL, task='HSD', language='bg', condition=args.condition,
                    model=MODEL, model_revision=revision, seed=args.seed, file_sha256=hashes,
                    text_columns=text_columns, preparation_sha256=sha256(preparation_path),
                    script_sha256=sha256(Path(__file__)),
                    class_weighting='balanced_train_only',
                    translation_policy='paired_archived_translations_preserved',
                    tokenizer_policy='corrected_bg_special_ids' if args.condition == 'original' else 'pretrained_tokenizer_unchanged',
                    label_names=LABEL_NAMES, semantic_label_mapping_verified=True,
                    preparation_label_mapping=preparation.get('label_mapping'),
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
    tokenizer = corrected_tokenizer(run) if args.condition == 'original' else AutoTokenizer.from_pretrained(MODEL, revision=revision, use_fast=True)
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
        print(f'Fresh training, condition={args.condition}, seed={args.seed}; best weights only; output={run}', flush=True)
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
    for column in ('Type', 'Positivity', 'chunked_source'):
        output[column] = frames['test'][column].to_numpy()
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
    save_json(run / 'COMPLETE.json', dict(task='HSD', language='bg', condition=args.condition,
        seed=args.seed, gpu=torch.cuda.get_device_name(0),
        training=json.loads(finished.read_text()), test_metrics=prediction.metrics,
        training_and_evaluation_seconds_this_invocation=time.monotonic() - started))
    print(json.dumps(prediction.metrics, indent=2), flush=True)
    print(f'Completed and saved: {run}', flush=True)


if __name__ == '__main__':
    main()