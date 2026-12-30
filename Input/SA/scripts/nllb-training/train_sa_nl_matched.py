#!/usr/bin/env python3
"""Train Dutch SA original and OPUS on the identical frozen NLLB splits."""
import re
import time
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import os
import math
import fcntl
import importlib.metadata
import shutil

os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "true")

LABEL_NAMES = ['negative', 'positive']
SPLITS = ('train', 'validation', 'test')
SEEDS = (42, 123, 456)
COLUMNS = {'original': 'text', 'opus': 'translated_text'}
MODELS = {
    'original': 'GroNLP/bert-base-dutch-cased',
    'opus': 'google-bert/bert-base-uncased',
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()



def settings_for(seed):
    return dict(learning_rate=1e-5, num_train_epochs=5, per_device_train_batch_size=16,
                    per_device_eval_batch_size=16, weight_decay=0.05, eval_steps=500,
                    logging_steps=50, metric_for_best_model='eval_loss',
                    greater_is_better=False, fp16=False, bf16=False, seed=seed,
                    data_seed=seed, gradient_accumulation_steps=1,
                    optim='adamw_torch', lr_scheduler_type='linear', warmup_steps=0,
                    max_grad_norm=1.0, group_by_length=False)


def verify_nllb(root, manifest_hash, test, read_csv):
    revisions = set()
    hashes = {}
    for seed in SEEDS:
        folder = root / 'nl' / 'nllb' / f'seed_{seed}'
        path = folder / 'manifest.json'
        if not (folder / 'COMPLETE.json').is_file():
            raise FileNotFoundError(f'Missing completed NLLB run: {folder}')
        info = json.loads(path.read_text(encoding='utf-8-sig'))
        expected = dict(task='SA', language='nl', condition='nllb', seed=seed,
                        model=MODELS['opus'], input_manifest_sha256=manifest_hash,
                        text_columns=['text_en_nllb'], label_names=LABEL_NAMES,
                        max_length=512, padding='longest_per_batch',
                        evaluation='steps', class_weighting='balanced_train_only')
        diff = {k: (info.get(k), v) for k, v in expected.items() if info.get(k) != v}
        for k, v in settings_for(seed).items():
            if info.get('settings', {}).get(k) != v:
                diff[f'settings.{k}'] = (info.get('settings', {}).get(k), v)
        if diff:
            raise ValueError(f'NLLB reference differs from target protocol or input: {path}: {diff}')
        revision = info.get('model_revision') or ''
        if not re.fullmatch(r'[0-9a-f]{40}', revision):
            raise ValueError(f'No exact BERT commit in {path}')
        revisions.add(revision)
        hashes[str(seed)] = sha(path)
        pred = read_csv(folder/'test_predictions.csv', dtype={'source_id':str, 'true_label':str},
                        keep_default_na=False, encoding='utf-8-sig',
                        usecols=['source_id','true_label'])
        expected_labels = test.set_index('source_id').label.astype(str).sort_index()
        if not pred.source_id.is_unique or not pred.set_index('source_id').true_label.sort_index().equals(expected_labels):
            raise ValueError(f'NLLB test IDs or gold labels differ: {folder}')
    if len(revisions) != 1:
        raise ValueError(f'NLLB runs used different BERT revisions: {sorted(revisions)}')
    return revisions.pop(), hashes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, default=Path.home()/'giulia-translation')
    p.add_argument('--out', type=Path)
    p.add_argument('--nllb-runs', type=Path, help='Root above nl/nllb/seed_*; defaults to runs/SA_NLLB_v1')
    p.add_argument('--condition', choices=COLUMNS, required=True)
    p.add_argument('--seed', type=int, choices=SEEDS, default=42)
    p.add_argument('--original-revision', default='main', help='Optional pinned Dutch BERT commit')
    p.add_argument('--keep-model', action='store_true')
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    settings = settings_for(a.seed)
    names = LABEL_NAMES
    labels = list(range(len(names)))
    max_length, eval_strategy = 512, 'steps'
    BASE = MODELS[a.condition]
    TEXT = [COLUMNS[a.condition]]

    import pandas as pd
    root = a.project/'data'/'SA'/'nl'/'nllb_training_v1'
    manifest_path = root/'manifest.json'
    manifest_hash = sha(manifest_path)
    m = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    if (m.get('status'),m.get('task'),m.get('language'),m.get('text_column'),
        m.get('opus_text_column'),m.get('id_column'),m.get('label_column')) != (
        'NLLB_TRAINING_EXPORT_VERIFIED','SA','nl','text_en_nllb','translated_text','source_id','label'):
        raise ValueError(f'Incompatible training manifest: {root}')
    frames = {}
    seen_ids, seen_keys, seen_groups = set(), set(), set()
    for split in SPLITS:
        name = split+'.csv'
        path = root/name
        expected_hash = m['output_sha256'][name]
        if sha(path) != expected_hash:
            raise ValueError(f'Checksum mismatch: {path}')
        f = pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig',
                        usecols=lambda c: c in {'source_id','split','label','nllb_issue','group_id','text_en_nllb',*COLUMNS.values()})
        meta = m['splits'][split]
        ids = f.source_id
        keys = set(f[TEXT[0]].str.split().str.join(' '))
        if any(f[col].str.strip().eq('').any() for col in COLUMNS.values()):
            raise ValueError(f'Blank source or OPUS text: {path}')
        if (len(f) != meta['retained_rows'] or set(f.label) != set(map(str, labels)) or
            f.label.value_counts().to_dict() != meta['label_counts'] or
            ('split' in f and not f.split.eq(split).all()) or not ids.is_unique or
            ids.str.strip().eq('').any() or seen_ids.intersection(ids) or
            f.nllb_issue.str.strip().ne('').any() or '' in keys or seen_keys.intersection(keys)):
            raise ValueError(f'Invalid rows, labels, splits or overlapping NLLB text: {path}')
        if 'group_id' in f:
            groups = set(f.loc[f.group_id.str.strip().ne(''),'group_id'])
            if groups & seen_groups:
                raise ValueError(f'group_id overlap across splits: {path}')
            seen_groups.update(groups)
        seen_ids.update(ids)
        seen_keys.update(keys)
        f['label'] = f.label.astype('int64')
        frames[split] = f[['source_id','label',*TEXT]]
        print(f'nl {split}: {len(f):,}, {f.label.value_counts().sort_index().to_dict()}', flush=True)
    if sha(root/'excluded_rows.csv') != m['output_sha256']['excluded_rows.csv']:
        raise ValueError('Exclusion audit checksum mismatch')
    del f, ids, keys, seen_ids, seen_keys, seen_groups


    nllb_root = a.nllb_runs or a.project/'runs'/'SA_NLLB_v1'
    opus_revision, nllb_hashes = verify_nllb(nllb_root, manifest_hash, frames['test'], pd.read_csv)
    requested_revision = opus_revision if a.condition == 'opus' else a.original_revision
    revision = requested_revision
    print(f'{a.condition} seed {a.seed}: reference NLLB runs and rows verified; '
          f'{BASE} revision {revision}', flush=True)

    if a.check_only:
        return

    import numpy as np
    import torch
    from datasets import Dataset
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                              Trainer, TrainerCallback, TrainingArguments,
                              DataCollatorWithPadding, set_seed)
    from safetensors.torch import save_file, load_file

    def save_json(path, obj):
        temporary = path.with_name(path.name + '.tmp')
        temporary.write_text(json.dumps(obj, indent=2), encoding='utf-8')
        temporary.replace(path)


    def metrics(prediction):
        logits = prediction.predictions
        if isinstance(logits, tuple):
            logits = logits[0]
        predicted = logits.argmax(-1)
        p, r, f, _ = precision_recall_fscore_support(
            prediction.label_ids, predicted, labels=labels, average='macro', zero_division=0)
        _, _, weighted, _ = precision_recall_fscore_support(
            prediction.label_ids, predicted, labels=labels, average='weighted', zero_division=0)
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
        def __init__(self, run, tokenizer, folder):
            self.run = run
            self.folder = folder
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



    if importlib.metadata.version('transformers') != '4.57.1':
        raise RuntimeError('Use the OPUS environment with transformers==4.57.1')
    if not torch.cuda.is_available() or int(os.environ.get('WORLD_SIZE','1')) != 1:
        raise RuntimeError('Run on one CUDA GPU')
    versions = {pkg:importlib.metadata.version(pkg) for pkg in
                ('torch','transformers','datasets','accelerate','tokenizers','numpy',
                 'pandas','scikit-learn','huggingface-hub')}
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','4')))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print('GPU:',torch.cuda.get_device_name(0),flush=True)
    torch.ones(1,device='cuda').sum().item()
    run = (a.out or a.project/'runs'/'SA_NL_MATCHED_v1')/'nl'/a.condition/f'seed_{a.seed}'
    run.parent.mkdir(parents=True,exist_ok=True)
    with (run.parent/(run.name+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (run/'COMPLETE.json').is_file():
            existing = json.loads((run/'manifest.json').read_text())
            if (existing.get('input_manifest_sha256') == manifest_hash
                and existing.get('nllb_reference_manifest_sha256') == nllb_hashes
                and (revision == 'main' or existing.get('model_revision') == revision)
                and (run/'test_predictions.csv').is_file()):
                print(f'Already complete: {run}', flush=True)
                return
        if run.exists():
            raise FileExistsError(f'Output already exists: {run}')
        with tempfile.TemporaryDirectory(dir=os.getenv('SLURM_TMPDIR') or None) as tmp:
            work = Path(tmp)
            set_seed(a.seed)
            cache = str(a.project/'runs'/'huggingface_cache'/'hub')
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(BASE, revision=revision, cache_dir=cache)
            resolved = config._commit_hash
            if not resolved:
                raise RuntimeError('Could not resolve the BERT revision to an exact commit')
            revision = resolved
            print(f'Resolved BERT revision: {revision}', flush=True)
            tok = AutoTokenizer.from_pretrained(BASE,revision=revision,cache_dir=cache,use_fast=True)
            datasets, token_audit = {}, {}
            for split, frame in frames.items():
                inputs = Dataset.from_pandas(frame[TEXT+['label']].rename(columns={'label':'labels'}),
                                             preserve_index=False)
                over = max_tokens = 0
                for start in range(0,len(frame),1024):
                    part = frame.iloc[start:start+1024]
                    lens = np.asarray(tok(part[TEXT[0]].tolist(),
                                          truncation=False,padding=False,return_length=True,
                                          verbose=False)['length'])
                    over += int((lens>max_length).sum())
                    max_tokens = max(max_tokens,int(lens.max()))
                token_audit[split] = dict(rows=len(frame),texts_over_limit=over,max_text_tokens=max_tokens)
                datasets[split] = inputs.map(lambda batch: tok(
                    batch[TEXT[0]],truncation=True,max_length=max_length,
                    padding=False),batched=True,remove_columns=TEXT,keep_in_memory=True,
                    load_from_cache_file=False,desc=f'Tokenising {split}')
            model = AutoModelForSequenceClassification.from_pretrained(
                BASE,revision=revision,cache_dir=cache,num_labels=len(labels),torch_dtype=torch.float32,
                id2label=dict(enumerate(names)),label2id={v:i for i,v in enumerate(names)})
            embeddings = model.get_input_embeddings()
            if (len(tok)!=embeddings.num_embeddings or tok.pad_token_id!=embeddings.padding_idx
                or model.config.max_position_embeddings<max_length):
                raise RuntimeError('Tokenizer and model configuration mismatch')
            model.config.pad_token_id = tok.pad_token_id
            weight_bytes = sum(t.numel()*t.element_size() for t in model.state_dict().values())
            if shutil.disk_usage(work).free < 2*weight_bytes+256*1024**2:
                raise RuntimeError(f'Insufficient temporary checkpoint space: {work}')
            counts = frames['train'].label.value_counts().reindex(labels)
            weights = torch.tensor(len(frames['train'])/(len(labels)*counts.to_numpy()),dtype=torch.float32)
            selected = work/'selected_model'
            callback = BestWeightsOnly(work,tok,selected)
            trainer = WeightedTrainer(model=model,class_weights=weights,
                args=TrainingArguments(output_dir=str(work/'checkpoints'),**settings,
                    eval_strategy=eval_strategy,save_strategy='no',logging_strategy='steps',
                    load_best_model_at_end=False,report_to='none',dataloader_num_workers=0,
                    eval_accumulation_steps=32,disable_tqdm=True),
                train_dataset=datasets['train'],eval_dataset=datasets['validation'],
                processing_class=tok,data_collator=DataCollatorWithPadding(tok),
                callbacks=[callback],compute_metrics=metrics)
            result = trainer.train()
            if trainer.state.global_step < trainer.state.max_steps or callback.best_step is None:
                raise RuntimeError('Training incomplete; test evaluation not performed')
            model.load_state_dict(load_file(str(selected/'model.safetensors'),device='cpu'))
            prediction = trainer.predict(datasets['test'],metric_key_prefix='test')
            logits = prediction.predictions
            if isinstance(logits,tuple):
                logits=logits[0]
            test = frames['test']
            if not np.array_equal(prediction.label_ids,test.label.to_numpy()):
                raise RuntimeError('Test label order mismatch')
            pred = logits.argmax(axis=-1)
            probabilities = torch.softmax(torch.as_tensor(logits,dtype=torch.float32),dim=-1).numpy()
            results = dict(test=prediction.metrics,best_step=callback.best_step,
                           best_validation_loss=callback.best)
            with tempfile.TemporaryDirectory(dir=run.parent) as tmp_out:
                stage = Path(tmp_out)/run.name
                stage.mkdir()
                out = pd.DataFrame(dict(source_id=test.source_id,true_label=test.label,predicted_label=pred))
                for i in labels:
                    out[f'probability_{i}'] = probabilities[:,i]
                out.to_csv(stage/'test_predictions.csv',index=False)
                np.savez_compressed(stage/'test_logits.npz',logits=logits,labels=test.label.to_numpy(),
                                    source_ids=out.source_id.to_numpy(dtype=str))
                save_json(stage/'manifest.json',dict(task='SA',condition=a.condition,language='nl',
                    protocol='SA_NL_MATCHED_v1',model=BASE,model_revision=revision,seed=a.seed,
                    settings=settings,max_length=max_length,padding='longest_per_batch',truncation=True,
                    evaluation=eval_strategy,
                    class_weighting='balanced_train_only',class_weights=weights.tolist(),
                    label_names=names,versions=versions,text_columns=TEXT,requested_model_revision=requested_revision,
                    input_manifest_sha256=manifest_hash,
                    nllb_reference_manifest_sha256=nllb_hashes,
                    script_sha256=sha(Path(__file__))))
                save_json(stage/'training_history.json',trainer.state.log_history)
                save_json(stage/'train_metrics.json',result.metrics)
                save_json(stage/'tokenization_audit.json',token_audit)
                save_json(stage/'test_metrics.json',prediction.metrics)
                save_json(stage/'classification_report.json',classification_report(
                    test.label,pred,labels=labels,target_names=names,output_dict=True,zero_division=0))
                if a.keep_model:
                    shutil.copytree(selected,stage/'selected_model')
                save_json(stage/'COMPLETE.json',results)
                stage.rename(run)
            print(results,flush=True)


if __name__ == '__main__':
    main()
