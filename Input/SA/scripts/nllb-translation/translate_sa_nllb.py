#!/usr/bin/env python3
"""Translate exact unique SA source texts; preserve the paired input exports."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sqlite3
import sys
import time

MODEL = "facebook/nllb-200-distilled-600M"
REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
TARGET = "eng_Latn"
BATCH = 8
LIMIT = 512
SPLITS = ("train", "validation", "test")
STOP = False


def stop(signum, frame):
    global STOP
    STOP = True


def sha(path):
    with path.open("rb") as f:
        return hash_stream(f)


def hash_stream(f):
    h = hashlib.sha256()
    for block in iter(lambda: f.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def atomic(path, write, newline=None):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline=newline) as f:
        write(f)
    os.replace(tmp, path)


def load(cache):
    import torch
    from transformers import AutoModelForSeq2SeqLM, NllbTokenizerFast
    if not torch.cuda.is_available():
        raise RuntimeError("Run this job on a GPU node.")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    torch.ones(1, device="cuda").sum().item()
    options = dict(revision=REVISION, cache_dir=str(cache))
    tok = NllbTokenizerFast.from_pretrained(
        MODEL, src_lang="nld_Latn", tgt_lang=TARGET, **options)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL, dtype=torch.float16, **options).to("cuda").eval()
    target = tok.convert_tokens_to_ids(TARGET)
    if target == tok.unk_token_id or not 0 <= target < model.get_output_embeddings().weight.shape[0]:
        raise ValueError("Unexpected English token ID")

    @torch.inference_mode()
    def generate(texts):
        inputs = tok(texts, padding=True, truncation=False, return_tensors="pt")
        if inputs.input_ids.shape[1] > LIMIT:
            raise ValueError("Source too long; refusing to truncate.")
        ids = model.generate(
            **inputs.to("cuda"), forced_bos_token_id=target,
            max_new_tokens=LIMIT, num_beams=1, do_sample=False,
        ).cpu()
        if ids.shape[1] < 2 or not ids[:, 1].eq(target).all().item():
            raise RuntimeError("Decoder did not start with the English token.")
        lengths = ids[:, 1:].ne(tok.pad_token_id).sum(dim=1).tolist()
        return list(zip(tok.batch_decode(ids, skip_special_tokens=True),
                        (n >= LIMIT for n in lengths)))
    return tok, generate


def flags(text, cap):
    if not text.strip():
        return "blank"
    words = re.findall(r"\w+", text.casefold())
    repeated = any(
        words[i:i+k] * 8 == words[i:i+8*k]
        for k in (1, 2, 3, 4) for i in range(len(words)-8*k+1)
    )
    return ",".join(flag for flag, yes in (
        ("output_limit", cap), ("repetitive", repeated)) if yes)


def halves(text):
    mid = len(text) // 2
    for pattern in (r"[.!?。！？;；]\s*", r"[,，、:]\s*", r"\s+"):
        cuts = [m.end() for m in re.finditer(pattern, text)
                if len(text) // 4 < m.end() < 3 * len(text) // 4]
        if cuts:
            mid = min(cuts, key=lambda p: abs(p-mid))
            break
    return text[:mid].strip(), text[mid:].strip()


def repair(text, tok, generate, depth=0):
    if STOP:
        raise InterruptedError
    n = len(tok(text, truncation=False, verbose=False)["input_ids"])
    if depth >= 8 and n > LIMIT:
        return "", "source_over_limit"
    if n <= 192 or depth >= 8:
        out, cap = generate([text])[0]
        issue = flags(out, cap)
        if not issue or n <= 32 or depth >= 8:
            return out, issue
    a, b = halves(text)
    if not a or not b:
        return "", "unsplittable_source"
    parts = [repair(x, tok, generate, depth+1) for x in (a, b)]
    return " ".join(out.strip() for out, _ in parts if out.strip()), ",".join(
        sorted({flag for _, issue in parts for flag in issue.split(",") if flag}))


def translate(db, lang, tok, code, generate, total):
    tok.src_lang = code
    src = tok.convert_tokens_to_ids(code)
    if src == tok.unk_token_id or src not in tok("123")["input_ids"]:
        raise ValueError(f"Source language not active: {code}")
    done = db.execute("SELECT COUNT(*) FROM translations WHERE chosen IS NOT NULL").fetchone()[0]
    initial, t0 = done, time.monotonic()
    while not STOP:
        rows = db.execute(
            "SELECT source,n FROM translations WHERE chosen IS NULL ORDER BY n,source LIMIT 512"
        ).fetchall()
        if not rows:
            return True
        # Keep the pilot's bucket boundaries and sort by length within buckets.
        def bucket(n):
            return next((i for i, v in enumerate((64, 128, 256, LIMIT)) if n <= v), 4)
        from itertools import groupby
        for level, block in groupby(rows, key=lambda row: bucket(row[1])):
            block = list(block)
            for start in range(0, len(block), BATCH):
                if STOP:
                    return False
                batch = [s for s, _ in block[start:start+BATCH]]
                first = generate(batch) if level < 4 else [(None, False)] * len(batch)
                updates = []
                for s, (out, cap) in zip(batch, first):
                    issue = flags(out, cap) if out is not None else "source_over_limit"
                    retry = final_issue = None
                    if issue:
                        retry, final_issue = repair(s, tok, generate)
                    chosen = retry if retry is not None and (not final_issue or out is None) else out
                    status = final_issue if chosen == retry and retry is not None else issue
                    updates.append((out, issue, retry, final_issue, chosen, status, s))
                with db:
                    db.executemany(
                        "UPDATE translations SET first=?,issue=?,retry=?,retry_issue=?,chosen=?,status=? WHERE source=?",
                        updates,
                    )
                done += len(batch)
                if done % 4096 < BATCH or done == total:
                    rate = (done-initial) / max(time.monotonic()-t0, .001)
                    print(f"{lang}: {done:,}/{total:,} | {rate:.2f} texts/s | "
                          f"ETA {(total-done)/rate/3600:.2f} h", flush=True)
    return False


SPLITS = ("train", "validation", "test")
# SHA-256 values from the verified OPUS seed-42 manifests.
LANGS = {
    "bg": ("paired_grouped_v1", "text", "bul_Cyrl", 1, (
        "699c0962d0ac595b333955529824b71bae578cc92f824b0e39f1a6380ec9ae62",
        "32cd7e66818d0ee7f13574fae77d5952247b6665acb92b2e4e59dcb9e88ab699",
        "bb1109b4f1612d7a48f975bd6c4958f09d032f591bda6fdf57a4e42ae874dd80")),
    "ch": ("markerless_paired_filtered_v1", "source_text", "zho_Hans", 8, (
        "ba77a0c8abcf1a760e0559ef017ab5ba56ceb56bda5174a47a6d5ffba9aba5f3",
        "935d8519d1b2afd40e21572b24008e1d9408c486f4b9a6c2a345dcd7f7dce20e",
        "d3a313cd537867ef4ab996979f748bf2457a73f704f2014516fd86741a89fcac")),
    "it": ("paired_filtered_v1", "source_text", "ita_Latn", 1, (
        "9a2c73555ee72e6da1e4a0e6a5a88b05b37a06a8742dc430dfdee381c4547e69",
        "56f236889cc5edf3559afe4595fb15d3cd4506ab19da0b79c11c819d29e3600e",
        "81c2797ded41b21fc3c5c19e9ec6284cc740084ce97b8fcde61d52b8cae9ae01")),
    "ru": ("paired_filtered_v1", "text", "rus_Cyrl", 1, (
        "759ef9e87ca930fade162995c87cb5ea2dffdfc577c56d09e96043e6c1293d34",
        "e3bb4f436261f19b366143645362c9e52df8b7d3a73cad26896c57d77a8e7b76",
        "005e17c559b7382391d695f8b922f9b236747bf83d91e2598e62e390e20500b4")),
    "nl": ("paired_filtered_v1", "text", "nld_Latn", 1, (
        "be5273c59ac638903eb65c7d36d926e3234520647687239d13573b3585e17e4b",
        "999006ef7ce74568320baaf2bd8fc3f3a8a28c95c8b0a5e9c16278064ec6568d",
        "035731c408c4fcb8f0cbf7e58c5637557b46aa4d95600fa3203578175d70f505")),
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS translations(
    source TEXT PRIMARY KEY, n INTEGER NOT NULL,
    first TEXT, issue TEXT, retry TEXT, retry_issue TEXT, chosen TEXT, status TEXT);
CREATE INDEX IF NOT EXISTS pending ON translations(n,source) WHERE chosen IS NULL;
"""
NEW = ["text_en_nllb", "nllb_issue"]


def read(path):
    return path.open(encoding="utf-8-sig", newline="")


def inventory(root, lang, override=None):
    folder, source_col, code, shards, expected = LANGS[lang]
    source_col = override or source_col
    if source_col in {"translated_text", "source_id", "label", "split", *NEW}:
        raise ValueError(f"Invalid source column: {source_col}")
    files = {split: root / lang / folder / f"{split}.csv" for split in SPLITS}
    hashes = dict(zip(SPLITS, expected))
    seen, texts = set(), set()
    for split, path in files.items():
        if sha(path) != hashes[split]:
            raise ValueError(f"Input checksum differs from OPUS reference: {path}")
        with read(path) as f:
            rows = csv.DictReader(f)
            required = {"source_id", source_col, "label", "translated_text"}
            if not required.issubset(rows.fieldnames or []) or set(NEW).intersection(rows.fieldnames or []):
                raise ValueError(f"Missing required or conflicting output columns: {path}")
            count = 0
            for row in rows:
                if STOP:
                    raise InterruptedError
                sid = row["source_id"]
                if (not sid.strip() or sid in seen or not row["label"].strip()
                        or not row[source_col].strip() or row.get("split", split) != split):
                    raise ValueError(f"Invalid source, label, ID or split for {sid!r} in {path}")
                count += 1
                seen.add(sid)
                texts.add(row[source_col])
            print(f"{lang}/{split}: {count:,} input rows verified", flush=True)
    return files, source_col, code, shards, hashes, texts


def shard_id(source, shards):
    h = hashlib.sha256(source.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") % shards


def signature(lang, code, col, hashes, shards, index):
    return json.dumps([1, lang, MODEL, REVISION, TARGET, code, col, hashes, shards,
                       index, BATCH, LIMIT], sort_keys=True)


def shard_path(dest, i):
    return dest / f"part_{i:02d}.sqlite"


def set_meta(db, key, value):
    db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, value))


def get_meta(db, key):
    value = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return value[0] if value else None


def worker(a, dest, files, col, code, shards, hashes, texts):
    if not 0 <= a.shard < shards:
        raise ValueError(f"{a.lang} expects --shard between 0 and {shards-1}")
    path = shard_path(dest, a.shard)
    lock = path.with_suffix(".lock")
    sig = signature(a.lang, code, col, hashes, shards, a.shard)
    part = sorted(s for s in texts if shard_id(s, shards) == a.shard)
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from contextlib import closing
        with closing(sqlite3.connect(path)) as db:
            db.executescript(SCHEMA)
            stored = get_meta(db, "signature")
            if stored is not None and stored != sig:
                raise ValueError(f"Checkpoint settings differ: {path}")
            with db:
                set_meta(db, "signature", sig)
            done = db.execute("SELECT count(*) FROM translations WHERE chosen IS NOT NULL").fetchone()[0]
            print(f"{a.lang} part {a.shard}: resuming at {done:,}/{len(part):,}", flush=True)
            if get_meta(db, "complete") == "yes":
                if done != len(part):
                    raise ValueError(f"Invalid completion metadata: {path}")
                return 0
            if STOP:
                raise InterruptedError
            tok, generate = load(a.project / "runs" / "huggingface_cache" / "hub")
            tok.src_lang = code
            if get_meta(db, "staged") != "yes":
                with db:
                    for offset in range(0, len(part), 1024):
                        if STOP:
                            raise InterruptedError
                        batch = part[offset:offset+1024]
                        ids = tok(batch, padding=False, truncation=False,
                                  verbose=False)["input_ids"]
                        db.executemany("INSERT INTO translations(source,n) VALUES (?,?)",
                                       ((text, len(seq)) for text, seq in zip(batch, ids)))
                    set_meta(db, "staged", "yes")
            if not translate(db, f"{a.lang}/{a.shard}", tok, code, generate, len(part)):
                raise InterruptedError
            with db:
                set_meta(db, "complete", "yes")
            print(f"Completed checkpoint {path}", flush=True)
    return 0


def export(a, dest, files, col, code, shards, hashes, texts):
    from contextlib import closing
    lookup, issues = {}, []
    for i in range(shards):
        path = shard_path(dest, i)
        if not path.is_file():
            raise FileNotFoundError(f"Missing translation part: {path}")
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            if (get_meta(db, "signature") != signature(a.lang, code, col, hashes, shards, i)
                    or get_meta(db, "complete") != "yes"):
                raise ValueError(f"Unfinished or incompatible translation part: {path}")
            for src, n, first, issue, retry, retry_issue, chosen, status in db.execute(
                    "SELECT source,n,first,issue,retry,retry_issue,chosen,status FROM translations"):
                if src in lookup or chosen is None or status is None or shard_id(src, shards) != i:
                    raise ValueError(f"Invalid translated checkpoint row in {path}")
                lookup[src] = chosen, status
                if issue:
                    issues.append((src, n, first, issue, retry, retry_issue, status))
    if lookup.keys() != texts:
        raise ValueError("Translated source set does not equal the verified input set")

    import tempfile
    final = dest / "export"
    if final.exists():
        manifest = json.loads((final / "manifest.json").read_text())
        if manifest["input_sha256"] != hashes or manifest["source_column"] != col or any(
                sha(final / name) != checksum for name, checksum in manifest["output_sha256"].items()):
            raise ValueError(f"Existing export failed verification: {final}")
        print(f"Verified existing export: {final}", flush=True)
        return 0
    with tempfile.TemporaryDirectory(dir=dest, prefix=".export-") as temp:
        stage = Path(temp)
        matches, counts = {}, {}
        def key(text):
            return " ".join(text.split())
        for split, path in files.items():
            n = bad = 0
            with read(path) as f, (stage / f"{split}.csv").open("w", encoding="utf-8", newline="") as out:
                rows = csv.DictReader(f)
                writer = csv.DictWriter(out, fieldnames=rows.fieldnames + NEW)
                writer.writeheader()
                for row in rows:
                    if STOP:
                        raise InterruptedError
                    chosen, status = lookup[row[col]]
                    writer.writerow(dict(row, text_en_nllb=chosen, nllb_issue=status))
                    normalized = key(chosen)
                    if normalized:
                        matches.setdefault(normalized, set()).add(split)
                    n += 1
                    bad += bool(status or not normalized)
            if sha(path) != hashes[split]:
                raise ValueError(f"Input changed during export: {path}")
            counts[split] = dict(rows=n, flagged_rows=bad)
        shared = {text for text, splits in matches.items() if len(splits) > 1}
        overlap = 0
        with (stage / "cross_split_nllb.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["text_sha256", "split", "source_id"])
            for split in SPLITS:
                with read(stage / f"{split}.csv") as data:
                    for row in csv.DictReader(data):
                        normalized = key(row["text_en_nllb"])
                        if normalized in shared:
                            writer.writerow([hashlib.sha256(normalized.encode()).hexdigest(),
                                             split, row["source_id"]])
                            overlap += 1
        with (stage / "translation_issues.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["source", "tokens", "first", "first_issue", "retry", "retry_issue", "final_issue"])
            writer.writerows(issues)
        output_sha = {p.name: sha(p) for p in stage.glob("*.csv")}
        (stage / "manifest.json").write_text(json.dumps(dict(
            status="TRANSLATED_REVIEW_REQUIRED", language=a.lang, model=MODEL, revision=REVISION,
            source_column=col, translated_column=NEW[0], shards=shards, translation_batch_size=BATCH,
            source_max_tokens=LIMIT, max_new_tokens=LIMIT, unique_sources=len(texts),
            splits=counts, unresolved_unique=sum(bool(status) for _, status in lookup.values()),
            overlapping_rows=overlap, input_sha256=hashes, output_sha256=output_sha),
            indent=2) + "\n", encoding="utf-8")
        stage.rename(final)
    print(f"Exported {final}; cross-split rows: {overlap}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=LANGS, required=True)
    parser.add_argument("--project", type=Path, default=Path.home() / "giulia-translation")
    parser.add_argument("--output", type=Path, help="Override output root (above language folders)")
    parser.add_argument("--source-column", help="Override the source text column, if verified")
    parser.add_argument("--shard", type=int, default=0, help="Zero-based part index")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify-only", action="store_true")
    modes.add_argument("--export", action="store_true")
    a = parser.parse_args()
    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, stop)
    csv.field_size_limit(sys.maxsize)
    root = a.project / "data" / "SA"
    dest = (a.output or root) / a.lang / "nllb_translated_v1"
    try:
        args = inventory(root, a.lang, a.source_column)
        print(f"{a.lang}: {len(args[-1]):,} distinct texts", flush=True)
        if a.verify_only:
            return 0
        dest.mkdir(parents=True, exist_ok=True)
        if a.export:
            with (dest / "export.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return export(a, dest, *args)
        return worker(a, dest, *args)
    except InterruptedError:
        print("Stopped before the time limit. Committed batches are retained; resubmit the same task.", flush=True)
        return 75


if __name__ == "__main__":
    sys.exit(main())
