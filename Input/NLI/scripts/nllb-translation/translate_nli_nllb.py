#!/usr/bin/env python3
"""Translate exact unique NLI source texts; preserve the paired input exports."""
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
LANGS = {
    "ch": ("paired_filtered_v1", "zh", "zho_Hans", (288760, 39739, 39806), 492877),
    "bg": ("paired_filtered_v1", "bg", "bul_Cyrl", (319865, 39917, 39911), 524896),
    "ru": ("paired_filtered_v1", "ru", "rus_Cyrl", (303628, 39921, 39890), 508646),
    "it": ("paired_filtered_v1", "it", "ita_Latn", (27876, 3477, 3480), 40639),
    "nl": ("paired_unordered_v1", "nl", "nld_Latn", (7873, 982, 985), 6059),
}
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


def setup(root, lang):
    folder, suffix, code, sizes, unique = LANGS[lang]
    base = root / lang / folder
    manifest = base / ("preparation_manifest.json" if lang == "nl" else "manifest.json")
    expected = json.loads(manifest.read_text(encoding="utf-8-sig"))["output_sha256"]
    files = [base / (s + ".csv") for s in SPLITS]
    hashes = {}
    for path in files:
        digest = sha(path)
        if expected.get(path.name, expected.get(path.stem)) != digest:
            raise ValueError(f"Checksum mismatch: {path}")
        hashes[path.name] = digest
    return code, (f"premise_{suffix}", f"hypothesis_{suffix}"), sizes, unique, files, hashes


def reader(path):
    return path.open(encoding="utf-8-sig", newline="")


def stage(db, tok, code, cols, sizes, unique, files):
    if db.execute("SELECT value FROM meta WHERE key='staged'").fetchone():
        return True
    tok.src_lang = code
    texts, seen = set(), set()
    for split, count, path in zip(SPLITS, sizes, files):
        with reader(path) as f:
            rows = csv.DictReader(f)
            required = {"source_id", "split", "label", "premise_en", "hypothesis_en", *cols}
            if not required.issubset(rows.fieldnames or []):
                raise ValueError(f"Missing columns in {path}: {required - set(rows.fieldnames or [])}")
            n = 0
            for row in rows:
                n += 1
                sid = row["source_id"]
                if not sid.strip() or sid in seen or row["split"] != split or row["label"] not in {"0", "1", "2"}:
                    raise ValueError(f"Invalid source ID, split or label in {path}: {sid}")
                seen.add(sid)
                for col in cols:
                    if not row[col].strip():
                        raise ValueError(f"Blank source: {sid}/{col}")
                    texts.add(row[col])
            if n != count:
                raise ValueError(f"{path}: {n} != {count}")
    if len(texts) != unique:
        raise ValueError(f"Unique source count {len(texts)} != {unique}")
    ordered = sorted(texts)
    del texts, seen
    with db:
        for i in range(0, len(ordered), 1024):
            if STOP:
                db.rollback()
                return False
            batch = ordered[i:i+1024]
            ids = tok(batch, truncation=False, verbose=False)["input_ids"]
            db.executemany("INSERT INTO translations(source,n) VALUES (?,?)",
                           ((s, len(t)) for s, t in zip(batch, ids)))
        db.execute("INSERT INTO meta VALUES ('staged','yes')")
    return True


def load(cache):
    import torch
    from transformers import AutoModelForSeq2SeqLM, NllbTokenizerFast
    if not torch.cuda.is_available():
        raise RuntimeError("Run this job on a GPU node.")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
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
    n = len(tok(text, truncation=False, verbose=False)["input_ids"])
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


def export(db, dest, cols, files, hashes):
    outputs = {}
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS pair_audit (pair BLOB, split TEXT, source_id TEXT)")
        db.execute("DELETE FROM pair_audit")
        db.execute("CREATE INDEX IF NOT EXISTS pair_idx ON pair_audit(pair,split)")
        for split, path in zip(SPLITS, files):
            if sha(path) != hashes[path.name]:
                raise ValueError(f"Input changed: {path}")
            out = dest / path.name

            def write(f):
                with reader(path) as src:
                    rows = csv.DictReader(src)
                    new = ["premise_en_nllb", "hypothesis_en_nllb", "nllb_issue"]
                    if set(new) & set(rows.fieldnames):
                        raise ValueError(f"Output columns already present: {path}")
                    writer = csv.DictWriter(f, fieldnames=rows.fieldnames + new)
                    writer.writeheader()
                    for i, row in enumerate(rows):
                        if i % 1024 == 0 and STOP:
                            raise InterruptedError
                        pair = [db.execute(
                            "SELECT chosen,status FROM translations WHERE source=?", (row[c],)
                        ).fetchone() for c in cols]
                        a, b = pair
                        issue = ";".join(f"{role}:{p[1]}" for role, p in zip(("premise", "hypothesis"), pair) if p[1])
                        writer.writerow(dict(row, premise_en_nllb=a[0],
                                             hypothesis_en_nllb=b[0], nllb_issue=issue))
                        key = sorted(" ".join(p[0].split()) for p in pair)
                        if all(key):
                            digest = hashlib.sha256(json.dumps(key, ensure_ascii=False).encode()).digest()
                            db.execute("INSERT INTO pair_audit VALUES (?,?,?)",
                                       (digest, split, row["source_id"]))
            atomic(out, write, newline="")
            outputs[out.name] = sha(out)

    def csv_query(name, header, query):
        path = dest / name
        def write(f):
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(db.execute(query))
        atomic(path, write, newline="")
        outputs[name] = sha(path)

    csv_query("translation_issues.csv",
              ["source", "tokens", "first", "first_issue", "retry", "retry_issue", "final_issue"],
              "SELECT source,n,first,issue,retry,retry_issue,status FROM translations WHERE issue<>''")
    csv_query("cross_split_nllb.csv", ["pair_sha256", "split", "source_id"],
              """WITH overlaps AS (SELECT pair FROM pair_audit GROUP BY pair
                 HAVING COUNT(DISTINCT split)>1)
                 SELECT lower(hex(a.pair)),a.split,a.source_id FROM pair_audit a
                 JOIN overlaps o ON a.pair=o.pair ORDER BY a.split,a.source_id""")
    unresolved = db.execute("SELECT COUNT(*) FROM translations WHERE status<>''").fetchone()[0]
    atomic(dest / "manifest.json", lambda f: json.dump(
        dict(status="TRANSLATED_REVIEW_REQUIRED", model=MODEL, revision=REVISION,
             input_sha256=hashes, output_sha256=outputs, unresolved_unique=unresolved,
             batch_size=BATCH, max_source=LIMIT, max_new_tokens=LIMIT,
             text_columns=["premise_en_nllb", "hypothesis_en_nllb"]), f, indent=2))
    print(f"Exported {dest} | {unresolved} unresolved unique translations", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--languages", nargs="+", choices=LANGS, required=True)
    parser.add_argument("--project", type=Path, default=Path.home() / "giulia-translation")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    root = args.project / "data" / "NLI"
    output = args.output or root
    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, stop)
    tok = generate = None
    for lang in dict.fromkeys(args.languages):
        if STOP:
            return 75
        code, cols, sizes, unique, files, hashes = setup(root, lang)
        print(f"{lang}: checked {sum(sizes):,} input rows against manifest", flush=True)
        if args.validate_only:
            continue
        dest = output / lang / "nllb_translated_v1"
        dest.mkdir(parents=True, exist_ok=True)
        lock = (dest / ".lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            raise RuntimeError(f"{lang}: another translator holds {dest / '.lock'}")
        with lock:
            signature = json.dumps([1, MODEL, REVISION, code, TARGET, BATCH, LIMIT, hashes], sort_keys=True)
            db = sqlite3.connect(dest / "translations.sqlite")
            try:
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS translations(
                        source TEXT PRIMARY KEY,n INTEGER NOT NULL,
                        first TEXT,issue TEXT,retry TEXT,retry_issue TEXT,chosen TEXT,status TEXT
                    );
                    CREATE INDEX IF NOT EXISTS pending ON translations(n,source) WHERE chosen IS NULL;
                """)
                old = db.execute("SELECT value FROM meta WHERE key='signature'").fetchone()
                if old and old[0] != signature:
                    raise ValueError(f"{dest}: checkpoint inputs/settings changed; use a new --output.")
                with db:
                    db.execute("INSERT OR IGNORE INTO meta VALUES ('signature',?)", (signature,))
                manifest = dest / "manifest.json"
                if manifest.exists():
                    data = json.loads(manifest.read_text())
                    if (data.get("input_sha256") == hashes and data.get("output_sha256")
                            and all((dest / name).is_file() and sha(dest / name) == digest
                                    for name, digest in data["output_sha256"].items())):
                        print(f"{lang}: verified existing export; skipping", flush=True)
                        continue
                    manifest.unlink()
                if tok is None:
                    tok, generate = load(args.project / "runs" / "huggingface_cache" / "hub")
                if not stage(db, tok, code, cols, sizes, unique, files):
                    return 75
                if not translate(db, lang, tok, code, generate, unique):
                    return 75
                try:
                    export(db, dest, cols, files, hashes)
                except InterruptedError:
                    return 75
            finally:
                db.close()
    return 0


if __name__ == "__main__":
    csv.field_size_limit(sys.maxsize)
    sys.exit(main())
