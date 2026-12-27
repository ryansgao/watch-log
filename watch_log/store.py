"""store.py: the records, the index over them, and the search.

THE RECORDS (plain files, the only thing worth backing up)
    items/<platform>/<key>.json        one video: id, url, platform, title, creator, watched_at, added_at, tier,
                                       description, transcript (path inside the store), gist, route, language...
    transcripts/<platform>/<key>.txt   one "[mm:ss] text" paragraph per line when times are known, so a result can
                                       link to the moment
    index.sqlite                       derived: delete it and the next search rebuilds it
    access-rule                        optional: a store that not every program may open (check_open)

One small JSON file per video keeps an add cheap at any size, reads well in a diff and can be edited by hand: every
search first compares modification times and sizes and re-indexes what changed.

THE INDEX (no language model at search time)
  * chunks: one "head" per video (title, creator, description, gist, on-screen text) and the transcript, packed by the
    embedding model's own tokenizer to fit its window. MiniLM reads 128 tokens and silently drops the rest, and Chinese
    text of the same length is about three times as many tokens as English.
  * words: SQLite FTS5 with the trigram tokenizer, which handles Chinese (no spaces). Terms of two characters, too short
    for a trigram, are found by a scan.
  * meaning: a local multilingual embedding model (fastembed, ONNX on the CPU), vectors as float32 blobs, compared one by
    one in numpy. Tens of thousands of chunks take milliseconds; an approximate index would gain nothing at this size.
  * ranking: per video, the cosine of its best chunk by meaning + word_weight x its word score (_word_scores). Adding
    the scores keeps how clearly a video wins; joining two rankings does not, and a long English talk with stray word
    hits then beats a Chinese video that is far closer in meaning.
"""
import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import sys
import time
from collections import Counter

from . import config

TIERS = ("seen", "kept", "inspiration", "key")
BM25_K1, BM25_B = 1.2, 0.75     # the usual values; the length of a video is its number of chunks
#: Below this meaning score a result is marked weak. Measured on a store of 37 videos: right answers to 39 remembered
#: fragments scored 0.29-0.73 (4 below 0.38, all across languages), queries about nothing in the store 0.03-0.37. The
#: ranges overlap, so nothing is hidden; the mark only says "may not be in here".
WEAK_BELOW = 0.38


def store_dir():
    return config.folder(os.environ.get("WATCHLOG_DIR") or config.get().store)


def chunker():
    """What the index was cut with; another value rebuilds it."""
    return f"v1-{config.get().chunk_tokens}"


class Refused(Exception):
    """This program, or the process that asks, may not have what is in this store."""


def check_open(root=None):
    """Raise Refused when the store has an `access-rule` file and this program brought no rule (`Config.access`): the rule
    goes with the store, not with the program that made it. The text of the file, if any, is what the refused reader is
    told, such as which program to use. A guard for the ordinary ways in: whoever can read the files can read them."""
    root = root or store_dir()
    path = os.path.join(root, "access-rule")
    if config.get().access or not os.path.lexists(path):
        return
    try:
        with open(path, encoding="utf-8") as f:
            told = f.read().strip()
    except (OSError, ValueError):
        told = ""
    raise Refused(told or f"watch-log: {root} has an access rule (its file access-rule) and this program has none")


def access(pid, root=None):
    """(may this process search, why not)."""
    root = root or store_dir()
    try:
        check_open(root)
    except Refused as x:
        return False, str(x)
    check = config.get().access
    return check(pid, root) if check else (True, "no access rule")


# --------------------------------------------------------------------------- records

def safe_key(native_id):
    k = re.sub(r"[^A-Za-z0-9._-]+", "_", str(native_id)).strip("_")
    return k[:120] or hashlib.sha1(str(native_id).encode()).hexdigest()[:16]


def item_path(item_id, root=None):
    platform, native = item_id.split(":", 1)
    return os.path.join(root or store_dir(), "items", platform, safe_key(native) + ".json")


def transcript_relpath(item_id):
    platform, native = item_id.split(":", 1)
    return os.path.join("transcripts", platform, safe_key(native) + ".txt")


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def load_item(item_id, root=None):
    check_open(root)
    p = item_path(item_id, root)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _atomic_write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


FIELDS = ("id", "url", "platform", "title", "creator", "watched_at", "added_at", "published", "tier",
          "description", "on_screen", "transcript", "transcript_source", "language", "duration_s",
          "gist", "gist_model", "route", "routes", "note", "status")


def save_item(rec, transcript_text=None, root=None, links_only=True):
    """Write one record (and its transcript when given). Unknown keys are kept; key order is stable. Every link a search
    prints is a record's url, so a url that is no web link raises (`links_only=False`: any url, for test material)."""
    root = root or store_dir()
    check_open(root)
    if rec.get("tier") not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}, got {rec.get('tier')!r}")
    url = rec.get("url") or ""
    if links_only and not url.startswith(("https://", "http://")):
        raise ValueError(f"url must start with http(s)://, got {url!r} for {rec.get('id')!r}")
    if transcript_text is not None and transcript_text.strip():
        rel = transcript_relpath(rec["id"])
        _atomic_write(os.path.join(root, rel), transcript_text.rstrip() + "\n")
        rec["transcript"] = rel
    ordered = {k: rec[k] for k in FIELDS if k in rec}
    ordered.update({k: v for k, v in rec.items() if k not in ordered})
    _atomic_write(item_path(rec["id"], root), json.dumps(ordered, ensure_ascii=False, indent=1) + "\n")
    return rec


def read_transcript(rec, root=None):
    check_open(root)
    rel = rec.get("transcript")
    if not rel:
        return ""
    p = os.path.join(root or store_dir(), rel)
    try:
        with open(p, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return ""


def iter_item_files(root=None):
    check_open(root)
    base = os.path.join(root or store_dir(), "items")
    if not os.path.isdir(base):
        return
    for plat in sorted(os.listdir(base)):
        d = os.path.join(base, plat)
        if not os.path.isdir(d):
            continue
        for e in os.scandir(d):
            if e.name.endswith(".json"):
                yield e


# --------------------------------------------------------------------------- embedding

class Embedder:
    """fastembed, loaded once per process. It loads from disk; only a missing model is fetched, once."""

    def __init__(self, model=None, allow_download=False):
        cfg = config.get()
        logging.getLogger("fastembed").setLevel(logging.ERROR)
        from fastembed import TextEmbedding  # noqa: PLC0415
        self.name, folder = model or cfg.model, config.folder(cfg.models)
        self._tok = None
        try:
            self.m = TextEmbedding(self.name, cache_dir=folder, local_files_only=not allow_download)
        except Exception:  # noqa: BLE001
            if allow_download:
                raise
            if cfg.before_download:
                cfg.before_download()
            self.m = TextEmbedding(self.name, cache_dir=folder)

    def ntokens(self, texts):
        """Token counts for chunk sizing. fastembed's own tokenizer pads every text to the batch maximum and
        truncates at 128, so counting uses a plain copy, made only when indexing (+270 MB, +0.7 s: queries never
        need it)."""
        if self._tok is None:
            base = getattr(self.m.model, "tokenizer", None)
            if base is None:
                return [max(1, len(t) // 3) for t in texts]
            from tokenizers import Tokenizer  # noqa: PLC0415
            self._tok = Tokenizer.from_str(base.to_str())
            self._tok.no_padding()
            self._tok.no_truncation()
        return [len(e.ids) for e in self._tok.encode_batch(list(texts))]

    def embed(self, texts):
        import numpy as np  # noqa: PLC0415
        if not texts:
            return np.zeros((0, 1), dtype="float32")
        v = np.array(list(self.m.embed(list(texts), batch_size=64)), dtype="float32")
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
        return v


# --------------------------------------------------------------------------- chunking

_TS = re.compile(r"^\[(\d+):(\d\d)(?::(\d\d))?\]\s*")
_SENT = re.compile(r"(?<=[.!?。！？；;])\s*")


def _seconds(m):
    a, b, c = m.group(1), m.group(2), m.group(3)
    return int(a) * 3600 + int(b) * 60 + int(c) if c else int(a) * 60 + int(b)


def transcript_units(text):
    """-> [(start_s or None, sentence)] from "[mm:ss] paragraph" lines (or plain text)."""
    units = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = _TS.match(line)
        start = _seconds(m) if m else None
        body = line[m.end():] if m else line
        for s in _SENT.split(body):
            s = s.strip()
            if s:
                units.append((start, s))
    return units


def pack(units, emb, budget=None):
    """Greedy pack sentences into chunks of <= budget tokens, one sentence of overlap. A sentence longer than
    the budget (unpunctuated ASR) is cut by characters in proportion to its token count."""
    budget = budget or config.get().chunk_tokens
    if not units:
        return []
    counts = emb.ntokens([u[1] for u in units])
    flat = []
    for (start, s), n in zip(units, counts):
        if n <= budget:
            flat.append((start, s, n))
            continue
        parts = math.ceil(n / budget)
        step = math.ceil(len(s) / parts)
        for i in range(0, len(s), step):
            flat.append((start, s[i:i + step], math.ceil(n / parts)))
    chunks, cur, cur_n = [], [], 0
    for u in flat:
        if cur and cur_n + u[2] > budget:
            chunks.append(cur)
            last = cur[-1]
            cur = [last] if last[2] + u[2] <= budget and last[2] < budget // 2 else []
            cur_n = sum(x[2] for x in cur)
        cur.append(u)
        cur_n += u[2]
    if cur and (not chunks or cur != chunks[-1][-len(cur):]):
        chunks.append(cur)
    out = []
    for c in chunks:
        start = next((x[0] for x in c if x[0] is not None), None)
        sep = "" if _is_cjk(c[0][1][:1]) else " "
        out.append((start, sep.join(x[1] for x in c)))
    return out


def _is_cjk(ch):
    return bool(ch) and "　" <= ch <= "鿿"


def head_text(rec):
    parts = [rec.get("title") or "", rec.get("creator") or "", rec.get("description") or "",
             rec.get("gist") or "", rec.get("on_screen") or ""]
    return "\n".join(p.strip() for p in parts if p and p.strip())


def item_chunks(rec, transcript, emb):
    """-> [(kind, start_s, text_for_words, text_for_meaning)]"""
    title = (rec.get("title") or "").strip()
    prefix = (title[:120] + " — ") if title else ""
    out = []
    for start, t in pack(transcript_units(head_text(rec)), emb):
        out.append(("head", None, t, t))
    for start, t in pack(transcript_units(transcript), emb):
        out.append(("body", start, t, prefix + t))
    return out


# --------------------------------------------------------------------------- index

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS items(id TEXT PRIMARY KEY, stamp TEXT, rec TEXT);
CREATE TABLE IF NOT EXISTS chunks(cid INTEGER PRIMARY KEY, item TEXT, kind TEXT, start_s INTEGER, text TEXT, vec BLOB);
CREATE INDEX IF NOT EXISTS chunks_item ON chunks(item);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, tokenize='trigram');
"""


def index_path(root=None):
    return os.path.join(root or store_dir(), "index.sqlite")


def connect(root=None):
    check_open(root)
    os.makedirs(root or store_dir(), exist_ok=True)
    db = sqlite3.connect(index_path(root))
    db.executescript(SCHEMA)
    want = {"model": config.get().model, "chunker": chunker()}
    have = dict(db.execute("SELECT key, value FROM meta").fetchall())
    if have and any(have.get(k) != v for k, v in want.items()):
        db.executescript("DELETE FROM items; DELETE FROM chunks; DELETE FROM chunks_fts;")
    db.executemany("INSERT OR REPLACE INTO meta VALUES (?,?)", list(want.items()))
    db.commit()
    return db


def _stamp(entry, rec, root):
    st = entry.stat()
    parts = [str(st.st_mtime_ns), str(st.st_size)]
    if rec is not None and rec.get("transcript"):
        try:
            t = os.stat(os.path.join(root, rec["transcript"]))
            parts += [str(t.st_mtime_ns), str(t.st_size)]
        except OSError:
            parts.append("missing")
    return ":".join(parts)


def sync(db=None, emb=None, root=None, quiet=True):
    """Bring the index level with the record files. Cheap when nothing changed (one stat per item)."""
    root = root or store_dir()
    own = db is None
    db = db or connect(root)
    known = dict(db.execute("SELECT id, stamp FROM items").fetchall())
    seen, todo = set(), []
    for e in iter_item_files(root):
        try:
            with open(e.path, encoding="utf-8") as f:
                rec = json.load(f)
        except (OSError, ValueError) as x:
            sys.stderr.write(f"watch-log: skipping unreadable {e.path}: {x}\n")
            continue
        seen.add(rec["id"])
        st = _stamp(e, rec, root)
        if known.get(rec["id"]) != st:
            todo.append((rec, st))
    gone = set(known) - seen
    for iid in gone:
        _drop(db, iid)
    if todo:
        emb = emb or Embedder()
        t0 = time.time()
        reused = embedded = 0
        for rec, st in todo:
            old = _old_vectors(db, rec["id"])
            _drop(db, rec["id"])
            ch = item_chunks(rec, read_transcript(rec, root), emb)
            # Only text that changed is embedded: an edit of tier, url or gist re-embeds the head chunk at most, never a
            # long transcript.
            new_texts = [c[3] for c in ch if c[3] not in old]
            fresh = dict(zip(new_texts, emb.embed(new_texts))) if new_texts else {}
            vecs = [old.get(c[3], fresh.get(c[3])) for c in ch]
            reused += len(ch) - len(new_texts)
            embedded += len(new_texts)
            for (kind, start, words, _m), v in zip(ch, vecs):
                vb = v if isinstance(v, bytes) else v.astype("float32").tobytes()
                cur = db.execute("INSERT INTO chunks(item, kind, start_s, text, vec) VALUES (?,?,?,?,?)",
                                 (rec["id"], kind, start, words, vb))
                db.execute("INSERT INTO chunks_fts(rowid, text) VALUES (?,?)", (cur.lastrowid, words))
            db.execute("INSERT OR REPLACE INTO items VALUES (?,?,?)",
                       (rec["id"], st, json.dumps(rec, ensure_ascii=False)))
        db.commit()
        if not quiet:
            sys.stderr.write(f"watch-log: indexed {len(todo)} item(s) in {time.time() - t0:.1f}s "
                             f"({embedded} chunks embedded, {reused} reused)\n")
    elif gone:
        db.commit()
    if own:
        db.close()
    return len(todo), len(gone)


def _old_vectors(db, iid):
    """{text the model saw: stored vector} for an item already indexed, rebuilt from its stored record: the head
    chunk is embedded as is, a body chunk with the title prefix (item_chunks)."""
    row = db.execute("SELECT rec FROM items WHERE id=?", (iid,)).fetchone()
    if not row:
        return {}
    title = (json.loads(row[0]).get("title") or "").strip()
    prefix = (title[:120] + " — ") if title else ""
    return {(t if kind == "head" else prefix + t): v
            for kind, t, v in db.execute("SELECT kind, text, vec FROM chunks WHERE item=?", (iid,))}


def _drop(db, iid):
    rows = [r[0] for r in db.execute("SELECT cid FROM chunks WHERE item=?", (iid,))]
    db.executemany("DELETE FROM chunks_fts WHERE rowid=?", [(r,) for r in rows])
    db.execute("DELETE FROM chunks WHERE item=?", (iid,))
    db.execute("DELETE FROM items WHERE id=?", (iid,))


# --------------------------------------------------------------------------- search

_STOP = set("""a an and are as at be been but by can could did do does doing for from had has have he her his how i
if in into is it its just like me my no not of on one or our she so some than that the their them then there these
they this those to too us was we were what when where which who why will with would you your about video where
whether one thing something someone guy talking said says saying""".split())


def query_terms(q):
    """English words (>=3 letters, not stopwords) and CJK runs; long CJK runs become overlapping bigrams."""
    terms = []
    for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9'._+-]*", q):
        w = w.lower().strip("'._-")
        if len(w) >= 3 and w not in _STOP:
            terms.append(w)
    for run in re.findall(r"[㐀-鿿]+", q):
        if len(run) <= 4:
            terms.append(run)
        else:
            terms += [run[i:i + 2] for i in range(len(run) - 1)]
    return list(dict.fromkeys(terms))


def _term_hits(db, term):
    """-> {cid: count} for chunks containing term."""
    if len(term) >= 3:
        rows = db.execute("SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?",
                          ('"' + term.replace('"', '""') + '"',)).fetchall()
    else:
        rows = db.execute("SELECT cid FROM chunks WHERE text LIKE ?", ("%" + term + "%",)).fetchall()
    return {r[0] for r in rows}


def _word_scores(db, terms, owner):
    """-> ({item: score}, {item: {cid: weight of the words in it}}). BM25 over whole videos, where a long one needs more
    hits, divided by the weight of all the words asked, also of those found nowhere: every word once in a video of
    average length is 1, and no video gets more than BM25_K1 + 1."""
    lengths = Counter(owner.values())
    mean = sum(lengths.values()) / len(lengths)
    score, by_chunk, whole = Counter(), {}, 0.0
    for t in terms:
        hits = _term_hits(db, t)
        n_hit = Counter(owner[c] for c in hits)
        idf = math.log(1 + len(lengths) / max(1, len(n_hit)))
        whole += idf
        for it, n in n_hit.items():
            score[it] += idf * n * (BM25_K1 + 1) / (n + BM25_K1 * (1 - BM25_B + BM25_B * lengths[it] / mean))
        for c in hits:
            chunk = by_chunk.setdefault(owner[c], Counter())
            chunk[c] += idf
    return {it: s / whole for it, s in score.items()}, by_chunk


def search(q, k=5, emb=None, db=None, root=None, word_weight=None, tiers=None, pid=None):
    """-> list of result dicts, best first. No language model involved. `pid`: the process that asks, when it is not this
    one. Raises Refused when the access rule says no."""
    root = root or store_dir()
    ok, why = access(pid or os.getpid(), root)
    if not ok:
        raise Refused(why)
    import numpy as np  # noqa: PLC0415
    word_weight = config.get().word_weight if word_weight is None else word_weight
    own = db is None
    db = db or connect(root)
    emb = emb or Embedder()
    sync(db, emb, root)
    rows = db.execute("SELECT cid, item, kind, start_s, text, vec FROM chunks").fetchall()
    if not rows:
        return []
    cids = [r[0] for r in rows]
    owner = [r[1] for r in rows]
    M = np.frombuffer(b"".join(r[5] for r in rows), dtype="float32").reshape(len(rows), -1)
    qv = emb.embed([q])[0]
    sims = M @ qv
    by_cid = {r[0]: r for r in rows}

    best_vec = {}
    for i, it in enumerate(owner):
        if it not in best_vec or sims[i] > sims[best_vec[it]]:
            best_vec[it] = i
    word_score, word_cids = _word_scores(db, query_terms(q), dict(zip(cids, owner)))

    recs = {iid: json.loads(r) for iid, r in db.execute("SELECT id, rec FROM items")}
    fused = {it: float(sims[i]) + word_weight * word_score.get(it, 0) for it, i in best_vec.items()}
    order = [it for it in sorted(fused, key=lambda it: -fused[it])
             if not tiers or recs.get(it, {}).get("tier") in tiers][:k]

    out = []
    for it in order:
        # the matching line: the item's chunk best by meaning, nudged by word hits
        cand = [i for i, o in enumerate(owner) if o == it]
        wc = word_cids.get(it, {})
        top = max(wc.values()) if wc else 1
        bi = max(cand, key=lambda i: sims[i] + 0.15 * wc.get(cids[i], 0) / top)
        cid, _, kind, start, text, _v = by_cid[cids[bi]]
        rec = recs.get(it, {"id": it})
        out.append({"id": it, "title": rec.get("title"), "creator": rec.get("creator"),
                    "platform": rec.get("platform"), "tier": rec.get("tier"),
                    "when": rec.get("watched_at") or rec.get("added_at"),
                    "url": rec.get("url"), "link": deep_link(rec.get("url"), rec.get("platform"), start),
                    "line": matching_line(text, q), "start_s": start, "chunk_kind": kind,
                    "score": round(fused[it], 5), "meaning": round(float(sims[bi]), 3),
                    "weak": float(sims[bi]) < WEAK_BELOW,
                    "words": round(word_score.get(it, 0), 2)})
    if own:
        db.close()
    return out


def matching_line(text, q, width=220):
    terms = query_terms(q)
    sents = [s for s in _SENT.split(text) if s.strip()] or [text]
    low = [s.lower() for s in sents]
    best = max(range(len(sents)), key=lambda i: sum(t in low[i] for t in terms)) if terms else 0
    if terms and not any(t in low[best] for t in terms):
        best = 0
    line = sents[best].strip()
    if len(line) < width // 2 and best + 1 < len(sents):
        line += (" " if not _is_cjk(line[-1:]) else "") + sents[best + 1].strip()
    return line if len(line) <= width else line[:width - 1] + "…"


def deep_link(url, platform, start):
    if not url or start is None or platform != "youtube":
        return url
    return url + ("&" if "?" in url else "?") + f"t={int(start)}s"
