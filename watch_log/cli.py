"""cli.py: the commands. `watch-log find|add|gist|serve|warmup --help`."""
import argparse
import json
import os
import re
import sys
import time

from . import __version__, config, fetch, gist, helper, store


def _prepare():
    try:
        store.check_open()
    except store.Refused as x:
        sys.exit(str(x))
    if config.get().prepare:
        config.get().prepare()


def plain(text):
    """Without control characters: a title is a stranger's text, and some of them give orders to a terminal."""
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", text)


def render(results):
    if not results:
        return "No match in the watch log."
    out = []
    if all(r.get("weak") for r in results):
        out.append("(weak matches only: the video may not be in the watch log)")
    for i, r in enumerate(results, 1):
        when = (r.get("when") or "")[:10]
        meta = ", ".join(x for x in (r.get("platform"), r.get("tier"), when and f"logged {when}",
                                     r.get("weak") and "weak match") if x)
        who = f" — {r['creator']}" if r.get("creator") else ""
        out.append(f"{i}. {r.get('title') or r['id']}{who}  ({meta})\n"
                   f"   \"{r['line']}\"\n"
                   f"   {r.get('link') or r.get('url') or ''}")
    return plain("\n".join(out))


def warmup():
    """Fetch the model if it is missing and bring the index level."""
    _prepare()
    emb = store.Embedder(allow_download=True)
    if os.path.isdir(os.path.join(store.store_dir(), "items")):
        store.sync(emb=emb, quiet=False)


def find(argv=None):
    ap = argparse.ArgumentParser(prog="watch-log find", description="Find a video from a fragment of what it said.")
    ap.add_argument("fragment", nargs="*")
    ap.add_argument("-k", type=int, default=5, help="how many results")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--tier", help="comma list of tiers to keep (seen,kept,inspiration,key)")
    ap.add_argument("--no-server", action="store_true", help="search in this process, skip the warm helper")
    ap.add_argument("--time", action="store_true", help="print the query time to stderr")
    ap.add_argument("--warmup", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.warmup:
        return warmup()
    if not a.fragment:
        ap.error("give a fragment to search for")
    ok, why = store.access(os.getpid())
    if not ok:
        sys.exit(why)
    q = " ".join(a.fragment)
    tiers = a.tier.split(",") if a.tier else None
    t0 = time.time()
    res = None if a.no_server else helper.ask(q, a.k, tiers)
    if res is None:
        _prepare()
        res = store.search(q, k=a.k, tiers=tiers)
        if not a.no_server:
            helper.spawn()          # warm for the next query
    print(json.dumps(res, ensure_ascii=False, indent=1) if a.json else render(res))
    if a.time:
        sys.stderr.write(f"watch-log: query took {time.time() - t0:.3f}s\n")


def add(argv=None):
    ap = argparse.ArgumentParser(prog="watch-log add", description="Put videos into the log.")
    ap.add_argument("urls", nargs="*")
    ap.add_argument("--feed", help="JSON Lines file of entries ('-' = stdin); the format: fetch.py")
    ap.add_argument("--tier", default="kept", choices=store.TIERS)
    ap.add_argument("--watched", help="when you watched it (ISO time)")
    ap.add_argument("--route", default="add", help="a word for where this came from")
    ap.add_argument("--no-gist", action="store_true")
    ap.add_argument("--refetch", action="store_true", help="fetch again even when a transcript is held")
    a = ap.parse_args(argv)
    _prepare()
    entries = [{"url": u, "tier": a.tier, "watched_at": a.watched, "route": a.route} for u in a.urls]
    if a.feed:
        fh = sys.stdin if a.feed == "-" else open(a.feed, encoding="utf-8")
        with fh:
            entries += [json.loads(line) for line in fh if line.strip()]
    if not entries:
        ap.error("give a url or --feed")
    failed = 0
    for e in entries:
        try:
            status, rec = fetch.ingest(e, fetch=True if a.refetch else None, gist=not a.no_gist, index=False)
            extra = f" [{rec['status']}]" if rec.get("status") else ""
            print(plain(f"{status} {rec['id']} {rec.get('tier')} {rec.get('title') or ''}{extra}"), flush=True)
        except Exception as x:  # noqa: BLE001
            failed += 1
            print(plain(f"failed {e.get('url')} {type(x).__name__}: {str(x)[:300]}"), flush=True)
    if not a.no_gist and gist.enabled():    # a gist that failed earlier is tried again, a few at a time
        for rec in gist.missing(fetch.GIST_CATCHUP):
            if gist.try_gist(rec):
                print(f"gist caught up for {rec['id']}", flush=True)
    store.sync(quiet=False)
    sys.exit(1 if failed else 0)


def gists(argv=None):
    ap = argparse.ArgumentParser(prog="watch-log gist", description="Write the gists that are missing.")
    ap.add_argument("ids", nargs="*", help="rewrite the gist of these items")
    ap.add_argument("--max", type=int)
    ap.add_argument("--workers", type=int, default=4, help="calls in parallel")
    a = ap.parse_args(argv)
    _prepare()
    sys.exit(1 if gist.run(a.ids, a.max, a.workers) else 0)


def serve(argv=None):
    ap = argparse.ArgumentParser(prog="watch-log serve", description="Keep the model loaded for fast searches.")
    ap.add_argument("--forever", action="store_true", help="never leave for lack of queries")
    a = ap.parse_args(argv)
    _prepare()
    helper.serve(a.forever)


COMMANDS = {"find": find, "add": add, "gist": gists, "serve": serve}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="watch-log", description=(
        "Find a video you watched from a fragment of what it said, in any language."))
    ap.add_argument("--config", help="TOML file (default: $WATCHLOG_CONFIG, ~/.config/watch-log/config.toml)")
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("command", choices=[*COMMANDS, "warmup"], help="warmup: fetch the model and bring the index level")
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    config.load(a.config)
    return warmup() if a.command == "warmup" else COMMANDS[a.command](a.rest)
