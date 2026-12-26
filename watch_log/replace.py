"""replace.py: put the real video in the place of a placeholder: one record afterwards, never two.

For a program that files something before it knows the link (a screenshot of a reel, say) under a url of its own, so that
it can be found at once, and later learns the real one.
"""
import os

from . import fetch as fetch_mod, gist as gist_mod, store

CARRY_HEAD = "Saved before its link was found:"


def replace(old_url, entry, fetch=None, gist=True, index=True):
    """-> ("replaced", record). The real video goes in as any other, with the higher of the two tiers and the earlier
    watched_at. The placeholder's text goes to the end of its description, so a search for that still lands; its routes
    and its url are kept; then the placeholder's files are removed.

    Without a placeholder this is a plain ingest(). When the fetch fails nothing is removed: the error is raised and the
    placeholder stays for a later call."""
    platform, native, _ = fetch_mod.identify(old_url)
    old_id = f"{platform}:{native}"
    old = store.load_item(old_id)
    if not old:
        return fetch_mod.ingest(entry, fetch=fetch, gist=gist, index=index)
    e = dict(entry)
    rank = fetch_mod.TIER_RANK
    if rank[old["tier"]] > rank[e.get("tier") or "kept"]:
        e["tier"] = old["tier"]
    w = old.get("watched_at")
    if w and (not e.get("watched_at") or w < e["watched_at"]):
        e["watched_at"] = w
    _, rec = fetch_mod.ingest(e, fetch=fetch, gist=False, index=False)
    if rec["id"] == old_id:                      # the "real" link is the placeholder's own: nothing to swap
        return "updated", rec
    text = (old.get("description") or "").strip()
    if text and text not in (rec.get("description") or ""):
        rec["description"] = f"{(rec.get('description') or '').rstrip()}\n\n{CARRY_HEAD}\n{text}".strip()
    routes = rec.setdefault("routes", [])
    for r in [old.get("route")] + list(old.get("routes") or []):
        if r and r != rec.get("route") and r not in routes:
            routes.append(r)
    rec["replaces"] = sorted(set(rec.get("replaces") or []) | {old["url"]})
    store.save_item(rec)
    if gist and rank[rec["tier"]] >= rank["kept"] and not rec.get("gist"):
        gist_mod.try_gist(rec)
    for path in ([os.path.join(store.store_dir(), old["transcript"])] if old.get("transcript") else []) \
            + [store.item_path(old_id)]:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
    if index:
        store.sync()
    return "replaced", store.load_item(rec["id"])
