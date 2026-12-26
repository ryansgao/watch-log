"""fetch.py: put a video into the log. Its metadata and transcript are fetched, a gist is written, it is indexed.

What the built-in fetchers use:
  youtube       yt-dlp: metadata and captions; speech-to-text when a video has no captions
  instagram, x, douyin, any other site yt-dlp knows
                yt-dlp: metadata and audio, then speech-to-text. A clip with no sound keeps its caption
  other pages   the text of the page (needs the `pages` extra)
Requests to one platform are spaced out (PACE_S), also between processes, through a lock file in the store: a burst of
requests gets an address blocked.

THE FEED (`watch-log add --feed FILE`, "-" for stdin): how another program hands over what somebody watched. One JSON
object per line:

    {"url": "...", "tier": "seen|kept|inspiration|key", "route": "browser-history",
     "watched_at": "2026-12-03T09:12:00", "title": "...", "creator": "...", "description": "..."}

  * only "url" is required; title, creator and description are used as given;
  * tier "seen" is a pointer with whatever metadata came along: nothing is fetched and no model is called (only a short
    link of Douyin is asked where it leads). From tier "kept" up a video is fetched and given a gist;
  * a known video is merged: its tier only goes up, the earliest watched_at stays, the route is added to "routes", and
    nothing already written is overwritten.
A Python program can call ingest(entry) instead.
"""
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit

from . import config, gist as gist_mod, store

PACE_S = {"youtube": 20, "instagram": 15, "douyin": 20, "x": 5, "web": 2}
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0.0.0 Safari/537.36")
TIER_RANK = {t: i for i, t in enumerate(store.TIERS)}


class FetchError(Exception):
    pass


class NoSpeechToText(FetchError):
    """The tool is missing, not the sound: the record is kept with what its page said."""


# --------------------------------------------------------------------------- url -> (platform, native id, canonical url)

def identify(url):
    """-> (platform, native id, canonical url). Two links to one video give the same three. ValueError for anything that is no
    web link: a text that begins with "-" would be an option to the programs that fetch."""
    u = url.strip()
    if re.match(r"\w[\w.-]*\.[a-z]+/", u):          # youtu.be/..., copied without its https://
        u = "https://" + u
    if not is_web(u):
        raise ValueError(f"not a web link (http or https): {u[:200]!r}")
    m = re.search(r"(?:youtube\.com/(?:watch\?(?:.*&)?v=|shorts/|live/|embed/)|youtu\.be/)([\w-]{11})", u)
    if m:
        return "youtube", m.group(1), f"https://www.youtube.com/watch?v={m.group(1)}"
    m = re.search(r"instagram\.com/(?:[\w.]+/)?(?:reel|reels|p|tv)/([\w-]+)", u)
    if m:
        return "instagram", m.group(1), f"https://www.instagram.com/reel/{m.group(1)}/"
    host = urlsplit(u).hostname
    if host == "v.douyin.com" or host == "iesdouyin.com" or host.endswith(".iesdouyin.com"):
        u = _resolve_redirect(u)
    m = re.search(r"douyin\.com/(?:video|note)/(\d+)", u) or re.search(r"/share/video/(\d+)", u) \
        or re.search(r"modal_id=(\d+)", u)
    if m:
        return "douyin", m.group(1), f"https://www.douyin.com/video/{m.group(1)}"
    m = re.search(r"(?:\w*twitter|(?<![\w-])x)\.com/([\w]+)/status/(\d+)", u)
    if m:
        return "x", m.group(2), f"https://x.com/{m.group(1)}/status/{m.group(2)}"
    return "web", hashlib.sha1(u.encode()).hexdigest()[:16], u


def is_web(u):
    try:
        return urlsplit(u).scheme in ("http", "https") and bool(urlsplit(u).hostname)
    except ValueError:
        return False


def _resolve_redirect(u):
    r = subprocess.run(["curl", "-sI", "-A", UA, "--max-time", "20", "--proto", "=http,https", "--", u],
                       capture_output=True, text=True)
    m = re.search(r"^location:\s*(\S+)", r.stdout, re.I | re.M)
    return m.group(1) if m and is_web(m.group(1)) else u


# --------------------------------------------------------------------------- pacing

def pace(platform):
    """Wait until enough seconds have passed since any process last asked this platform for something."""
    gap = {**PACE_S, **config.get().pace}.get(platform, 2)
    path = os.path.join(store.store_dir(), ".pace.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            with open(path) as f:
                last = json.load(f)
        except (OSError, ValueError):
            last = {}
        wait = last.get(platform, 0) + gap - time.time()
        if wait > 0:
            time.sleep(wait)
        last[platform] = time.time()
        with open(path, "w") as f:
            json.dump(last, f)


# --------------------------------------------------------------------------- tools

def run(cmd, timeout=900, **kw):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", f"timed out after {timeout}s")
    except FileNotFoundError:
        return subprocess.CompletedProcess(cmd, 127, "", f"{cmd[0]} is not installed")


def ytdlp(args, url, timeout):
    """Run yt-dlp on a link: the one installed with this package, else the one on the PATH. It starts in an empty folder and
    without the current one on its import path (-P): from there it would take settings (yt-dlp.conf) and code."""
    program = [sys.executable, "-P", "-m", "yt_dlp"] if importlib.util.find_spec("yt_dlp") else ["yt-dlp"]
    with tempfile.TemporaryDirectory(prefix="watch-log-") as empty:
        return run([*program, *args, "--", url], timeout=timeout, cwd=empty)


def why(r):
    """What a failed program said, short enough for a record: yt-dlp's last ERROR line without its request for a bug
    report, else the end of the output."""
    said = (r.stderr or r.stdout).strip()
    errors = [line for line in said.splitlines() if line.startswith("ERROR: ")]
    return re.split(r"[;.] +please report this issue", errors[-1][7:])[0][:300] if errors else said[-300:]


def ytdlp_json(url, extra=()):
    r = ytdlp(["-J", "--skip-download", "--ignore-no-formats-error", *extra], url, 180)
    if r.returncode != 0 or not r.stdout.strip():
        raise FetchError(f"yt-dlp metadata: {why(r)}")
    info = json.loads(r.stdout)
    refused = re.search(r"Sign in to confirm[^.\n]*", r.stderr)     # only a warning, because the title still came
    if refused and not info.get("formats"):
        info["refused"] = refused.group(0)
    return info


def download_audio(url, folder, extra=()):
    """-> (path of the audio, or None; what yt-dlp said)."""
    r = ytdlp(["--no-warnings", *extra, "-f", "bestaudio/best", "-o", os.path.join(folder, "media.%(ext)s")], url, 600)
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.startswith("media.")]
    return (files[0] if r.returncode == 0 and files else None), why(r)


def has_audio(path):
    r = run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", path],
            timeout=60)
    return r.returncode == 127 or bool(r.stdout.strip())        # no ffprobe: let the speech-to-text find out


def transcribe(path, language=None, model="small", vad=True):
    """-> ("[mm:ss] text" lines, language)."""
    own = config.get().transcribe
    if own:
        return own(path, language=language, model=model, vad=vad)
    try:
        import numpy as np  # noqa: PLC0415
        from faster_whisper import WhisperModel, download_model  # noqa: PLC0415
    except ImportError:
        raise NoSpeechToText("speech-to-text is not installed: pip install '.[speech]' in the folder of watch-log") from None
    raw = subprocess.run(["ffmpeg", "-v", "quiet", "-i", path, "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
                         capture_output=True, check=True).stdout
    # download_model() names the folder of the model: by its bare name, a folder "small" lying here would be taken for it.
    segments, info = WhisperModel(download_model(model), device="cpu", compute_type="int8").transcribe(
        np.frombuffer(raw, dtype=np.float32), language=language, vad_filter=vad)
    return paragraphs([(s.start, s.text) for s in segments]), info.language


def paragraphs(cues, window=30):
    """[(seconds, text)] -> one "[mm:ss] text" line per `window` seconds."""
    out, buf, anchor = [], [], 0
    for start, text in cues:
        text = " ".join(text.split())
        if not text:
            continue
        if buf and start - anchor >= window:
            out.append((anchor, " ".join(buf)))
            buf = []
        if not buf:
            anchor = start
        buf.append(text)
    if buf:
        out.append((anchor, " ".join(buf)))
    return "\n".join(f"[{stamp(at)}] {text}" for at, text in out)


def stamp(seconds):
    h, m, s = int(seconds) // 3600, int(seconds) % 3600 // 60, int(seconds) % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _date(yyyymmdd):
    return f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}-{yyyymmdd[6:8]}" if yyyymmdd and len(yyyymmdd) == 8 else None


# --------------------------------------------------------------------------- fetchers -> (fields, transcript)

def speech(url, fields, folder):
    """The transcript of a video's sound. What went wrong goes into fields["status"]: the record keeps its caption."""
    path, said = download_audio(url, folder)
    if not path:
        fields["status"] = f"no media: {said}"
        return ""
    if not has_audio(path):
        fields["status"] = "no audio (muted at source); caption only"
        return ""
    try:
        text, language = transcribe(path)
    except NoSpeechToText as x:
        fields["status"] = str(x)
        return ""
    fields.update(transcript_source="asr-whisper-small", language=language)
    return text


def caption_track(info):
    """(language code, by hand?) of the best caption track in yt-dlp's metadata: written by a person before automatic,
    the video's own language before any other. None when there is none."""
    spoken = (info.get("language") or "").split("-")[0]
    for tracks, by_hand in ((info.get("subtitles") or {}, True), (info.get("automatic_captions") or {}, False)):
        codes = [c for c in tracks if c != "live_chat"]
        own = [c for c in codes if spoken and c.split("-")[0] == spoken] or [c for c in codes if c.endswith("-orig")]
        if own:
            return next((c for c in own if c.endswith("-orig")), own[0]), by_hand
        if codes and by_hand:
            return codes[0], True
    return None


def captions(url, native, folder, info):
    """-> (transcript, its source) from YouTube's own captions, else from speech-to-text."""
    track = caption_track(info)
    if not track and info.get("refused"):
        raise FetchError(f"YouTube refused this address ({info['refused']}). Later, or from another network, it may answer")
    if track:
        code, by_hand = track
        r = ytdlp(["--skip-download", "--no-warnings", "--write-subs" if by_hand else "--write-auto-subs", "--sub-langs",
                   re.escape(code), "--sub-format", "json3", "-o", os.path.join(folder, "captions")], url, 300)
        files = [os.path.join(folder, f) for f in os.listdir(folder) if f.startswith("captions")]
        if files:
            with open(files[0], encoding="utf-8") as f:
                events = json.load(f).get("events") or []
            text = paragraphs([(e.get("tStartMs", 0) / 1000, "".join(s.get("utf8", "") for s in e.get("segs") or ()))
                               for e in events])
            if text:
                return text, f"youtube captions ({code}{'' if by_hand else ', automatic'})"
        if r.returncode:
            sys.stderr.write(f"watch-log: captions of {native}: {why(r)}\n")
    fields = {}
    pace("youtube")
    text = speech(url, fields, folder)
    if not text:
        raise FetchError(fields.get("status") or "nothing was said")
    return text, fields["transcript_source"]


def fetch_youtube(native, url, folder, extra=()):
    pace("youtube")
    info = ytdlp_json(url, extra)
    fields = {"title": info.get("title"), "creator": info.get("channel") or info.get("uploader"),
              "description": info.get("description"), "published": _date(info.get("upload_date")),
              "duration_s": info.get("duration"), "language": info.get("language")}
    pace("youtube")
    own = config.get().captions
    try:
        text, fields["transcript_source"] = own(url, native, folder) if own else captions(url, native, folder, info)
    except FetchError as x:
        fields["status"] = f"no transcript: {x}"
        return fields, ""
    return fields, text


def fetch_instagram(native, url, folder):
    pace("instagram")
    info = ytdlp_json(url)
    fields = {"title": (info.get("title") or "").strip() or None,
              "creator": info.get("channel") or info.get("uploader_id") or info.get("uploader"),
              "description": info.get("description"), "published": _date(info.get("upload_date")),
              "duration_s": info.get("duration")}
    if fields["title"] and fields["description"] and fields["title"] in fields["description"]:
        fields["title"] = None
    if fields["title"] and re.match(r"^(Video|Reel|Post) by ", fields["title"]):   # yt-dlp's placeholder title
        fields["title"] = None
    if not fields["title"] and fields["description"]:
        fields["title"] = fields["description"].split("\n")[0][:100]
    pace("instagram")
    return fields, speech(url, fields, folder)


def fetch_media(platform):
    """A fetcher for a site yt-dlp knows: metadata, then the sound."""
    def fetcher(native, url, folder):
        pace(platform)
        info = ytdlp_json(url)
        fields = {"title": info.get("title"), "creator": info.get("uploader") or info.get("channel"),
                  "description": info.get("description"), "duration_s": info.get("duration")}
        pace(platform)
        return fields, speech(url, fields, folder)
    return fetcher


def page_text(url):
    own = config.get().page_text
    if own:
        return own(url)
    try:
        import trafilatura  # noqa: PLC0415
    except ImportError:
        raise FetchError("not a video yt-dlp knows; to keep the text of pages: pip install '.[pages]' in the folder of watch-log") from None
    page = trafilatura.fetch_url(url)
    text = page and trafilatura.extract(page, with_metadata=False)
    if not text:
        raise FetchError("no text found on the page")
    title = trafilatura.extract_metadata(page)
    return f"{title.title}\n\n{text}" if title and title.title else text


def fetch_web(native, url, folder):
    try:
        return fetch_media("web")(native, url, folder)
    except FetchError:
        text = page_text(url)
        first = next((line.lstrip("# ").strip() for line in text.splitlines() if line.strip()), url)
        return {"title": first[:150], "transcript_source": "page text"}, text


FETCHERS = {"youtube": fetch_youtube, "instagram": fetch_instagram, "douyin": fetch_media("douyin"), "x": fetch_media("x"),
            "web": fetch_web}


# --------------------------------------------------------------------------- the one way in

GIST_CATCHUP = 3   # older records without a gist that each `add` tries again


def ingest(entry, fetch=None, gist=True, index=True):
    """entry: {"url", and optionally tier, route, watched_at, title, creator, description}. fetch=None: fetch when the tier
    is kept or above and no transcript is held yet. -> ("added" or "updated", record)."""
    for k in ("url", "tier", "route", "watched_at", "title", "creator", "description"):
        if entry.get(k) is not None and not isinstance(entry[k], str):
            raise ValueError(f"{k} must be a text, got {entry[k]!r:.100}")
    platform, native, url = identify(entry["url"])
    iid = f"{platform}:{native}"
    tier = entry.get("tier") or "kept"
    if tier not in store.TIERS:
        raise ValueError(f"unknown tier {tier!r}")
    old = store.load_item(iid)
    rec = dict(old) if old else {"id": iid, "url": url, "platform": platform, "added_at": store.now_iso(),
                                 "tier": tier, "route": entry.get("route", "add")}
    if old:
        if TIER_RANK[tier] > TIER_RANK[old["tier"]]:
            rec["tier"] = tier
        routes = rec.setdefault("routes", [])
        r = entry.get("route", "add")
        if r != rec.get("route") and r not in routes:
            routes.append(r)
    w = entry.get("watched_at")
    if w and (not rec.get("watched_at") or w < rec["watched_at"]):
        rec["watched_at"] = w
    for k in ("title", "creator", "description"):
        if entry.get(k) and not rec.get(k):
            rec[k] = entry[k]
    transcript = None
    want_fetch = fetch if fetch is not None else (TIER_RANK[rec["tier"]] >= TIER_RANK["kept"] and not rec.get("transcript"))
    if want_fetch:
        tmp = tempfile.mkdtemp(prefix="watch-log-")
        try:
            own = config.get().fetch
            fields, transcript = own(platform, native, url, tmp) if own else FETCHERS[platform](native, url, tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        for k, v in fields.items():
            if v and (k in ("status", "transcript_source") or not rec.get(k)):
                rec[k] = v
        if transcript and "status" in rec and not fields.get("status"):
            rec.pop("status")
    store.save_item(rec, transcript)
    if gist and TIER_RANK[rec["tier"]] >= TIER_RANK["kept"] and not rec.get("gist"):
        gist_mod.try_gist(rec)
    if index:
        store.sync()
    return ("updated" if old else "added"), store.load_item(iid)
