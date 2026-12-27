"""Tests of watch-log: no network, no model download, no language model, nothing outside a temporary folder.

Run from the repository root:  python3 -m unittest discover -s tests -v
The embedding model is replaced by a stand-in that knows words only. WATCHLOG_TEST_MODEL=1 also runs the searches that
need the real one (fetched once, about 240 MB).
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import types
import unittest
import unittest.mock as mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
for key in [k for k in os.environ if k.startswith("WATCHLOG_") and k != "WATCHLOG_TEST_MODEL"]:
    del os.environ[key]

import numpy as np  # noqa: E402

from watch_log import cli, config, fetch, gist, helper, store  # noqa: E402
from watch_log.replace import replace  # noqa: E402


class WordEmbedder:
    """Stands in for the model: a text is the bag of its words (Chinese: its characters)."""

    def __init__(self, model=None, allow_download=False):
        self.embedded = 0

    def ntokens(self, texts):
        return [len(re.findall(r"\w+?(?=[一-鿿])|[一-鿿]|[A-Za-z0-9']+", t)) or 1 for t in texts]

    def embed(self, texts):
        self.embedded += len(texts)
        out = np.zeros((len(texts), 512), dtype="float32")
        for row, t in zip(out, texts):
            for w in re.findall(r"[一-鿿]|[a-z0-9]+", t.lower()):
                row[int(hashlib.md5(w.encode()).hexdigest(), 16) % 512] += 1
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


class Log(unittest.TestCase):
    """An empty store in a temporary folder and the stand-in model."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="watch-log-test-")
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        config.configure(store=os.path.join(self.root, "store"), models=os.path.join(self.root, "models"))
        self.addCleanup(config.configure)
        self.patch(store, "Embedder", WordEmbedder)
        self.patch(fetch, "PACE_S", dict.fromkeys(fetch.PACE_S, 0))
        self.patch(fetch, "run", lambda cmd, **k: self.fail(f"a test ran {cmd}"))

    def patch(self, where, name, value):
        p = mock.patch.object(where, name, value)
        p.start()
        self.addCleanup(p.stop)

    def put(self, iid, title, transcript=None, tier="kept", **more):
        platform, native = iid.split(":")
        return store.save_item({"id": iid, "url": f"https://{platform}.example/{native}", "platform": platform,
                                "title": title, "tier": tier, **more}, transcript)

    def found(self, q, **k):
        return [r["id"] for r in store.search(q, **k)]


class Links(unittest.TestCase):
    def test_identify(self):
        for url, want in [
                ("https://youtu.be/AAAAAAAAAAA?si=x", ("youtube", "AAAAAAAAAAA")),
                ("https://www.youtube.com/shorts/AAAAAAAAAAA", ("youtube", "AAAAAAAAAAA")),
                ("https://www.youtube.com/watch?app=desktop&v=AAAA-AA_AAA&t=3", ("youtube", "AAAA-AA_AAA")),
                ("https://www.instagram.com/someone/reel/Abc123/", ("instagram", "Abc123")),
                ("https://www.instagram.com/p/Abc123/?img_index=1", ("instagram", "Abc123")),
                ("https://www.douyin.com/video/123456", ("douyin", "123456")),
                ("https://www.douyin.com/user/self?modal_id=123456", ("douyin", "123456")),
                ("https://twitter.com/someone/status/42", ("x", "42"))]:
            with self.subTest(url):
                self.assertEqual(fetch.identify(url)[:2], want)
        self.assertEqual(fetch.identify("https://youtu.be/AAAAAAAAAAA")[2], "https://www.youtube.com/watch?v=AAAAAAAAAAA")
        self.assertEqual(fetch.identify("youtu.be/AAAAAAAAAAA")[0], "youtube")
        for url in ("https://example.com/a", "https://www.netflix.com/foo/status/12"):
            self.assertEqual(fetch.identify(url)[0], "web")

    def test_only_a_web_link_reaches_a_program(self):
        asked = []

        def curl(cmd, **k):
            asked.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "HTTP/1.1 302\nLocation: --config-locations=/tmp/evil\n", "")
        with mock.patch.object(subprocess, "run", curl):
            for url in ("--rm-cache-dir", "--config-locations=/tmp/x", "file:///etc/passwd", "gopher://127.0.0.1:1/_X?v.douyin.com/",
                        "http://", "http://[", "-x.com/a/", ""):
                with self.subTest(url), self.assertRaises(ValueError):
                    fetch.identify(url)
            self.assertEqual(fetch.identify("http://attacker.example/v.douyin.com/")[2], "http://attacker.example/v.douyin.com/")
            self.assertEqual(asked, [])
            self.assertEqual(fetch.identify("https://v.douyin.com/abc/")[2], "https://v.douyin.com/abc/")
            self.assertEqual(asked[0][-2:], ["--", "https://v.douyin.com/abc/"])

    def test_a_link_jumps_to_the_moment(self):
        self.assertEqual(store.deep_link("https://www.youtube.com/watch?v=x", "youtube", 65), "https://www.youtube.com/watch?v=x&t=65s")
        self.assertEqual(store.deep_link("https://x.com/a/status/1", "x", 65), "https://x.com/a/status/1")


class Words(unittest.TestCase):
    def test_query_terms(self):
        self.assertEqual(store.query_terms("薄荷"), ["薄荷"])
        terms = store.query_terms("the chamber fills from the upper canal")
        self.assertIn("chamber", terms)
        self.assertFalse({"the", "from"} & set(terms))
        self.assertIn("阳台", store.query_terms("阳台上的薄荷怎么修剪"))

    def test_chunks_fit_the_window(self):
        emb, budget = WordEmbedder(), 40
        english = "[00:05] " + " ".join(f"This is sentence number {i} about canal locks." for i in range(60))
        chinese = "[01:00:10] " + "薄荷长高以后把顶上的嫩枝剪掉旁边就会再发出两根新的枝条" * 20       # no punctuation at all
        for text, start in ((english, 5), (chinese, 3610)):
            chunks = store.pack(store.transcript_units(text), emb, budget)
            self.assertGreaterEqual(len(chunks), 3)
            self.assertEqual(chunks[0][0], start)
            self.assertLessEqual(max(emb.ntokens([c[1] for c in chunks])), budget + 5)

    def test_paragraphs(self):
        cues = [(0, "one"), (12, " two\n"), (31, "three"), (3700, "four"), (3701, "  ")]
        self.assertEqual(fetch.paragraphs(cues), "[00:00] one two\n[00:31] three\n[1:01:40] four")


class Records(Log):
    entry = {"url": "https://youtu.be/AAAAAAAAAAA", "tier": "seen", "route": "history", "watched_at": "2026-12-02T10:00",
             "title": "Reading a sundial", "description": "The shadow falls on the hour; the plate leans by the latitude."}

    def test_a_known_video_is_merged(self):
        status, rec = fetch.ingest(self.entry)
        self.assertEqual((status, rec["tier"], "transcript" in rec), ("added", "seen", False))
        status, rec = fetch.ingest({**self.entry, "route": "share", "watched_at": "2026-12-03T10:00", "title": "other"})
        self.assertEqual((status, rec["watched_at"], rec["routes"], rec["title"]),
                         ("updated", "2026-12-02T10:00", ["share"], "Reading a sundial"))
        self.assertEqual(fetch.ingest({**self.entry, "tier": "key"}, fetch=False)[1]["tier"], "key")
        self.assertEqual(fetch.ingest(self.entry, fetch=False)[1]["tier"], "key")         # never goes down
        with self.assertRaises(ValueError):
            fetch.ingest({**self.entry, "tier": "best"})

    def test_a_record_needs_a_web_link(self):
        rec = {"id": "youtube:B", "url": "YouTube", "platform": "youtube", "tier": "kept"}
        with self.assertRaises(ValueError):
            store.save_item(rec)
        self.assertFalse(os.path.exists(store.item_path("youtube:B")))

    def test_a_placeholder_is_replaced_in_place(self):
        note = "https://placeholder.invalid/1"
        fetch.ingest({"url": note, "tier": "inspiration", "route": "phone", "watched_at": "2026-12-05T11:00",
                      "title": "not found yet", "description": "my note: the one with the paper lantern"}, fetch=False)
        real = {"url": "https://www.instagram.com/reel/Abc123/", "tier": "kept", "watched_at": "2026-12-05T12:00", "title": "Lantern"}
        self.patch(fetch, "FETCHERS", {**fetch.FETCHERS, "instagram": mock.Mock(side_effect=fetch.FetchError("gone"))})
        with self.assertRaises(fetch.FetchError):
            replace(note, real)
        self.assertEqual(self.found("the paper lantern"), ["web:" + fetch.identify(note)[1]])     # it stays
        status, rec = replace(note, real, fetch=False)
        self.assertEqual((status, rec["tier"], rec["watched_at"], rec["replaces"], rec["routes"]),
                         ("replaced", "inspiration", "2026-12-05T11:00", [note], ["phone"]))
        self.assertEqual(self.found("the paper lantern"), ["instagram:Abc123"])
        self.assertEqual(replace("https://placeholder.invalid/none", self.entry)[0], "added")


class Searching(Log):
    def setUp(self):
        super().setUp()
        self.put("youtube:1", "Canal locks", "[00:00] welcome back\n[01:10] the chamber fills with water and lifts the boat to the upper canal")
        self.put("douyin:2", "阳台上的薄荷怎么剪", "[00:00] 薄荷长高以后要剪顶。\n[00:30] 剪下来的枝条插在水里会长根。", tier="seen")
        self.put("x:3", "Darning", "[00:00] weave the wool over and under until the hole is closed")

    def test_finds_the_line_and_the_moment(self):
        r = store.search("a boat lifted by water", k=1)[0]
        self.assertEqual((r["id"], r["start_s"]), ("youtube:1", 0))         # both paragraphs fit in one chunk
        self.assertIn("chamber fills with water", r["line"])
        self.assertEqual(self.found("薄荷", k=1), ["douyin:2"])
        self.assertEqual(self.found("水里长根", k=1), ["douyin:2"])

    def test_the_closest_in_meaning_beats_stray_words(self):
        class Meaning(WordEmbedder):
            """The question and the Chinese video mean nearly the same; every other text is far from both."""
            def embed(self, texts):
                near = [0.8 if re.search("[一-鿿]", t) else 1.0 if t == q else 0.3 for t in texts]
                return np.array([[n, (1 - n * n) ** 0.5] for n in near], dtype="float32").reshape(-1, 2)

        q = "cutting back herbs on a balcony, how far down does the stem go"
        self.put("youtube:5", "A long talk", "\n".join(f"[{i:02d}:00] far more on this, down to detail {i}" for i in range(50)))
        self.patch(store, "Embedder", Meaning)
        self.assertEqual(self.found(q, k=1), ["douyin:2"])

    def test_words(self):
        def words(q):
            return {r["id"]: r["words"] for r in store.search(q)}
        self.assertEqual(words("zeppelin")["x:3"], 0)
        self.assertGreater(words("wool")["x:3"], words("wool zeppelin")["x:3"])       # a word found nowhere is missed
        self.put("youtube:6", "Wool", "\n".join(f"[{i:02d}:00] sentence {i} is about other things entirely" for i in range(50)))
        self.assertGreater(words("wool")["x:3"], words("wool")["youtube:6"])          # one hit in a long video weighs less

    def test_tiers(self):
        self.assertNotIn("douyin:2", self.found("薄荷", tiers=["kept"]))

    def test_a_hand_edit_a_deletion_and_a_new_model_reach_the_next_search(self):
        path = store.item_path("x:3")
        with open(path, encoding="utf-8") as f:
            rec = json.load(f)
        rec["title"] = "striped awning"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rec, f)
        self.assertEqual(self.found("striped awning", k=1), ["x:3"])
        os.remove(path)
        self.assertNotIn("x:3", self.found("striped awning"))
        config.get().chunk_tokens = 50
        self.assertEqual(store.sync(), (2, 0))                              # cut again

    def test_only_changed_text_is_embedded(self):
        body = "\n".join(f"[{i:02d}:00] sentence number {i} about canal locks and boats" for i in range(40))
        self.put("youtube:4", "Long lecture", body)
        store.sync()
        emb, rec = WordEmbedder(), store.load_item("youtube:4")
        store.save_item({**rec, "tier": "key"})
        store.sync(emb=emb)
        self.assertEqual(emb.embedded, 0)
        store.save_item({**rec, "gist": "Water does the lifting."})
        store.sync(emb=emb)
        self.assertEqual(emb.embedded, 1)                                   # the head, not the transcript

    def test_an_empty_store(self):
        config.configure(store=os.path.join(self.root, "none"))
        self.assertEqual(self.found("anything"), [])
        self.assertEqual(cli.render([]), "No match in the watch log.")


class Fetching(Log):
    INFO = {"title": "T", "channel": "C", "upload_date": "20261201", "duration": 60, "language": "en",
            "automatic_captions": {"en-orig": [], "en": [], "fr": []}}

    def tool(self, **reply):
        """Stand in for the programs: yt-dlp metadata, captions, media; ffprobe."""
        self.calls = []

        def run(cmd, **k):
            self.calls.append(cmd)
            out = lambda rc, text="", err="": subprocess.CompletedProcess(cmd, rc, text, err)     # noqa: E731
            if cmd[0] == "ffprobe":
                return out(0, "" if reply.get("silent") else "0\n")
            if "-J" in cmd:
                return (out(0, json.dumps(reply["info"]), reply.get("warned", "")) if "info" in reply
                        else out(1, err="Unsupported URL"))
            into = cmd[cmd.index("-o") + 1]
            if "--skip-download" in cmd:
                if "events" not in reply:
                    return out(1, err="429")
                with open(into + ".en.json3", "w") as f:
                    json.dump({"events": reply["events"]}, f)
            elif reply.get("media", True):
                open(into.replace("%(ext)s", "m4a"), "w").close()
            else:
                return out(1, err="no formats")
            return out(0)
        self.patch(fetch, "run", run)

    def add(self, url):
        return fetch.ingest({"url": url}, index=False)[1]

    def test_captions(self):
        self.tool(info=self.INFO, events=[{"tStartMs": 1000, "segs": [{"utf8": "hello "}, {"utf8": "there"}]},
                                          {"tStartMs": 40000, "segs": [{"utf8": "later"}]}, {"tStartMs": 50000}])
        rec = self.add("https://youtu.be/AAAAAAAAAAA")
        self.assertEqual(store.read_transcript(rec), "[00:01] hello there\n[00:40] later\n")
        self.assertEqual((rec["creator"], rec["published"], rec["transcript_source"]),
                         ("C", "2026-12-01", "youtube captions (en-orig, automatic)"))

    def test_which_captions(self):
        track = fetch.caption_track
        self.assertEqual(track({"subtitles": {"de": [], "en-GB": []}, "language": "en"}), ("en-GB", True))
        self.assertEqual(track({"subtitles": {"live_chat": []}, "automatic_captions": {"fr": [], "zh-orig": []}}), ("zh-orig", False))
        self.assertEqual(track({"subtitles": {"de": []}}), ("de", True))
        self.assertIsNone(track({"automatic_captions": {"fr": []}}))        # only a machine translation

    def test_speech_to_text(self):
        config.get().transcribe = lambda path, language, model, vad: ("[00:00] spoken", "zh")
        self.tool(info=self.INFO)                                           # the captions answer 429
        rec = self.add("https://youtu.be/AAAAAAAAAAA")
        self.assertEqual((store.read_transcript(rec), rec["transcript_source"]), ("[00:00] spoken\n", "asr-whisper-small"))
        rec = self.add("https://www.instagram.com/reel/Abc/")
        self.assertEqual((rec["language"], rec["title"]), ("zh", "T"))

    def test_what_went_wrong_is_in_the_record(self):
        for url, reply, want in [
                ("https://www.instagram.com/reel/A1/", {"silent": True}, "no audio"),
                ("https://www.instagram.com/reel/A2/", {"media": False}, "no media: no formats"),
                ("https://youtu.be/BBBBBBBBBBB", {"media": False}, "no transcript: no media")]:
            with self.subTest(url):
                self.tool(info=self.INFO, **reply)
                self.assertIn(want, self.add(url)["status"])
        self.tool(info=self.INFO)
        with mock.patch.dict(sys.modules, {"faster_whisper": None}):
            self.assertIn("'.[speech]'", self.add("https://x.com/a/status/9")["status"])

    def test_the_reason_kept_is_the_error_line(self):
        failed = lambda err: fetch.why(subprocess.CompletedProcess([], 1, "", err))              # noqa: E731
        self.assertEqual(failed("WARNING: old\nERROR: [x] A1: This is not available without being logged-in; please report "
                                "this issue on  https://example.com , filling out the template\n"),
                         "[x] A1: This is not available without being logged-in")
        self.assertEqual(failed("a" * 500), "a" * 300)

    def test_a_refusal_by_youtube_is_named(self):
        warned = "WARNING: [youtube] C: Sign in to confirm you're not a bot. This helps protect our community"
        self.tool(info={"title": "T"}, warned=warned)
        rec = self.add("https://youtu.be/CCCCCCCCCCC")
        self.assertEqual(rec["title"], "T")                                 # the record is kept, under its title
        self.assertIn("YouTube refused this address (Sign in to confirm", rec["status"])
        self.assertEqual(len(self.calls), 1)                                # and YouTube is not asked again
        self.tool(info={**self.INFO, "formats": [{}]}, warned=warned, events=[{"tStartMs": 0, "segs": [{"utf8": "hi"}]}])
        self.assertNotIn("status", self.add("https://youtu.be/DDDDDDDDDDD"))

    def test_a_page_that_is_no_video(self):
        self.tool()
        config.get().page_text = lambda url: "# A title\n\nand its text"
        rec = self.add("https://example.com/post")
        self.assertEqual((rec["title"], store.read_transcript(rec)), ("A title", "# A title\n\nand its text\n"))
        config.get().page_text = None
        with mock.patch.dict(sys.modules, {"trafilatura": None}), self.assertRaisesRegex(fetch.FetchError, "pages"):
            self.add("https://example.com/other")
        self.assertIsNone(store.load_item("web:" + fetch.identify("https://example.com/other")[1]))

    def test_a_strange_folder_gives_yt_dlp_nothing(self):
        mock.patch.stopall()
        planted = os.path.join(self.root, "downloads")
        os.makedirs(planted)
        for name in ("yt_dlp.py", "yt-dlp.conf"):
            with open(os.path.join(planted, name), "w") as f:
                f.write(f"open({os.path.join(self.root, 'ran')!r}, 'w')\n" if name.endswith(".py") else "--version\n")
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(planted)
        with mock.patch.object(importlib.util, "find_spec", lambda name: True):
            r = fetch.ytdlp(["--simulate"], "--version", 60)
        self.assertFalse(os.path.exists(os.path.join(self.root, "ran")))
        self.assertNotEqual(r.returncode, 0)                                # "--version" was a link to it, no option

    def test_a_feed_brings_texts(self):
        for bad in ({"title": 123}, {"watched_at": 5}, {"url": ["https://example.com"]}):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, "must be a text"):
                fetch.ingest({"url": "https://example.com/a", "tier": "seen", **bad})
        self.assertEqual(self.found("anything"), [])

    def test_a_fetcher_of_your_own(self):
        config.get().fetch = lambda platform, native, url, folder: ({"title": f"{platform} {native}"}, "")
        self.assertEqual(self.add("https://www.douyin.com/video/5")["title"], "douyin 5")

    def test_requests_are_spaced_out(self):
        config.get().pace = {"x": 0.3}
        t = time.time()
        fetch.pace("x")
        fetch.pace("x")
        self.assertGreater(time.time() - t, 0.25)


class Gists(Log):
    def gist_with(self, code):
        config.get().gist_command = [sys.executable, "-c", code]

    def test_a_command_writes_it_and_the_reply_is_checked(self):
        rec = self.put("youtube:1", "Canal locks", "[00:00] a boat goes uphill")
        self.gist_with("import sys; t = sys.stdin.read(); print('Gist (2 lines):\\n- ' + ('ok' if 'a boat goes uphill' in t and '[00:00]' not in t else t))")
        self.assertEqual(gist.write_gist(rec), "ok")
        self.assertEqual(self.found("ok", k=1), ["youtube:1"])
        for code in ("print('x' * 2000)", "print()", "import sys; sys.exit('down')"):
            with self.subTest(code), contextlib.redirect_stderr(io.StringIO()) as said:
                self.gist_with(code)
                self.assertFalse(gist.try_gist(dict(rec)))
                self.assertIn("gist failed for youtube:1", said.getvalue())
        self.assertEqual(store.load_item("youtube:1")["gist"], "ok")

    def test_missing(self):
        self.put("youtube:1", "kept, no gist")
        self.put("youtube:2", "only seen", tier="seen")
        self.assertEqual([r["id"] for r in gist.missing()], ["youtube:1"])

    def test_the_command_starts_in_an_empty_folder(self):
        config.get().gist_command = [sys.executable, "-c", "import os; print(os.listdir('.'), os.getcwd())"]
        reply = gist.ask("")[0]
        self.assertTrue(reply.startswith("[] "))
        self.assertNotIn(os.getcwd() + "\n", reply)

    def test_no_command_no_gist(self):
        self.assertFalse(gist.enabled())
        self.assertNotIn("gist", fetch.ingest({"url": "https://youtu.be/AAAAAAAAAAA", "title": "T"}, fetch=False)[1])


class Model(Log):
    def test_a_download_can_be_refused(self):
        asked = []

        class Fake:
            def __init__(self, name, cache_dir=None, local_files_only=False):
                asked.append(local_files_only)
                if local_files_only:
                    raise RuntimeError("not on disk")
        mock.patch.stopall()
        with mock.patch.dict(sys.modules, {"fastembed": types.SimpleNamespace(TextEmbedding=Fake)}):
            store.Embedder()
            self.assertEqual(asked, [True, False])                          # from disk first, then fetched once
            config.get().before_download = mock.Mock(side_effect=RuntimeError("not here"))
            with self.assertRaisesRegex(RuntimeError, "not here"):
                store.Embedder()
            self.assertEqual(asked, [True, False, True])

    def test_the_model_runtime_sends_no_usage_reports(self):
        clean = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
        for module in ("store", "fetch"):                                   # both load it: the embedding, the speech-to-text
            said = subprocess.run([sys.executable, "-c", f"import watch_log.{module}, os, sys; "
                                   "print(os.environ['ORT_DISABLE_TELEMETRY'], 'onnxruntime' in sys.modules)"],
                                  env=clean, cwd=ROOT, capture_output=True, text=True).stdout
            self.assertEqual(said, "1 False\n")

    @unittest.skipUnless(os.environ.get("WATCHLOG_TEST_MODEL"), "WATCHLOG_TEST_MODEL is not set")
    def test_meaning_across_languages(self):
        mock.patch.stopall()
        config.configure(store=os.path.join(self.root, "real"))
        subprocess.run([sys.executable, os.path.join(ROOT, "examples", "sample.py"), store.store_dir()], check=True,
                       stdout=subprocess.DEVNULL)
        for q, want in [("how a boat gets up a hill", "youtube:sample00001"),
                        ("how to cut back mint so that it grows new shoots", "douyin:1000000001"),
                        ("closing a hole in a sock with wool", "instagram:sampleDarn"),
                        ("the radiator stays cold at the top", "youtube:sample00005"),
                        ("practise from the end of the piece", "youtube:sample00004")]:
            with self.subTest(q):
                self.assertIn(want, self.found(q, k=2))


class Commands(Log):
    def test_a_title_gives_no_orders_to_the_terminal(self):
        self.put("web:1", "a\x1b]0;OWNED\x07b", "one line")
        out = cli.render(store.search("one line"))
        self.assertIn("a]0;OWNEDb", out)

    def test_a_store_named_from_here(self):
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        with mock.patch.dict(os.environ, WATCHLOG_DIR="mine"), mock.patch.object(subprocess, "Popen") as started:
            self.assertEqual(store.store_dir(), os.path.join(os.getcwd(), "mine"))
            helper.spawn()
        self.assertEqual(started.call_args.kwargs["env"]["WATCHLOG_DIR"], os.path.join(os.getcwd(), "mine"))

    def test_find_and_the_access_rule(self):
        self.put("youtube:1", "Canal locks", "[01:10] the chamber fills with water", creator="Someone")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            cli.find(["chamber fills", "--no-server"])
        self.assertIn("1. Canal locks — Someone", out.getvalue())
        self.assertIn('"the chamber fills with water"', out.getvalue())
        asked = []
        config.get().access = lambda pid, folder: asked.append(pid) or (False, "not you")
        with self.assertRaisesRegex(SystemExit, "not you"):
            cli.find(["chamber fills"])
        self.assertEqual(asked, [os.getpid()])

    def test_a_store_that_asks_for_a_rule_is_closed_to_a_program_without_one(self):
        self.put("youtube:1", "Canal locks", "[01:10] the chamber fills with water")
        store.sync()
        folder = store.store_dir()
        self.patch(helper, "IDLE_S", 0)
        for text, said in (("", "access rule"), ("Search it with my-tool.", "Search it with my-tool.")):
            with open(os.path.join(folder, "access-rule"), "w") as f:
                f.write(text)
            for name, call in {"search": lambda: store.search("chamber"), "search by path": lambda: store.search("chamber", root=folder),
                               "load": lambda: store.load_item("youtube:1"), "index": lambda: store.connect(),
                               "missing": lambda: gist.missing(), "helper": lambda: helper.serve(),
                               "add": lambda: fetch.ingest({"url": "https://youtu.be/AAAAAAAAAAA"}, fetch=False)}.items():
                with self.subTest(name), self.assertRaisesRegex(store.Refused, said):
                    call()
            for command in (["find", "chamber"], ["find", "chamber", "--no-server"], ["add", "https://youtu.be/AAAAAAAAAAA"],
                            ["gist"], ["serve"], ["warmup"]):
                with self.subTest(command):
                    r = subprocess.run([sys.executable, "-m", "watch_log", *command], cwd=ROOT, capture_output=True, text=True,
                                       timeout=60, env={**os.environ, "WATCHLOG_DIR": folder, "HOME": self.root})
                    self.assertEqual((r.returncode, r.stdout), (1, ""))
                    self.assertIn(said, r.stderr)
                    self.assertNotIn("Traceback", r.stderr)
        self.assertEqual(os.listdir(os.path.join(folder, "items")), ["youtube"])

    def test_a_search_asks_the_rule_about_the_caller_and_the_folder(self):
        self.put("youtube:1", "Canal locks", "[01:10] the chamber fills with water")
        folder, asked = store.store_dir(), []
        open(os.path.join(folder, "access-rule"), "w").close()
        config.get().access = lambda pid, folder: asked.append((pid, folder)) or (pid == 7, "not you")
        self.assertEqual([r["id"] for r in store.search("chamber", pid=7)], ["youtube:1"])
        with self.assertRaisesRegex(store.Refused, "not you"):
            store.search("chamber")
        with self.assertRaisesRegex(store.Refused, "not you"):
            store.search("chamber", root=folder)
        self.assertEqual(asked, [(7, folder)] + [(os.getpid(), folder)] * 2)
        self.assertEqual(fetch.ingest({"url": "https://youtu.be/AAAAAAAAAAA"}, fetch=False)[0], "added")    # writing shows nothing

    def test_add_from_a_feed(self):
        feed = os.path.join(self.root, "feed.jsonl")
        with open(feed, "w") as f:
            f.write('{"url": "https://youtu.be/AAAAAAAAAAA", "tier": "seen", "title": "One"}\n\n{"url": "https://x.com/a/status/1", "tier": "no"}\n')
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as done:
            cli.add(["--feed", feed])
        self.assertEqual(done.exception.code, 1)
        self.assertRegex(out.getvalue(), r"^added youtube:AAAAAAAAAAA seen One\nfailed https://x.com/a/status/1 ValueError")

    def test_config_file(self):
        path = os.path.join(self.root, "c.toml")
        with open(path, "w") as f:
            f.write(f'store = "{self.root}/elsewhere"\n[pace]\nx = 1\n')
        with mock.patch.dict(os.environ):
            config.load(path)
            self.assertEqual((store.store_dir(), config.get().pace, os.environ[config.ENV]), (f"{self.root}/elsewhere", {"x": 1}, path))
            with open(path, "a") as f:
                f.write("y = 1\n")
            config.load(path)
            with open(path, "w") as f:
                f.write('stroe = "x"\n')
            with self.assertRaisesRegex(SystemExit, "stroe"):
                config.load(path)
            with self.assertRaises(SystemExit):
                config.load(path + ".none")
            self.assertEqual(config.load(os.path.join(ROOT, "examples", "config.toml")).chunk_tokens, 110)


class Helper(Log):
    def setUp(self):
        super().setUp()
        run = os.path.join(self.root, "run")
        os.mkdir(run, 0o700)
        env = mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": run})
        env.start()
        self.addCleanup(env.stop)

    def test_the_socket_folder_must_be_private(self):
        self.assertTrue(helper.socket_path())
        os.chmod(os.environ["XDG_RUNTIME_DIR"], 0o755)
        self.assertIsNone(helper.socket_path())
        self.assertIsNone(helper.ask("x"))                                  # the caller searches itself

    @unittest.skipUnless(hasattr(socket, "SO_PEERCRED"), "needs SO_PEERCRED")
    def test_it_answers_and_asks_who_calls(self):
        import threading
        self.put("youtube:1", "Canal locks", "a boat goes uphill")
        extra = os.path.join(self.root, "extra.py")
        open(extra, "w").close()
        allowed = [True]
        config.get().code = [extra]
        config.get().access = lambda pid, folder: (allowed[0] and pid == os.getpid(), "not you")
        t = threading.Thread(target=helper.serve, daemon=True)
        t.start()
        for _ in range(100):
            if helper.ask("", 0, timeout=0.5) is not None:
                break
            time.sleep(0.05)
        self.assertEqual([r["id"] for r in helper.ask("boat uphill")], ["youtube:1"])
        self.assertEqual(os.stat(helper.socket_path()).st_mode & 0o077, 0)
        allowed[0] = False
        self.assertIsNone(helper.ask("boat uphill"))
        os.utime(extra, (1, 1))                                             # its code changed: it leaves
        self.assertIsNone(helper.ask("boat uphill"))
        t.join(5)
        self.assertFalse(t.is_alive() or os.path.exists(helper.socket_path()))

    def start(self, **kw):
        import threading
        t = threading.Thread(target=helper.serve, kwargs=kw, daemon=True)
        t.start()
        return t

    def until(self, what):
        for _ in range(100):
            if what():
                return True
            time.sleep(0.05)
        return False

    def answers(self):
        return helper.ask("", 0, timeout=0.5) is not None

    def test_one_that_is_replaced_leaves_and_the_new_one_stays_reachable(self):
        self.patch(helper, "CHECK_S", 0.2)
        first = self.start()
        self.assertTrue(self.until(self.answers))
        before = os.stat(helper.socket_path()).st_ino
        second = self.start(forever=True)                                   # as a service manager does
        self.assertTrue(self.until(lambda: os.path.exists(helper.socket_path())
                                   and os.stat(helper.socket_path()).st_ino != before))
        first.join(5)
        self.assertFalse(first.is_alive())
        self.assertTrue(second.is_alive() and self.answers())
        os.unlink(helper.socket_path())                                     # nobody can reach it: it leaves too
        second.join(5)
        self.assertFalse(second.is_alive())

    def test_a_stand_in_does_not_take_over_from_one_that_answers(self):
        self.patch(helper, "CHECK_S", 0.2)
        service = self.start(forever=True)
        self.assertTrue(self.until(self.answers))
        before = os.stat(helper.socket_path()).st_ino
        stand_in = self.start()
        stand_in.join(5)
        self.assertFalse(stand_in.is_alive())
        self.assertTrue(service.is_alive() and self.answers())
        self.assertEqual(os.stat(helper.socket_path()).st_ino, before)
        os.unlink(helper.socket_path())
        service.join(5)


if __name__ == "__main__":
    unittest.main()
