Built for my own use, provided as-is; issues welcome, pull requests not accepted.

# watch-log

[![Project Status: WIP – Initial development is in progress, but there has not yet been a stable, usable release suitable for the public.](https://www.repostatus.org/badges/latest/wip.svg)](https://www.repostatus.org/#wip)

Find a video you watched from a fragment of what it said, in any language.

```
$ watch-log find "closing a hole in a sock with wool"
1. Mend it, don't bin it — @needle.example  (instagram, kept, logged 2026-10-11)
   "Lay threads one way across the hole, then weave the wool over and under them until it is closed."
   https://example.com/instagram/sampleDarn
```

You half remember a talk, a reel or a clip: not its title, not where you saw it, only something it said. Platform
search looks at titles, and your history is a list of a thousand of them. This keeps a transcript of each video you
tell it about and searches those, by words and by meaning at once. A YouTube result links to the moment.

- **Local.** One folder of JSON and text files, one SQLite index that can be rebuilt from them. No server, no account,
  no API key. No language model runs when you search. The one exception is yours to switch on: a gist command gets the
  title, the creator, the description and the start of the transcript, and sends them wherever it sends them.
- **Any language.** The words of Chinese and other text without spaces are searchable, and a query in one language can
  find a video in another (weaker, see below).
- **Small.** About 1,500 lines of Python. For a person or a coding agent at a command line; there is no web page.

## Install

Linux or macOS, Python 3.11+.

```sh
git clone https://github.com/ryansgao/watch-log.git && cd watch-log
python3 -m venv .venv && . .venv/bin/activate
pip install '.[speech,pages]'       # speech: transcripts of videos without captions; pages: the text of web pages
watch-log warmup                    # fetches the embedding model once, about 240 MB
```

`speech` also needs [ffmpeg](https://ffmpeg.org). The first video without captions fetches the speech model once, about 460 MB,
into `~/.cache/huggingface`.

To try it on ten made-up videos:

```sh
python3 examples/sample.py /tmp/sample-log
WATCHLOG_DIR=/tmp/sample-log watch-log find "how a boat gets up a hill"
```

## Use

```sh
watch-log add "https://www.youtube.com/watch?v=..."         # metadata, transcript, gist, index
watch-log add --tier key "https://..."                      # tiers: seen < kept < inspiration < key; they only go up
watch-log add --feed history.jsonl                          # many at once, from another program
watch-log find "the shadow moves by the same angle"
watch-log find "薄荷" -k 3 --json                           # for scripts and agents
watch-log find "..." --tier kept,inspiration,key
watch-log gist                                              # write the gists that are missing
watch-log serve --forever                                   # keep the model loaded (about 650 MB of memory)
```

The first search loads the model, which takes seconds, and leaves a helper running for 30 minutes; searches then take
a fraction of a second. The helper listens on a unix socket that only you can open.

**What `add` can fetch**

| Link | Transcript from | Tried |
|---|---|---|
| YouTube | captions, else speech-to-text. YouTube refuses some networks; the record then says so | yes |
| Instagram reels | speech-to-text. A muted reel keeps its caption | yes |
| Any other video site [yt-dlp](https://github.com/yt-dlp/yt-dlp) knows, X and Douyin among them | speech-to-text | little |
| Any other page | its text | little |

Requests to one site are spaced out (20 s for YouTube), so many links take a while. What could not be fetched is
written into the record as `status`; a link that gives nothing at all is printed as `failed` and leaves no record.

**The feed.** To import a watch history, turn it into lines like this one (the format in full is at the top of
[`watch_log/fetch.py`](watch_log/fetch.py)). At tier `seen` nothing is fetched (only a short link of Douyin is
asked where it leads), so thousands of lines are fine.

```json
{"url": "https://...", "tier": "seen", "route": "browser-history", "watched_at": "2026-12-03T09:12", "title": "...", "creator": "..."}
```

## Configure

Optional: `~/.config/watch-log/config.toml`, or `--config PATH` before the command. An unknown key is an error.
[`examples/config.toml`](examples/config.toml) shows every key.

| Key | Means |
|---|---|
| `store` | where the records live; `WATCHLOG_DIR` in the environment overrides it |
| `gist_command` | a command that reads a prompt and prints two or three lines about the video. It starts in an empty folder, so give a script its full path. Without a command there are no gists |
| `pace` | seconds between two requests to one site |
| `models`, `model`, `chunk_tokens`, `word_weight` | the embedding model and how the search is tuned |

A gist is what lets you recognise a video in a list weeks later. It also gives an English query a second way to a video
in another language. The command reads strangers' words: give it no tools.

A Python program can import `watch_log` and call `watch_log.config.configure()`. It can then bring its own fetchers,
speech-to-text and gist writer, and a rule for which processes may search. The functions meant for that:
`fetch.ingest`, `store.search`, `store.save_item`, `store.load_item`, `replace.replace`, `gist.write_gist`.

Such a rule (`Config.access`) belongs to your program. To make it hold for the store as well, put a file named `access-rule`
into the store's folder: the `watch-log` command, and any program that brings no rule, then refuses to open that store, and
prints the text of the file, for instance which program to use. It closes the ordinary ways in. It does not stop anyone
who may read the files from reading them.

## How well it finds things

Measured with 0.2.0 on a log of 216 real videos in several languages, 83 with a transcript and the rest with a title only.
A language model saw transcript passages of 47 of them, not the search, and wrote 82 fragments the way one remembers a
video. Two were left out because their idea was an example in its instructions; the other 80 were run once:

| The memory is | Right video first | In the first three |
|---|---|---|
| in the video's language | 38 of 40 | 40 of 40 |
| in another language | 29 of 40 | 34 of 40 |

- A person's own memories are likely vaguer than these. Read this as "usually in the first three", not as a percentage.
- The weak spot is memory in one language of a video in another. A gist helps most there. On the ten made-up videos in
  `examples/sample.py`, 9 English queries for the Chinese and German ones put the right video first 3 times without gists
  and 8 times with them (measured with 0.1.0, by someone who knew the videos: it shows the difference, not a rate).
- With 0.1.0, going from 37 videos to 3,277 records cost one of 12 fragments its place in the first three.
- `weak match` marks a low score in meaning. Off-topic queries nearly always get it; some right answers do too.
- The query is compared with every chunk, so the time grows with the log: about 0.25 s for 14,000 chunks.

## How it works

Transcripts are cut into chunks that fit what the embedding model reads (128 tokens; it silently ignores the rest).
Each chunk goes into an SQLite FTS5 trigram index and gets a vector from a small multilingual model. A search gives
each video the similarity of its best chunk in meaning, plus a share for the rare words it contains (BM25).
Edit a record by hand and the next search picks it up. [`watch_log/store.py`](watch_log/store.py) is the whole of it.

## Tests

```sh
python3 -m unittest discover -s tests -v                        # no network, no model, a second or two
WATCHLOG_TEST_MODEL=1 python3 -m unittest discover -s tests     # also with the real model
```

## Prior art

| Project | What it does | Where it differs |
|---|---|---|
| [vimmary](https://github.com/meltforce/vimmary) | summaries of YouTube videos and podcasts, keyword and semantic search over them, web page, MCP | a server with Postgres and API keys for embeddings and summaries; no Shorts, no reels |
| [youtube-intelligence](https://github.com/thedavidmurray/youtube-intelligence) | "semantic search for your YouTube watch history": you subscribe to channels, it summarises each new video | YouTube only, by channel and not by what you watched; a server, with an Anthropic key |
| [SearchTube](https://github.com/GhostPeony/clip-finder) | indexes channels, playlists or single videos, jumps to the clip | YouTube only; a web app with a server; needs a Gemini key |
| [Karakeep](https://github.com/karakeep-app/karakeep) | keeps bookmarks of everything, with full-text and semantic search, apps and an MCP server | far more complete; a server, and built around bookmarks, not around what a video said |
| [Sift](https://github.com/itstheraj/sift-search) | local search over your files, audio and video included | for files you have, not for links |

If you want a web page or a phone app, take one of those. This is for one folder, one command, several platforms and
languages, and nothing to keep running. Compared from their READMEs in December 2026.

## Licence

MIT, see [LICENSE](LICENSE).
