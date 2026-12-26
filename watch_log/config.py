"""config.py: the one place for everything that depends on whose watch log this is.

A TOML file (`watch-log --config PATH`, $WATCHLOG_CONFIG, else ~/.config/watch-log/config.toml when it exists) sets the
first block of `Config`. A Python program that imports this package calls `configure()` instead and can also pass the
functions of the second block, to fetch, transcribe or summarise with tools of its own.
"""
import os
import tomllib
from dataclasses import dataclass, field

DEFAULT_CONFIG = os.path.join("~", ".config", "watch-log", "config.toml")
ENV = "WATCHLOG_CONFIG"


@dataclass
class Config:
    # --- the TOML keys
    store: object = os.path.join("~", ".local", "share", "watch-log")   # $WATCHLOG_DIR overrides it
    models: object = os.path.join("~", ".cache", "watch-log", "models")     # where the embedding model is kept
    model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    chunk_tokens: int = 110             # text per chunk; the title is added on top (this model reads 128 tokens)
    word_weight: float = 0.5            # weight of the word list against the meaning list when the two are fused
    gist_command: list = field(default_factory=list)    # reads a prompt on stdin, prints 2-3 lines; [] = no gists
    pace: dict = field(default_factory=dict)            # seconds between two requests to one platform, by name

    # --- for a program that imports this package. `store` and `models` may then be functions without arguments.
    fetch: object = None                # (platform, id, url, folder) -> (fields, transcript), instead of fetch.FETCHERS
    captions: object = None             # (url, id, folder) -> (transcript, its source); raises fetch.FetchError
    transcribe: object = None           # (media file, language=, model=, vad=) -> (transcript, language)
    page_text: object = None            # (url) -> the text of a page
    gist: object = None                 # (prompt) -> (reply, name of the model), instead of gist_command
    access: object = None               # (process id, store folder) -> (may it search?, why not); None = every process
                                        # may, except in a store with an `access-rule` file (store.check_open)
    prepare: object = None              # () called before the embedding library is needed
    before_download: object = None      # () called before the model is fetched; raise to refuse
    helper_command: object = None       # () -> the command that starts the warm helper, None = do not start one
    code: list = field(default_factory=list)    # more source files whose change stops a running helper


TOML_KEYS = ("store", "models", "model", "chunk_tokens", "word_weight", "gist_command", "pace")
_current = None


def configure(**values):
    """Replace the configuration. An unknown name raises."""
    global _current
    _current = Config(**values)
    return _current


def load(path=None):
    """Read a TOML file. An unknown key raises: a misspelt `store` must not send somebody's records elsewhere."""
    path = os.path.abspath(os.path.expanduser(path or os.environ.get(ENV) or DEFAULT_CONFIG))
    if not os.path.exists(path):
        if path != os.path.abspath(os.path.expanduser(DEFAULT_CONFIG)):
            raise SystemExit(f"watch-log: no such config file: {path}")
        return configure()
    with open(path, "rb") as f:
        data = tomllib.load(f)
    unknown = set(data) - set(TOML_KEYS)
    if unknown:
        raise SystemExit(f"watch-log: {path}: unknown key(s): {', '.join(sorted(unknown))}")
    os.environ[ENV] = path              # the helper this process may start reads the same file
    return configure(**data)


def get():
    return _current or load()


def folder(value):
    return os.path.abspath(os.path.expanduser(value() if callable(value) else value))
