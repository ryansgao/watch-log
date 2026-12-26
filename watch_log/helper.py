"""helper.py: a background process that keeps the embedding model loaded, so a search answers in milliseconds.

Loading the model costs seconds, the search itself milliseconds. A search that finds no helper does the work itself and
then starts one, which leaves after IDLE_S without a query. `watch-log serve --forever` keeps one up (about 650 MB of
memory), for a service manager to run. It listens on a unix socket that only its own user can open, never on a network
port, and leaves when the code or its configuration changes on disk, so old code never answers. One helper stays: one
that a search started leaves when another already answers, and one whose socket another has taken over leaves without
touching it. Whatever goes wrong here, the search still works, only slower.
"""
import glob
import hashlib
import json
import os
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time

from . import config, store

PACKAGE = os.path.dirname(os.path.abspath(__file__))
IDLE_S = 1800
CHECK_S = 60          # how often a waiting helper looks whether it should leave


def socket_path():
    """One socket per store, model and copy of the code: a helper never answers for another. None when there is no
    folder that is this user's alone."""
    folder = os.environ.get("XDG_RUNTIME_DIR") or os.path.join(tempfile.gettempdir(), f"watch-log-{os.getuid()}")
    os.makedirs(folder, mode=0o700, exist_ok=True)
    st = os.lstat(folder)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        return None
    cfg = config.get()
    key = "\0".join([PACKAGE, *cfg.code, store.store_dir(), cfg.model, store.chunker(), str(cfg.word_weight)])
    return os.path.join(folder, f"watch-log-{hashlib.sha1(key.encode()).hexdigest()[:10]}.sock")


def _code_stamp():
    out = []
    for f in sorted(glob.glob(os.path.join(PACKAGE, "*.py"))) + list(config.get().code) + [os.environ.get(config.ENV) or ""]:
        try:
            out.append((f, os.stat(f).st_mtime_ns))
        except OSError:
            out.append((f, None))
    return out


def _line(conn):
    buf = b""
    while not buf.endswith(b"\n"):
        part = conn.recv(65536)
        if not part:
            break
        buf += part
    return buf


def ask(q, k=5, tiers=None, timeout=5.0):
    """-> results, or None when no helper answers (the caller then searches itself)."""
    try:
        path = socket_path()
        if not path or not os.path.exists(path):
            return None
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(path)
            s.sendall(json.dumps({"q": q, "k": k, "tiers": tiers}).encode() + b"\n")
            reply = json.loads(_line(s))
        return reply.get("results") if reply.get("ok") else None
    except Exception:  # noqa: BLE001
        return None


def spawn():
    """Start the helper detached, if none is running. Never raises."""
    try:
        own = config.get().helper_command
        cmd = own() if own else [sys.executable, "-m", __package__, "serve"]
        if cmd and ask("", 0, timeout=0.5) is None:
            env = dict(os.environ)
            if env.get("WATCHLOG_DIR"):             # as seen from here: the helper starts in another folder
                env["WATCHLOG_DIR"] = store.store_dir()
            subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True, cwd=os.path.dirname(PACKAGE))
    except Exception:  # noqa: BLE001
        pass


def peer_pid(conn):
    """The process at the other end of the socket: its id comes from the kernel, it is no claim. None when nobody asks."""
    if not config.get().access:
        return None
    size = struct.calcsize("3i")
    return struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, size))[0]


def serve(forever=False):
    path = socket_path()
    if not path:
        raise SystemExit("watch-log: the folder for the socket is not private to this user")
    started = _code_stamp()
    emb = store.Embedder()
    db = store.connect()
    if not forever and ask("", 0, timeout=0.5) is not None:
        return
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    old = os.umask(0o077)
    srv.bind(path)
    os.umask(old)
    bound = os.lstat(path)
    srv.listen(8)
    srv.settimeout(CHECK_S)
    last = time.time()

    def reachable():
        """The socket at the path is still this helper's, not gone and not another's."""
        try:
            return os.path.samestat(bound, os.lstat(path))
        except OSError:
            return False

    def send(conn, **reply):
        conn.sendall(json.dumps(reply, ensure_ascii=False).encode() + b"\n")

    try:
        while forever or time.time() - last < IDLE_S:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                if _code_stamp() != started or not reachable():
                    break
                continue
            last = time.time()
            with conn:
                try:
                    conn.settimeout(10)
                    buf = _line(conn)
                    if _code_stamp() != started:
                        send(conn, ok=False, why="code changed")
                        break
                    req = json.loads(buf)
                    if not req.get("k"):            # "are you there?": answers nothing, so it is not checked
                        send(conn, ok=True, results=[])
                        continue
                    res = store.search(req["q"], k=req["k"], emb=emb, db=db, tiers=req.get("tiers"), pid=peer_pid(conn))
                    emb._tok = None     # the counting tokenizer, built only when a search had to index, is 270 MB
                    send(conn, ok=True, results=res)
                except store.Refused as x:
                    send(conn, ok=False, refused=str(x))
                except Exception as x:  # noqa: BLE001
                    try:
                        send(conn, ok=False, why=repr(x)[:300])
                    except OSError:
                        pass                        # the caller left
    finally:
        if reachable():
            os.unlink(path)
        srv.close()
