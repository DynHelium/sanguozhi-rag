"""Local, per-turn SQLite journal."""
from __future__ import annotations

import argparse
import contextvars
import functools
import hashlib
import json
import os
import re
import sqlite3
import stat
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

DEFAULT = Path.home() / ".sanguozhi-rag" / "trajectory.sqlite3"
_current = contextvars.ContextVar("sgz_turn", default=None)
_lock = threading.Lock()
_secret = re.compile(r"(?i)^(authorization|api[_-]?key|access_token|cookie|extra_headers|headers|password|secret)$")
_token = re.compile(r"(?i)(?:sk-(?:or-)?[a-z0-9_-]{12,}|bearer\s+[^\s\"']+)")


def _clean(obj):
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump(mode="json")
    if isinstance(obj, SimpleNamespace):
        obj = vars(obj)
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items() if not _secret.match(str(k))}
    if isinstance(obj, (list, tuple)):
        return [_clean(x) for x in obj]
    if isinstance(obj, str):
        return _token.sub("[redacted]", obj)
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    return f"<{type(obj).__name__}>"


@functools.lru_cache(maxsize=1)
def version():
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                         stderr=subprocess.DEVNULL, timeout=3).decode().strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    files = sorted(f for d in ("app", "rag", "eval") for f in (root / d).glob("*.py"))
    digest = hashlib.sha256()
    for f in files:
        digest.update(str(f.relative_to(root)).encode() + b"\0" + f.read_bytes())
    return {"commit": commit, "python_sha256": digest.hexdigest()}


def path():
    value = os.getenv("RAG_TRAJECTORY", "").strip()
    if value.lower() in ("", "0", "off", "false", "no"):
        return None
    return DEFAULT if value.lower() in ("1", "on", "true", "yes") else Path(value).expanduser()


def local_default():
    file = path()
    if file:
        try:
            with _lock:
                _open(file).close()
            print(f"Local trajectory: {file}", file=sys.stderr)
        except Exception as exc:
            print(f"trajectory unavailable ({type(exc).__name__})", file=sys.stderr)


def _open(file):
    file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == "nt":
        # Windows files inherit the directory ACL. Use a private directory for
        # custom paths. POSIX mode bits do not describe effective access here.
        try:
            file.touch(exist_ok=False)
        except FileExistsError:
            pass
        info = file.lstat()
        if (info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
            raise PermissionError("trajectory must be a regular file without additional links")
    else:
        fd = os.open(file, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            info = os.fstat(fd)
            if info.st_mode & 0o077 or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise PermissionError("trajectory file must be private")
        finally:
            os.close(fd)
    conn = sqlite3.connect(file, timeout=5, isolation_level=None)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("""CREATE TABLE IF NOT EXISTS events(
            turn TEXT NOT NULL, seq INTEGER NOT NULL, ts REAL NOT NULL,
            kind TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(turn,seq))""")
        conn.execute("CREATE INDEX IF NOT EXISTS by_time ON events(kind,ts)")
        return conn
    except Exception:
        conn.close()
        raise


def event(kind, **data):
    state = _current.get()
    if state is None:
        return
    try:
        payload = json.dumps(_clean(data), ensure_ascii=False, separators=(",", ":"))
        state.conn.execute("INSERT INTO events VALUES (?,?,?,?,?)",
                           (state.id, state.seq, time.time(), kind, payload))
        state.seq += 1
    except Exception as exc:
        state.incomplete = True
        print(f"trajectory: {kind} write failed ({type(exc).__name__})", file=sys.stderr)


@contextmanager
def turn(source, **meta):
    file = path()
    if _current.get() is not None or file is None:
        yield
        return
    try:
        info = version()
        with _lock:
            db = _open(file)
    except Exception as exc:
        print(f"trajectory unavailable ({type(exc).__name__})", file=sys.stderr)
        yield
        return
    state = SimpleNamespace(id=uuid.uuid4().hex, seq=0, conn=db, incomplete=False, status="ok")
    token = _current.set(state)
    start = time.monotonic()
    try:
        event("start", source=source, pid=os.getpid(), **info, **meta)
        yield
    except BaseException as exc:
        state.status = "cancelled" if type(exc).__name__ == "Cancelled" else "error"
        event("exception", error=type(exc).__name__)
        raise
    finally:
        event("end", status=state.status, incomplete=state.incomplete, seconds=time.monotonic()-start)
        _current.reset(token)
        db.close()


def cancelled():
    state = _current.get()
    if state:
        state.status = "cancelled"


def session(sid):
    return hashlib.sha256(sid.encode()).hexdigest()[:24]


def agent_turn(fn):
    @functools.wraps(fn)
    def wrapped(question, lib, *args, **kwargs):
        with turn("agent", question=question):
            event("agent", question=question, folded=bool(lib.documents))
            result = fn(question, lib, *args, **kwargs)
            if _current.get():
                event("answer", **{k: v for k, v in result.items() if k != "messages"})
                result["trajectory_id"] = _current.get().id
            return result
    return wrapped


def job(source):
    def decorate(fn):
        @functools.wraps(fn)
        def wrapped(job):
            model, q, out = job[:3]
            with turn(source, qid=q["id"], question=q["q"], model=model, run=Path(out).name):
                return fn(job)
        return wrapped
    return decorate


def evaluation(row):
    state = _current.get()
    if state:
        row["trajectory_id"] = state.id
        if row.get("error"):
            state.status = "error"
        event("evaluation", **{k: row.get(k) for k in
              ("qid", "reply", "retrieved", "usage", "trace_id", "span_id", "rounds")})


def invoke(kind, fn, messages, **kw):
    """Capture pre-mutation inputs, including custom/cached completions and real SDK attempts."""
    state = _current.get()
    if not state:
        return fn(messages=messages, **kw) if kind == "sdk" else fn(messages, **kw)
    start = time.monotonic()
    seq = state.seq
    event(kind + ".request", messages=messages, options=kw)
    try:
        result = fn(messages=messages, **kw) if kind == "sdk" else fn(messages, **kw)
    except BaseException as exc:
        event(kind + ".error", request=seq, error=type(exc).__name__,
              status=getattr(exc, "status_code", None), seconds=time.monotonic()-start)
        raise
    event(kind + ".response", request=seq, response=result, seconds=time.monotonic()-start)
    return result


def main():
    ap = argparse.ArgumentParser(description="查看本地轨迹，指定 turn 输出完整 JSONL")
    ap.add_argument("turn", nargs="?")
    ap.add_argument("--db", type=Path, default=path() or DEFAULT)
    args = ap.parse_args()
    db = sqlite3.connect(args.db.resolve().as_uri()+"?mode=ro", uri=True)
    if args.turn:
        rows = db.execute("SELECT * FROM events WHERE turn=? ORDER BY seq", (args.turn,))
        for tid, seq, ts, kind, payload in rows:
            print(json.dumps(dict(turn=tid, seq=seq, ts=ts, kind=kind,
                                  payload=json.loads(payload)), ensure_ascii=False))
    else:
        for tid, ts, data, status in db.execute("""
              SELECT a.turn,datetime(a.ts,'unixepoch','localtime'),a.payload,b.payload
              FROM events a LEFT JOIN events b ON a.turn=b.turn AND b.kind='end'
              WHERE a.kind='start' ORDER BY a.ts DESC LIMIT 30"""):
            meta = json.loads(data)
            print(tid, ts, meta["source"], meta.get("qid", ""), json.loads(status or '{}').get("status","unfinished"))
    db.close()


if __name__ == "__main__":
    main()
