"""neurovault: Hermes plugin front door to the neurovault cabinet engine.

One tool, `neurovault_search`: word+meaning search (daemon over a unix socket,
~0.1 s fast / ~1 s with the cross-encoder) over a folder of plain Markdown.
If the daemon is unreachable the tool falls back to built-in word-only FTS5 and
says so ("degraded: word-only"); daemon errors are returned as errors, never
hidden behind a weaker search. No LLM and no network at query time; $0.
"""
from __future__ import annotations

import errno
import json
import logging
import re
import socket
import sqlite3
from typing import Any

log = logging.getLogger(__name__)
_state: dict[str, Any] = {"get": None}


class Unreachable(Exception):
    """The daemon is not there: a degraded word-only answer is honest."""


class DaemonError(Exception):
    """The daemon answered badly or too slowly: report it instead of degrading."""


SEARCH_SCHEMA: dict[str, Any] = {
    "name": "neurovault_search",
    "description": (
        "Search the user's long-term memory vault by meaning AND keywords: plain-Markdown notes "
        "(decisions, runbooks, past chats, wiki) indexed locally, plus optional short fact notes "
        "written by a note-writer backend (e.g. Hindsight) mirrored in hourly. Use for questions "
        "about past work — what was decided, how something works, exact ids/versions/paths — phrased "
        "the way a human would ask. depth='fast' (default) usually answers in ~0.1-0.3 s; depth='deep' adds a "
        "cross-encoder rerank (~1-3 s, often a little more accurate). Returns excerpts with note "
        "paths; open a note with read_file for full detail. Local only; no LLM involved."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The question or keywords to search for."},
            "limit": {"type": "integer", "description": "Max excerpts to return (1-20, default 5)."},
            "chars": {"type": "integer", "description": "Excerpt length in characters (80-4000, default 500)."},
            "depth": {"type": "string", "enum": ["fast", "deep"],
                      "description": "fast (default, ~0.1-0.3 s) or deep (rerank, ~1-3 s)."},
            "collection": {"type": "string", "description": "Which cabinet collection (default: configured one, usually 'main')."},
        },
        "required": ["query"],
    },
}


def _cfg() -> dict:
    get = _state.get("get")
    try:
        return dict(get() or {}) if callable(get) else {}
    except Exception:  # noqa: BLE001
        return {}


def _socket_request(sock_path: str, payload: dict, timeout: float = 10.0) -> str:
    """One newline-JSON request. Raises Unreachable (daemon absent) or DaemonError (daemon misbehaving)."""
    cl = socket.socket(socket.AF_UNIX)
    cl.settimeout(timeout)
    try:
        try:
            cl.connect(sock_path)
        except OSError as e:
            if e.errno in (errno.ENOENT, errno.ECONNREFUSED):
                raise Unreachable(f"{sock_path}: {e.strerror or e}") from e
            raise DaemonError(f"cannot connect to {sock_path}: {e}") from e
        try:
            cl.sendall((json.dumps(payload) + "\n").encode())
            buf = b""
            while (d := cl.recv(65536)):
                buf += d
        except socket.timeout as e:
            raise DaemonError(f"daemon did not answer within {timeout}s") from e
        except OSError as e:
            raise DaemonError(f"daemon connection lost: {e}") from e
    finally:
        cl.close()
    text = buf.decode(errors="replace").strip()
    if text.startswith("ERR "):
        raise DaemonError(text[4:].strip() or "daemon returned an empty error")
    if not text:
        raise DaemonError("daemon returned an empty reply")
    return text


def _socket_search(sock_path: str, q: str, k: int, coll: str, chars: int = 500, rerank: bool = False) -> str:
    return _socket_request(sock_path, {"q": q, "k": k, "alts": [], "coll": coll, "chars": chars, "rerank": rerank})


def _fts_fallback(db_path: str, q: str, k: int, chars: int = 400) -> str:
    terms = [t for t in re.findall(r"[\w][\w.\-]*", q.lower()) if len(t) > 1][:12]
    if not terms:
        return "No results."
    match = " OR ".join(f'"{t}"' for t in terms)
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10)
    try:
        rows = con.execute(
            "SELECT c.path, substr(c.text,1,?) FROM fts f JOIN chunks c ON c.id=f.rowid "
            "WHERE fts MATCH ? ORDER BY bm25(fts) LIMIT ?",
            (chars, match, k),
        ).fetchall()
    finally:
        con.close()
    if not rows:
        return "No results."
    return "\n\n".join(f"### {p}\n{t}" for p, t in rows)


def handle_search(args: Any, **_: Any) -> str:
    a = args if isinstance(args, dict) else {}
    if isinstance(args, str):
        try:
            a = json.loads(args) or {}
        except ValueError:
            a = {"query": args}
    q = str(a.get("query") or "").strip()
    if not q:
        return json.dumps({"error": "query is required"})
    cfg = _cfg()
    try:
        limit = max(1, min(int(a.get("limit") or cfg.get("top_k") or 5), 20))
        chars = max(80, min(int(a.get("chars") or 500), 4000))
    except (TypeError, ValueError):
        return json.dumps({"error": "limit and chars must be integers"})
    depth = str(a.get("depth") or "fast").lower()
    if depth not in ("fast", "deep"):
        return json.dumps({"error": f"depth must be 'fast' or 'deep' (got {depth!r})"})
    coll = str(a.get("collection") or cfg.get("collection") or "")  # empty = let the daemon pick its default
    sock_path = str(cfg.get("socket") or "")
    db_path = str(cfg.get("db") or "")
    note = ""
    if sock_path:
        try:
            return _socket_search(sock_path, q, limit, coll, chars, depth == "deep")
        except DaemonError as e:
            log.warning("neurovault daemon error: %s", e)
            return json.dumps({"error": f"daemon error: {e}"})
        except Unreachable as e:
            log.warning("neurovault daemon unreachable (%s), word-only fallback", e)
            note = f"degraded: word-only (daemon unreachable: {e})\n"
    else:
        note = "degraded: word-only (no daemon configured)\n"
    if not db_path:
        return json.dumps({"error": "neurovault not configured: set socket and/or db in plugin config"})
    try:
        return note + _fts_fallback(db_path, q, limit, chars)
    except sqlite3.Error as e:
        log.warning("neurovault_search word-only fallback failed: %s", e)
        return json.dumps({"error": f"neurovault_search failed: {e}"})


def register(ctx: Any) -> None:
    _state["get"] = getattr(ctx, "get_config", None)
    ctx.register_tool(name="neurovault_search", toolset="neurovault", schema=SEARCH_SCHEMA,
                      handler=handle_search, description=SEARCH_SCHEMA["description"], emoji="🗄️")
