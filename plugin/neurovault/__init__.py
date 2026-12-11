"""neurovault: Hermes plugin front door to the neurovault cabinet engine.

One tool, `neurovault_search`: word+meaning search (daemon over a unix socket,
~0.1 s) over a folder of plain Markdown. If the daemon is down, falls back to
built-in word-only FTS5 over the same SQLite index — no model load, no crash.
No LLM and no network at query time; $0.
"""
from __future__ import annotations

import json
import logging
import re
import socket
import sqlite3
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)
_state: dict[str, Any] = {"get": None}

SEARCH_SCHEMA: dict[str, Any] = {
    "name": "neurovault_search",
    "description": (
        "Search the user's long-term memory vault by meaning AND keywords: plain-Markdown notes "
        "(decisions, runbooks, past chats, wiki) indexed locally, plus optional short fact notes "
        "written by a note-writer backend (e.g. Hindsight) mirrored in hourly. Use for questions "
        "about past work — what was decided, how something works, exact ids/versions/paths — phrased "
        "the way a human would ask. Returns excerpts with note paths; open a note with read_file for "
        "full detail. Local only; answers in ~0.1 s; no LLM involved."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The question or keywords to search for."},
            "limit": {"type": "integer", "description": "Max excerpts to return (1-20, default 5)."},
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


def _socket_search(sock_path: str, q: str, k: int, coll: str) -> str:
    cl = socket.socket(socket.AF_UNIX)
    cl.settimeout(10)
    cl.connect(sock_path)
    cl.sendall((json.dumps({"q": q, "k": k, "alts": [], "coll": coll}) + "\n").encode())
    buf = b""
    while (d := cl.recv(65536)):
        buf += d
    cl.close()
    text = buf.decode(errors="replace")
    if not text or text.startswith("ERR "):
        raise RuntimeError(text.strip() or "empty daemon reply")
    return text


def _fts_fallback(db_path: str, q: str, k: int) -> str:
    terms = [t for t in re.findall(r"[\w][\w.\-]*", q.lower()) if len(t) > 1][:12]
    if not terms:
        return "No results."
    match = " OR ".join(f'"{t}"' for t in terms)
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10)
    try:
        rows = con.execute(
            "SELECT c.path, substr(c.text,1,400) FROM fts f JOIN chunks c ON c.id=f.rowid "
            "WHERE fts MATCH ? ORDER BY bm25(fts) LIMIT ?",
            (match, k),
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
    limit = max(1, min(int(a.get("limit") or cfg.get("top_k") or 5), 20))
    coll = str(a.get("collection") or cfg.get("collection") or "main")
    sock_path = str(cfg.get("socket") or "")
    db_path = str(cfg.get("db") or "")
    try:
        if sock_path:
            try:
                return _socket_search(sock_path, q, limit, coll)
            except Exception as e:  # noqa: BLE001 - daemon down: word-only fallback
                log.warning("neurovault daemon unavailable (%s), FTS fallback", e)
        if db_path:
            return _fts_fallback(db_path, q, limit)
        return json.dumps({"error": "neurovault not configured: set socket and/or db in plugin config"})
    except Exception as e:  # noqa: BLE001 - a tool must answer, not raise
        log.warning("neurovault_search failed: %s", e)
        return json.dumps({"error": f"neurovault_search failed: {e}"})


def register(ctx: Any) -> None:
    _state["get"] = getattr(ctx, "get_config", None)
    ctx.register_tool(name="neurovault_search", toolset="neurovault", schema=SEARCH_SCHEMA,
                      handler=handle_search, description=SEARCH_SCHEMA["description"], emoji="🗄️")
