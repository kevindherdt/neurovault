#!/usr/bin/env python3
"""neurovault MCP server (stdio, stdlib only) for pi/opencode/codex/claude and any MCP client.

Env: NEUROVAULT_SOCK (daemon unix socket), NEUROVAULT_DB (SQLite index, word-only fallback),
NEUROVAULT_ROOTS (comma-separated vault folders `neurovault_read` may open),
NEUROVAULT_VAULTS (comma-separated `prefix=root` vault map; index paths are `prefix + path`),
NEUROVAULT_COLLECTION (default 'main'), NEUROVAULT_COLLECTIONS ('main=db,other=db'),
NEUROVAULT_TIMEOUT (seconds, default 10). No LLM, no network.
Doors are honest: the word-only fallback is used and labelled only when the daemon is
unreachable; daemon errors (ERR replies, timeouts) come back as tool errors.
"""
import datetime, errno, json, os, pathlib, re, socket, sqlite3, sys, threading, time

SOCK = os.environ.get("NEUROVAULT_SOCK", "")
DB = os.environ.get("NEUROVAULT_DB", "")
QUERY_LOG = os.environ.get("NEUROVAULT_QUERY_LOG", "")  # opt-in local read log; never network
_QLOG_LOCK = threading.Lock()
COLLECTIONS = dict(x.split("=", 1) for x in os.environ.get("NEUROVAULT_COLLECTIONS", "").split(",") if "=" in x)
COLL = os.environ.get("NEUROVAULT_COLLECTION") or next(iter(COLLECTIONS), "main")
ROOTS = [os.path.realpath(os.path.expanduser(p.strip()))
         for p in (os.environ.get("NEUROVAULT_ROOTS") or os.environ.get("NEUROVAULT_VAULT") or "").split(",") if p.strip()]


def _parse_vaults(raw):
    """Ordered prefix -> realpath map from `prefix=root,prefix=root` (empty prefix: `=/abs/root`)."""
    out = {}
    for item in (raw or "").split(","):
        if "=" not in item:
            continue
        pre, root = item.split("=", 1)
        pre, root = pre.strip(), root.strip()
        if not root:
            continue
        out[pre] = os.path.realpath(os.path.expanduser(root))
    return out


VAULTS = _parse_vaults(os.environ.get("NEUROVAULT_VAULTS", ""))
def _env_float(name, default):
    try:
        value = float(os.environ.get(name) or default)
    except (TypeError, ValueError):
        return float(default)
    return value if value > 0 else float(default)


def _env_int(name, default):
    try:
        return int(os.environ.get(name) or default)
    except (TypeError, ValueError):
        return int(default)


TIMEOUT = _env_float("NEUROVAULT_TIMEOUT", 10)
RERANKER = os.environ.get("NEUROVAULT_RERANKER", "")
MODEL = os.environ.get("NEUROVAULT_MODEL", "BAAI/bge-small-en-v1.5")
DIM = _env_int("NEUROVAULT_DIM", 384)
PROTO = "2024-11-05"
MAX_CHARS = 4000


class Unreachable(Exception):
    """The daemon is not there: safe to serve a degraded word-only answer."""


class DaemonError(Exception):
    """The daemon answered badly or too slowly: surface it, do not hide it behind FTS."""


def _log_read(path):
    """Append one JSON line for a successful note read when NEUROVAULT_QUERY_LOG is set.
    Best effort: a logging failure never fails the read itself."""
    if not QUERY_LOG:
        return
    try:
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
        line = (json.dumps({"ts": ts, "op": "read", "path": path}, ensure_ascii=False) + "\n").encode("utf-8")
        with _QLOG_LOCK:
            fd = os.open(QUERY_LOG, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                try: os.fchmod(fd, 0o600)
                except OSError: pass
                view = memoryview(line)
                while view:
                    view = view[os.write(fd, view):]
            finally:
                os.close(fd)
    except Exception:
        pass


def collection_db(coll):
    """Collection -> index path, or None when this deployment has no such index."""
    if COLLECTIONS:
        db = COLLECTIONS.get(coll)
    else:
        db = DB if coll in ("main", "") else None
    return os.path.expanduser(db) if db else db


def _request(payload, timeout=None):
    """One newline-JSON request to the daemon; returns its reply text."""
    if not SOCK:
        raise Unreachable("no daemon socket configured (NEUROVAULT_SOCK is empty)")
    limit = timeout or TIMEOUT
    cl = socket.socket(socket.AF_UNIX)
    cl.settimeout(limit)
    try:
        try:
            cl.connect(SOCK)
        except OSError as e:  # ENOENT/ECONNREFUSED = not running; anything else is a real fault
            if e.errno in (errno.ENOENT, errno.ECONNREFUSED):
                raise Unreachable(f"{SOCK}: {e.strerror or e}") from e
            raise DaemonError(f"cannot connect to {SOCK}: {e}") from e
        try:
            cl.sendall((json.dumps(payload) + "\n").encode())
            buf = b""
            while (d := cl.recv(65536)):
                buf += d
        except socket.timeout as e:
            raise DaemonError(f"daemon did not answer within {limit}s (busy or crashed mid-request)") from e
        except OSError as e:
            raise DaemonError(f"daemon connection lost: {e}") from e
    finally:
        cl.close()
    text = buf.decode(errors="replace").strip()
    if text.startswith("ERR "):
        raise DaemonError(text[4:].strip() or "daemon returned an empty error")
    op = payload.get("op") or "search"
    if not text:
        if op == "search":
            return "No results."
        raise DaemonError("daemon returned an empty reply")
    if op == "search" and text == "No results.":
        return "No results."
    return text


def fts_search(q, k, chars=500, coll=None):
    terms = [t for t in re.findall(r"[\w][\w.\-]*", q.lower()) if len(t) > 1][:12]
    if not terms:
        return "No results (no searchable words in the query)."
    db = collection_db(coll or COLL)
    if not db:
        raise RuntimeError(f"unknown collection {coll or COLL!r}; configured: {', '.join(COLLECTIONS) or 'main'} "
                           "(set NEUROVAULT_COLLECTIONS)")
    match = " OR ".join(f'"{t}"' for t in terms)
    con = sqlite3.connect(pathlib.Path(db).expanduser().absolute().as_uri() + "?mode=ro", uri=True, timeout=10)
    try:
        rows = con.execute(
            "SELECT c.path, substr(c.text,1,?) FROM fts f JOIN chunks c ON c.id=f.rowid "
            "WHERE fts MATCH ? ORDER BY bm25(fts) LIMIT ?",
            (chars, match, k),
        ).fetchall()
    finally:
        con.close()
    return "No results." if not rows else "\n\n".join(f"### {p}\n{t}" for p, t in rows)


def do_search(args):
    """(text, is_error). Fast by default; depth='deep' asks the daemon for the reranker."""
    a = args if isinstance(args, dict) else {}
    q = str(a.get("query") or "").strip()
    if not q:
        return "error: query is required", True
    try:
        k = max(1, min(int(a.get("limit") or 5), 20))
        chars = max(80, min(int(a.get("chars") or 500), MAX_CHARS))
    except (TypeError, ValueError):
        return "error: limit and chars must be integers", True
    depth = str(a.get("depth") or "fast").lower()
    if depth not in ("fast", "deep"):
        return f"error: depth must be 'fast' or 'deep' (got {depth!r})", True
    coll = str(a.get("collection") or COLL)
    payload = {"q": q, "k": k, "alts": [], "coll": coll, "chars": chars, "rerank": depth == "deep"}
    try:
        return _request(payload), False
    except DaemonError as e:
        return f"error: daemon error: {e}", True
    except Unreachable as e:
        note = f"degraded: word-only (daemon unreachable: {e})\n"
    try:
        return note + fts_search(q, k, chars, coll), False
    except (RuntimeError, sqlite3.Error) as e:
        return f"error: {e}", True


def local_health(coll):
    db = collection_db(coll)
    if not db:
        return None
    db = os.path.expanduser(db)
    h = {"collection": coll, "collections": list(COLLECTIONS) or ["main"], "db": db,
         "model": MODEL, "dim": DIM, "weights": None,
         "rerank": {"on": bool(RERANKER), "model": RERANKER or None}, "daemon": False}
    if not os.path.exists(db):
        h["error"] = "index file does not exist"
        return h
    con = sqlite3.connect(pathlib.Path(db).expanduser().absolute().as_uri() + "?mode=ro", uri=True, timeout=10)
    try:
        try:
            h["files"] = con.execute("SELECT count(*) FROM files").fetchone()[0]
            h["chunks"] = con.execute("SELECT count(*) FROM chunks").fetchone()[0]
        except sqlite3.Error:
            h["files"] = h["chunks"] = None
    finally:
        con.close()
    wrote = [os.path.getmtime(p) for p in (db, db + "-wal") if os.path.exists(p)]
    h["last_index_age_s"] = round(max(0.0, time.time() - max(wrote)), 1) if wrote else None
    return h


def do_health(args):
    a = args if isinstance(args, dict) else {}
    coll = str(a.get("collection") or COLL)
    daemon_error = None
    try:
        return _request({"op": "health", "coll": coll}), False
    except DaemonError as e:  # e.g. a daemon too old to know op=health: report local facts, say why
        daemon_error = f"daemon error: {e}"
    except Unreachable as e:
        daemon_error = f"daemon unreachable: {e}"
    h = local_health(coll)
    if h is None:
        return f"error: {daemon_error} and no local index configured for collection {coll!r}", True
    h["daemon_error"] = daemon_error
    return ("degraded: daemon unreachable\n" if daemon_error.startswith("daemon unreachable") else "") \
        + json.dumps(h, indent=2), False


def do_read(args):
    """(text, is_error). Reads one note, but only from inside a configured vault root."""
    a = args if isinstance(args, dict) else {}
    raw = str(a.get("path") or "").strip()
    if not raw:
        return "error: path is required (relative to a vault root, e.g. 'Folder/Note.md')", True
    try:
        max_chars = max(1, min(int(a.get("max_chars") or 20000), 200000))
    except (TypeError, ValueError):
        return "error: max_chars must be an integer", True
    if "\x00" in raw:
        return "error: invalid path", True
    if ".." in raw.replace("\\", "/").split("/"):
        return "error: path may not contain '..'", True
    if not ROOTS and not VAULTS:
        return ("error: no vault roots configured, so reading is disabled; "
                "set NEUROVAULT_ROOTS or NEUROVAULT_VAULTS (neurovault mcp-config prints it)"), True
    roots = ROOTS or list(dict.fromkeys(VAULTS.values()))
    if os.path.isabs(raw):
        cands = [(raw, ROOTS or roots)]
    else:
        rel = raw.replace("\\", "/")
        matched = [(pre, root) for pre, root in VAULTS.items() if rel.startswith(pre)]
        if matched:
            pre, root = max(matched, key=lambda kv: len(kv[0]))
            cands = [(os.path.join(root, rel[len(pre):]), [root])]
        else:
            cands = [(os.path.join(root, rel), roots) for root in roots]
    for cand, allowed in cands:
        real = os.path.realpath(cand)  # realpath = symlink escapes resolved
        if not any(real == root or real.startswith(root + os.sep) for root in allowed):
            continue
        if not os.path.isfile(real):
            continue
        with open(real, "r", encoding="utf-8", errors="replace") as f:
            text = f.read(max_chars + 1)  # never load a multi-MB note just to truncate it
        if len(text) > max_chars:
            text = text[:max_chars] + f"\n...[truncated at {max_chars} chars; raise max_chars for more]"
        _log_read(raw)
        return text, False
    return (f"error: no note {raw!r} under a configured vault root ({', '.join(roots)}); "
            "pass a path relative to a vault root, as printed in search results"), True


TOOLS = [
    {
        "name": "neurovault_search",
        "description": "Search the user's long-term memory vault (plain Markdown notes, optionally mirrored "
                       "fact notes) by meaning and keywords. Local, no LLM. depth='fast' (default) usually returns in "
                       "~0.1-0.3 s; depth='deep' adds a cross-encoder rerank, often a bit more accurate but takes "
                       "~1-3 s (use it only when fast results clearly miss). Returns excerpts with note paths; "
                       "use neurovault_read for the full note.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Question or keywords."},
                "limit": {"type": "integer", "description": "Max excerpts (1-20, default 5)."},
                "chars": {"type": "integer", "description": f"Excerpt length in characters (80-{MAX_CHARS}, default 500)."},
                "depth": {"type": "string", "enum": ["fast", "deep"],
                          "description": "fast (default, ~0.1-0.3 s) or deep (rerank, ~1-3 s)."},
                "collection": {"type": "string", "description": "Collection name (default: env collection)."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "neurovault_read",
        "description": "Read one note from the vault by its path (as returned by neurovault_search). Only "
                       "paths inside a configured vault root are allowed.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Note path relative to a vault root, e.g. 'Projects/Homelab.md'."},
                "max_chars": {"type": "integer", "description": "Truncate after this many characters (default 20000)."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "neurovault_health",
        "description": "Diagnose the vault: collections, note/chunk counts, embedding model and dimension, ranking "
                       "weights, index age, whether the daemon is up and whether a reranker is loaded. Call it when a "
                       "search errors, returns nothing surprising, or looks stale.",
        "inputSchema": {
            "type": "object",
            "properties": {"collection": {"type": "string", "description": "Collection name (default: env collection)."}},
        },
    },
]

INSTRUCTIONS = (
    "neurovault is the user's local long-term memory: plain Markdown notes indexed by words and meaning, "
    "no network and no LLM at query time. Call neurovault_search first for any question about the user's "
    "past work, machines, decisions or preferences; search with the words a note would use (names, ports, "
    "paths), and try one paraphrase if the first attempt is empty. Stay on depth='fast' (~0.1-0.3 s) unless a "
    "fast search clearly missed the answer. When excerpts are not enough, call neurovault_read on the "
    "returned path instead of guessing. Call neurovault_health when search fails, returns nothing "
    "unexpected, or you need to know whether the daemon, index or reranker is up. Answers prefixed "
    "'degraded: word-only' come from the SQLite index without embeddings: treat them as less reliable."
)


def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def tool_result(text, is_error):
    return {"content": [{"type": "text", "text": text}], "isError": bool(is_error)}


def handle(msg):
    method, params = msg.get("method", ""), msg.get("params") or {}
    if not isinstance(params, dict):
        params = {}
    if method == "initialize":
        return {"protocolVersion": params.get("protocolVersion") or PROTO, "capabilities": {"tools": {}},
                "serverInfo": {"name": "neurovault", "version": "0.2.0"}, "instructions": INSTRUCTIONS}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        name = params.get("name")
        fn = {"neurovault_search": do_search, "neurovault_read": do_read, "neurovault_health": do_health}.get(name)
        if fn is None:
            return tool_result(f"error: unknown tool {name!r}; available: {', '.join(t['name'] for t in TOOLS)}", True)
        text, is_error = fn(params.get("arguments"))
        return tool_result(text, is_error)
    return None


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if not isinstance(msg, dict) or "id" not in msg:  # notification (e.g. notifications/initialized)
            continue
        try:
            result = handle(msg)
        except Exception as e:  # noqa: BLE001
            send({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32603, "message": str(e)}})
            continue
        if result is None:  # unknown method: answer, never leave the client waiting
            send({"jsonrpc": "2.0", "id": msg["id"],
                  "error": {"code": -32601, "message": f"method not found: {msg.get('method')}"}})
        else:
            send({"jsonrpc": "2.0", "id": msg["id"], "result": result})


if __name__ == "__main__":
    main()
