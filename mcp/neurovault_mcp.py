#!/usr/bin/env python3
"""neurovault MCP server (stdio, stdlib only): one tool for pi/opencode/codex and any MCP client.

Env: NEUROVAULT_SOCK (daemon unix socket), NEUROVAULT_DB (SQLite index, fallback),
NEUROVAULT_COLLECTION (default 'main'). No LLM, no network.
"""
import json, os, re, socket, sqlite3, sys

SOCK = os.environ.get("NEUROVAULT_SOCK", "")
DB = os.environ.get("NEUROVAULT_DB", "")
COLL = os.environ.get("NEUROVAULT_COLLECTION", "main")
PROTO = "2024-11-05"

TOOL = {
    "name": "neurovault_search",
    "description": "Search the long-term memory vault (plain Markdown notes + optional mirrored fact notes) "
                   "by meaning and keywords. ~0.1 s, local, no LLM. Returns excerpts with note paths.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Question or keywords."},
            "limit": {"type": "integer", "description": "Max excerpts (1-20, default 5)."},
            "collection": {"type": "string", "description": "Collection name (default: env collection)."},
        },
        "required": ["query"],
    },
}


def sock_search(q, k, coll):
    cl = socket.socket(socket.AF_UNIX)
    cl.settimeout(10)
    cl.connect(SOCK)
    cl.sendall((json.dumps({"q": q, "k": k, "alts": [], "coll": coll}) + "\n").encode())
    buf = b""
    while (d := cl.recv(65536)):
        buf += d
    cl.close()
    text = buf.decode(errors="replace")
    if not text or text.startswith("ERR "):
        raise RuntimeError(text.strip() or "empty daemon reply")
    return text


def fts_search(q, k):
    terms = [t for t in re.findall(r"[\w][\w.\-]*", q.lower()) if len(t) > 1][:12]
    if not terms or not DB:
        return "No results."
    match = " OR ".join(f'"{t}"' for t in terms)
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=10)
    try:
        rows = con.execute(
            "SELECT c.path, substr(c.text,1,400) FROM fts f JOIN chunks c ON c.id=f.rowid "
            "WHERE fts MATCH ? ORDER BY bm25(fts) LIMIT ?",
            (match, k),
        ).fetchall()
    finally:
        con.close()
    return "No results." if not rows else "\n\n".join(f"### {p}\n{t}" for p, t in rows)


def do_search(args):
    q = str(args.get("query") or "").strip()
    if not q:
        return "error: query is required"
    k = max(1, min(int(args.get("limit") or 5), 20))
    if SOCK:
        try:
            return sock_search(q, k, str(args.get("collection") or COLL))
        except Exception:
            pass
    return fts_search(q, k)


def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def handle(msg):
    method, mid, params = msg.get("method", ""), msg.get("id"), msg.get("params") or {}
    if method == "initialize":
        return {"protocolVersion": params.get("protocolVersion") or PROTO, "capabilities": {"tools": {}},
                "serverInfo": {"name": "neurovault", "version": "0.1.0"}}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": [TOOL]}
    if method == "tools/call":
        args = params.get("arguments") or {}
        return {"content": [{"type": "text", "text": do_search(args)}]}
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
        if "id" not in msg:  # notification (e.g. notifications/initialized)
            continue
        try:
            result = handle(msg)
        except Exception as e:  # noqa: BLE001
            send({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32603, "message": str(e)}})
            continue
        if result is not None:
            send({"jsonrpc": "2.0", "id": msg["id"], "result": result})


if __name__ == "__main__":
    main()
