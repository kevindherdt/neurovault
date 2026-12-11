<div align="center">

# Neurovault

**Search your notes by meaning, not just keywords. Locally, in about 0.1 seconds.**

A small search engine for a folder of Markdown notes, built for AI agents and for you.<br>
No cloud, no API key, no LLM at query time. One SQLite file.

</div>

---

## Why this exists

AI agents forget. The usual fix is a "memory" service: another server to run, another bill,
another place your private notes live. Neurovault takes the opposite approach:

- **Your notes stay plain Markdown files.** They are the source of truth. Edit them in Obsidian, VS Code, or `vim`.
- **The index is disposable.** It is one SQLite file you can delete and rebuild at any time.
- **Search is fast and free.** A question like *"where did I put the router login?"* finds the note
  that says *"The router admin password is kept in the safe"*, even though the words barely overlap.
- **Any agent can use it.** There is a ready-made plugin for [Hermes](https://github.com/NousResearch/hermes-agent)
  and an [MCP](https://modelcontextprotocol.io) server for everything else (Claude Desktop, opencode, codex, ...).

## Quick start

Linux, plus either [`uv`](https://github.com/astral-sh/uv) or `python3-venv`:

```bash
git clone https://github.com/kevindherdt/neurovault && cd neurovault
sh install.sh
```

That creates a private virtualenv in `~/.neurovault`, a `~/Neurovault` folder with a welcome note,
a `neurovault` command in `~/.local/bin`, and indexes the folder. Then:

```bash
echo "The router admin password is kept in the safe." > ~/Neurovault/Router.md
neurovault index
neurovault search "where is the router login"
```

```
### Router.md #0  (0.0167)
The router admin password is kept in the safe.
```

The first run downloads the embedding model once. After that nothing leaves your machine.

Use your existing notes instead: `NV_VAULT=~/Notes sh install.sh`.
Commands: `neurovault index | search "question" [-k N] | serve | stats`.
Re-run `index` after editing notes; unchanged files are skipped.

## How it works

```mermaid
flowchart LR
    A["Markdown notes<br/>(your files)"] -->|"split into chunks"| B["Index (one SQLite file)"]
    B --- C["FTS5<br/>keyword index"]
    B --- D["sqlite-vec<br/>meaning index"]
    Q["Your question"] --> C
    Q --> D
    C -->|"ranked list"| F["Rank fusion<br/>(RRF)"]
    D -->|"ranked list"| F
    F -.->|"optional"| R["Reranker"]
    F --> O["Top results"]
    R --> O
```

1. **Chunking.** Notes are split on headings, and each chunk keeps its breadcrumb
   (`Note › Section › Subsection`) so a fact deep in a long page still knows where it lives.
   Markdown tables also get one extra chunk per row, so *"Home Assistant port"* finds its own table row.
2. **Two searches at once.** Keywords (SQLite FTS5, BM25) catch exact names, ports and IDs.
   Meaning (a small [bge-small](https://huggingface.co/BAAI/bge-small-en-v1.5) embedding model via
   [fastembed](https://github.com/qdrant/fastembed), stored with [sqlite-vec](https://github.com/asg017/sqlite-vec))
   catches rewordings.
3. **Fusion.** The two ranked lists are merged with Reciprocal Rank Fusion, so a chunk that both
   searches like wins.
4. **Housekeeping.** Machine-written folders (`Sessions/`, `Memories/hindsight/`) rank below notes you
   wrote. If a note has a `## Changed` section (`` `old` → `new` ``), chunks that only quote the replaced value are demoted.
5. **Optional reranker.** A small cross-encoder re-reads the top 10 hits and reorders them. Slower, more accurate, off by default.

## Does it actually work?

Measured on the author's real vault: about 61,000 chunks and **172 hand-written questions**, mostly
reworded rather than copied from the note. A question counts as answered if the right text is in the top 5 results.

![Recall@5: keywords 132, vectors 126, hybrid 142, hybrid plus reranker 150 out of 172](docs/recall.svg)

![Accuracy versus latency](docs/tradeoff.svg)

- **Hybrid beats either half alone** (142 vs 132 and 126). Keywords miss rewordings; vectors miss exact IDs. Together they cover both.
- **The reranker is a real gain at a real price.** +8 answers, but about 7 times slower (about 1 s instead of 0.13 s)
  and roughly 500 MB more memory in the daemon. That is why it is off by default.
- **Everything runs on CPU.** Timings are medians on an ordinary home server, no GPU.

The questions are private, so you cannot rerun *this* chart. You can run the same comparison on your own notes (below).

### What it is bad at

- **Pure paraphrases with no shared vocabulary.** A note says *"renamed to X"* and you ask *"what is the new name?"*;
  a note says *"single source of truth"* and you ask *"what is kept in one place?"*. About 1 in 7 of the author's
  questions still fails, and most of those are this kind. LLM query rewriting and the cheap ranking switches
  (`VV_STOP`, `VV_FIELD`, `VV_BOOST`, `VV_RRF_K`) did not beat the current setup. A bigger embedding model is the likely next lever.
- **English only** by default (`bge-small-en`). Set `VV_MODEL` / `VV_DIM` for another model and re-index.
- **Linux is the only platform tested.**

## Run the tests and benchmarks yourself

You do not have to trust the chart. Use the installed interpreter, which has the dependencies:

```bash
PY=~/.neurovault/venv/bin/python
```

**Unit tests** (plugin fallback, MCP protocol, fact-sync safety guard):

```bash
$PY -m unittest tests.test_front_doors
```

**Public benchmark.** A synthetic vault about a fictional person ("Ada"): router ports, a dentist appointment that
moved, and so on. It builds a throwaway vault, needs no private data, and takes seconds. Two sets:

```bash
$PY bench/public_bench.py            # easy set: exact lookups, paraphrases, updated facts, contradictions
$PY bench/public_bench.py 1 --hard   # hard set, scored at recall@1 (the right note must be first)
```

The easy set is saturated (32/32 at top 5), so it is a **regression test**, not a leaderboard. The hard set adds
look-alike notes (two pets, two projects, two insurance policies), a fact buried in a long page, table rows,
renames recorded only in a log, and paraphrases that share almost no words with the note. It separates the three modes:

| Mode (`VV_MODE`) | Easy set, recall@1 | Hard set, recall@1 |
|---|---|---|
| keywords only (`fts`) | 26/32 | 17/23 |
| meaning only (`vec`) | 30/32 | 20/23 |
| hybrid (default) | 32/32 | 21/23 |

Hybrid still misses two hard questions (a table cell and a rename), which is what makes the set useful for future changes.

**Bring your own questions.** The honest benchmark is your own notes. Write a JSON file of
`[kind, question, expected-substring]`, with `neurovault index` already run on your vault:

```json
[["exact", "router admin port", "8443"],
 ["para",  "where is the wifi box login kept", "safe"]]
```

```bash
export VV_HOME=~/Neurovault VV_DB=~/.neurovault/index.db
$PY bench/eval_questions.py questions.json
VV_MODE=fts $PY bench/eval_questions.py questions.json    # keywords only
VV_MODE=vec $PY bench/eval_questions.py questions.json    # meaning only
VV_RERANKER=jinaai/jina-reranker-v1-turbo-en $PY bench/eval_questions.py questions.json
```

`python3 bench/make_charts.py` regenerates the two charts from the table at its top.

## Using it from an agent

**Hermes:** `install.sh` copies `plugin/neurovault/` into `~/.hermes/plugins`. It adds a `neurovault_search`
tool. If the background daemon is down it falls back to keyword-only search over the same file.

**Any MCP client** (Claude Desktop, opencode, codex, ...). A stdlib-only server, no extra install; use absolute paths:

```json
{"mcpServers": {"neurovault": {
  "command": "python3",
  "args": ["/absolute/path/to/neurovault/mcp/neurovault_mcp.py"],
  "env": {"NEUROVAULT_DB": "/home/you/.neurovault/index.db",
          "NEUROVAULT_SOCK": "/home/you/.neurovault/index.db.sock"}}}}
```

**The daemon.** `neurovault serve` keeps the model loaded and answers on a Unix socket, so each query skips
loading the model. `install.sh` also writes a systemd *user* unit for it. That step is untested outside the author's
machine; if it does not work, run `neurovault serve` yourself. Without the daemon the MCP server and plugin still
answer, keyword-only.

## Configuration

Everything is an environment variable. Defaults are sensible; the `neurovault` command sets `VV_HOME` and `VV_DB` for you.

| Variable | Default | What it does |
|---|---|---|
| `VV_HOME` | `~/Neurovault` | Folder of notes to index |
| `VV_DB` | `~/.neurovault/index.db` (set by the installer) | The index file |
| `VV_RERANKER` | off | Cross-encoder model, e.g. `jinaai/jina-reranker-v1-turbo-en` |
| `VV_RERANK_N` | `10` | How many top hits the reranker re-reads |
| `VV_MODE` | `hybrid` | `fts` or `vec` switches one half off (for experiments) |
| `VV_MODEL`, `VV_DIM` | `BAAI/bge-small-en-v1.5`, `384` | Embedding model (changing it needs a full re-index) |
| `VV_CHUNK`, `VV_OVERLAP` | `1000`, `200` | Chunk size in characters |
| `VV_RRF_K` | `8` | Rank-fusion constant; lower favours the top of each list |
| `VV_WEIGHT_HS`, `VV_WEIGHT_SESS`, `VV_WEIGHT_FACTS` | `0.6`, `0.85`, `1.0` | Ranking weight for machine-written folders |
| `VV_STOP` | off | Drop filler words from the keyword half |

`install.sh` honours `NV_PREFIX`, `NV_VAULT`, `NV_BIN`, `NV_HERMES_HOME`, `NV_NO_SYSTEMD=1` and `NV_NO_PLUGIN=1`.

Never indexed: `Credentials/`, `.obsidian/`, `.git/`, `.trash/`, `_tools/`.
Safety guard: if more than 20 files and over 20% of the indexed files vanish at once (wrong path,
unmounted drive), `neurovault index` stops instead of wiping the index. `VV_FORCE=1` overrides it.

## Optional: fact mirror

If a memory service writes short facts about you, `tools/sync_facts.py` mirrors them into the same index so
one search covers both your notes and those facts (run it from a timer, e.g. hourly). It speaks to
[Hindsight](https://github.com/vectorize-io/hindsight) (`HS_API_URL`, `HS_BANK`). It refuses to run if the
API reply looks truncated, so a flaky response cannot erase your mirrored facts.

## Repository map

| Path | What |
|---|---|
| `neurovault/vaultvec.py` | The whole engine: indexing, search, daemon (one file, under 400 lines) |
| `install.sh`, `tools/templates/` | Installer, CLI wrapper, systemd unit |
| `plugin/neurovault/` | Hermes plugin |
| `mcp/neurovault_mcp.py` | MCP server |
| `tools/sync_facts.py` | Optional fact mirror |
| `bench/` | Public benchmark, bring-your-own-questions scorer, chart generator |
| `tests/` | Unit tests |

## Contributing

Issues and pull requests are welcome, especially macOS and Windows testing, a multilingual preset,
and harder public benchmark questions. If you change ranking, show the before/after on `bench/public_bench.py`
and, ideally, on a set of your own questions.

## License

[MIT](LICENSE) © 2026 Kevin De Herdt
