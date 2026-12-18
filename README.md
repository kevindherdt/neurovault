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
Commands: `neurovault index | search "question" [-k N] | serve | stats | health | mcp-config <harness>`.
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

1. **Chunking.** Notes are split into roughly 1,000-character chunks (200 characters of overlap) on line
   boundaries, so a chunk is a readable paragraph or two with its list items intact and a fact near a
   boundary is still findable.
   Markdown tables also get one extra chunk per row (`VV_ROWS=1`, the default), so *"Home Assistant port"*
   finds its own table row.
   An optional heading-aware mode (`VV_CRUMB=1`) splits on headings and prefixes every chunk with its
   breadcrumb (`Note › Section › Subsection`); it is off by default because the prefix diluted the
   embedding, and it measured no better on the public bench (32/32 easy, unchanged; 29/31 hard, two table
   questions worse). It also invalidates the whole index, so switching it on means a full re-chunk.
2. **Two searches at once.** Keywords (SQLite FTS5, BM25) catch exact names, ports and IDs.
   Meaning (a small [bge-small](https://huggingface.co/BAAI/bge-small-en-v1.5) embedding model via
   [fastembed](https://github.com/qdrant/fastembed), stored with [sqlite-vec](https://github.com/asg017/sqlite-vec))
   catches rewordings.
3. **Fusion.** The two ranked lists are merged with Reciprocal Rank Fusion, so a chunk that both
   searches like wins.
4. **Housekeeping.** Machine-written folders (`Sessions/`, `Memories/hindsight/`) rank below notes you
   wrote. If a note has a `## Changed` section (`` `old` → `new` ``), chunks that only quote the replaced value are demoted.
5. **Optional reranker.** A small cross-encoder re-reads the top 10 hits and reorders them. Slower, more accurate,
   off by default in the repo; the author's own daemon runs it as an opt-in systemd drop-in.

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
- **Cheap ranking switches.** Every one of these is measured; none gained, so all of them stay
  available and off by default. One snapshot of the author's live index (2026-12-11, ~62k chunks,
  facts at weight 0.4), recall@5 out of 172 private questions, without and with the jina-turbo
  cross-encoder at N=10:

  | arm | private | p50 | private + rerank | p50 | public easy / hard |
  |---|---|---|---|---|---|
  | baseline, no switch | **142** | 128 ms | **150** | 959 ms | 32/32 · 31/31 |
  | `VV_QPREFIX` on every question | 141 | 130 ms | 149 | 958 ms | 32/32 · 31/31 |
  | `VV_QPREFIX` only on questions ≤6 words | 141 | 128 ms | 150 | 988 ms | 32/32 · 31/31 |
  | `VV_FACT_WEIGHTS` observation=0.25 | 140 | 127 ms | 147 | 978 ms | 32/32 · 31/31 |
  | `VV_FACT_WEIGHTS` observation=0.5 | 141 | 129 ms | 147 | 979 ms | 32/32 · 31/31 |
  | `VV_FACT_WEIGHTS` obs=0.25, experience=0.5, world=0.5 | 139 | 130 ms | 148 | 988 ms | 32/32 · 31/31 |
  | `VV_PATHCAP` 2 chunks per note | 141 | 127 ms | 150 | 975 ms | 32/32 · 31/31 |
  | `VV_PATHCAP` 3 chunks per note | 142 | 136 ms | 150 | 1024 ms | 32/32 · 31/31 |

  Nothing reaches +2, and the reranker column agrees: the best arm ties the baseline in one mode and
  loses a hit in the other. Two things worth knowing. The mirror's `observation` chunks carry real
  answers — down-weighting them costs 2-3 hits, and removing them outright cost 3 — so the type
  weights that looked attractive on chunk counts were the wrong lever. And the public easy/hard sets
  are saturated: they catch regressions but cannot rank these arms. This snapshot is the author's own
  notes, so the private column is not reproducible by outsiders; the public numbers are.
- **English only** by default (`bge-small-en`). For Dutch, French or any of ~50 other languages,
  install with `NV_PRESET=multilingual` (or set `VV_MODEL` / `VV_DIM`) and re-index. On the public
  Dutch/French set below, the multilingual model answers 30/30 instead of 28/30, mostly by finding
  a Dutch note from an English question.
- **Linux is the only platform tested.**

## Run the tests and benchmarks yourself

You do not have to trust the chart. Use the installed interpreter, which has the dependencies:

```bash
PY=~/.neurovault/venv/bin/python
```

**Unit tests** (plugin fallback, zero-config socket and collection routing, MCP protocol, fact-sync guard and paging, plus engine: chunking, daemon protocol and shutdown, supersede demotion, mass-delete guard, title boost, confidence and ranking knobs):

```bash
$PY -m unittest discover tests
```

**Public benchmark.** A synthetic vault about a fictional person ("Ada"): router ports, a dentist appointment that
moved, and so on. It builds a throwaway vault, needs no private data, and takes seconds (the third set builds
4,000 same-domain distractor notes, so it takes a couple of minutes). Three sets:

```bash
$PY bench/public_bench.py                  # easy: exact lookups, paraphrases, updated facts, contradictions
$PY bench/public_bench.py 1 --hard         # hard, scored at recall@1 (the right note must be first)
$PY bench/public_bench.py --para           # easy + hard + 72 pure paraphrases over 4,000 distractors
$PY bench/public_bench.py --para --assert  # CI gate: non-zero exit when a threshold is missed
$PY bench/public_bench.py --nl             # Dutch/French set, incl. cross-language questions
```

The easy set is saturated (32/32 at top 5), so it is a **regression test**, not a leaderboard. The hard set adds
look-alike notes (two pets, two projects, two insurance policies), a fact buried in a long page, table rows,
renames recorded only in a log, and paraphrases that share almost no words with the note. 23 of its questions are
the original set; the other 8 repeat the same two shapes on other notes, so a ranking change cannot be tuned to
one item. It separates the three modes:

| Mode (`VV_MODE`) | Easy set, recall@1 | Hard set, recall@1 (31 questions) |
|---|---|---|
| keywords only (`fts`) | 26/32 | 22/31 |
| meaning only (`vec`) | 30/32 | 27/31 |
| hybrid (default) | 32/32 | 31/31 |

Two ranking rules make the difference: a note whose **title/path contains the question's words** is scored above
body-only matches (`VV_FIELD`, on by default), and when the keyword and vector lists disagree by the same
amount, the **vector order breaks the tie** — which is what a table row needs, since all rows of a table share
their column words and only the meaning says which row is meant.

The third set is the honest one for vocabulary gaps: 72 questions whose wording deliberately avoids the note's
own nouns and verbs ("what make is the appliance holding all my files" → the Synology DS923 note), asked
against 4,000 machine-generated notes that use the *same* domain vocabulary. Current score: **49/72 recall@5**
(easy 27/32, hard 29/31 on that corpus; these drop only from the distractors). `--assert` pins
25/27/47 + update 4/4, so a regression fails CI; `.github/workflows/bench.yml` runs the unit tests and all four benchmark sets (easy, hard, para, Dutch/French) on a clean
`uv` runner.

The Dutch/French set is the same idea in two languages: 20 fictional Dutch/French notes and 30 questions,
including cross-language ones (a Dutch note asked in English). It is small on purpose; treat it as a smoke
test for the multilingual preset, not a leaderboard.

| Embedding model | Dim | NL/FR recall@5 | of which cross-language |
|---|---|---|---|
| `BAAI/bge-small-en-v1.5` (default) | 384 | 28/30 | 6/8 |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (`NV_PRESET=multilingual`) | 384 | 30/30 | 8/8 |

Both are 384-dim, so the multilingual model fits the existing index layout. Neurovault records the model
and dimension in the index: `neurovault index` detects a model change and rebuilds automatically, and
search refuses a mismatched index instead of returning nonsense. (A *dimension* change needs a fresh
index file, since a vector table cannot change width in place — the error says so.) A warm daemon notices
the rebuild and answers with an error instead of searching with the old model; re-run `install.sh` or
restart the daemon after switching.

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

The MCP server exposes all three tools; the Hermes plugin exposes `neurovault_search` and follows the
same error rules. (Read and health stay MCP-only; search results still include the note path you can open.)

| Tool | What it does |
|---|---|
| `neurovault_search(query, limit=5, chars=500, depth="fast", collection)` | Word + meaning search. `depth="fast"` (default) skips the reranker, `depth="deep"` uses it when `VV_RERANKER` is set. `chars` (80–4000) sets excerpt length. |
| `neurovault_read(path, max_chars)` | Full text of one note. Only paths that resolve under the configured vault roots are readable: `..`, absolute paths outside and symlink escapes are refused. |
| `neurovault_health(collection)` | Collections, note/chunk counts, model + dimension, ranking weights, index age, daemon up/down, reranker on/off. |

If the daemon is **unreachable**, search answers from the index with word-only matching and prefixes the
answer `degraded: word-only (daemon unreachable: ...)`, so the reader knows the result is weaker. If the
daemon answers `ERR`, times out or drops the connection, that is reported as an **error** — the fallback
never hides a broken daemon.

**Hermes:** `install.sh` copies `plugin/neurovault/` into `~/.hermes/plugins` only if no other plugin
already provides the `neurovault_search` tool (`NV_PLUGIN=1` forces it, `NV_NO_PLUGIN=1` skips it), so you never end up
with two overlapping search tools. When the `hermes` CLI is available it also writes the plugin's `socket`, `db` and `collection` settings. With no explicit plugin settings, the tool reads `NEUROVAULT_SOCK`/`VV_SOCK` and `NEUROVAULT_DB`/`VV_DB`, then falls back to `~/.neurovault/index.db.sock` and `~/.neurovault/index.db` when they exist. Its degraded word-only fallback resolves collections from `NEUROVAULT_COLLECTIONS`/`VV_COLLECTIONS` and returns an error for an unknown collection instead of answering from the main index.

**Any MCP client** (Claude, opencode, codex, pi, ...). Stdlib-only server, nothing to install; paths must be
absolute. `neurovault mcp-config <harness>` prints a ready snippet with this machine's paths:

```bash
neurovault mcp-config opencode      # hermes | opencode | claude | pi | codex
```

| Harness | Where it goes | Shape |
|---|---|---|
| Hermes | `~/.hermes/config.yaml` | `mcp_servers.neurovault: {command, args, env}` |
| opencode v2 | `~/.config/opencode/opencode.json` | `mcp.servers.neurovault: {type: "local", command: [..], environment: {..}, protocol: "legacy"}` — `command` is an **array** and env is `environment`, not `mcpServers`/`env` |
| codex | `~/.codex/config.toml` | `[mcp_servers.neurovault]` with `command`, `args = [..]`, `env = { .. }` (or `codex mcp add neurovault -- python3 .../neurovault_mcp.py`) |
| claude | `~/.claude.json` (user) or project `.mcp.json` | `mcpServers.neurovault: {command, args, env}` |
| pi | `~/.pi/agent/mcp.json` | `mcpServers.neurovault: {command, args, env}` |

The three variables that matter: `NEUROVAULT_SOCK` (daemon socket; without it every search is the word-only
fallback), `NEUROVAULT_DB` (index file used for the fallback and for `neurovault_health`) and
`NEUROVAULT_ROOTS` (comma-separated vault folders `neurovault_read` may open). `NEUROVAULT_COLLECTIONS`
(`name=db,...`) turns on multi-collection search; an unknown collection name is an error, not a silent
redirect to `main`.

**The daemon.** `neurovault serve` keeps the model loaded and answers on a Unix socket, so each query skips
loading the model. `install.sh` also writes a systemd *user* unit for it. That step is untested outside the author's
machine; if it does not work, run `neurovault serve` yourself. Without the daemon the MCP server and plugin still
answer, keyword-only, labelled as degraded.

One daemon per socket: `serve` takes a lock on `<socket>.lock` and refuses to start when another daemon already
answers, so a stray `serve` can never steal the live socket (a stale socket from a crash is replaced). A clean stop (SIGTERM/SIGINT) removes the socket, and the accept loop keeps ticking so shutdown is honoured even if the signal lands on a worker thread. It handles
requests on a small worker pool (`VV_WORKERS`, 4), each worker with its own read-only database connection, so a
slow reranked query does not queue the others; if a request did wait in the queue, its answer ends with
`(queued N ms before this search)`. The socket is `0600` unless you set `VV_SOCK_MODE=660` for a shared group.

Each answer with hits starts with a confidence line so a caller can decide whether to spend more on it:

```
# confidence 0.62  gap 0.18
### Notes/home/network.md #4  (0.0411)
...
```

`confidence` is the best fused score among the returned hits divided by the best reachable score from the lists that actually returned hits (0–1, so it is comparable across k and pool sizes). A query answered by only one half (for example no keyword match) is normalised against that one list, so a single-half rank-1 hit can reach 1.0. `gap`
is the relative distance between the two best fused scores. The reranker may reorder the hits, but it
does not change either value. Treat them as an escalation trigger, not a verdict, and re-measure on
your own index: the cutoffs drift as the index grows. On the author's 172 questions (2026-12-18,
~71k chunks, many of them short mirrored facts) the top hit is wrong for 40% of them; `confidence < 0.4`
flags 30% of queries with 56% of the flagged set wrong (52% with the reranker on), and `confidence < 0.5`
flags two thirds of all queries. On the smaller index a week earlier the same cutoffs flagged 11% and
33% (74% and 54% wrong), so the signal has weakened (likely the many short, near-equal fact chunks added since). A small
`gap` (under 0.1) is a near-tie and barely moves the odds (43% wrong vs 40% overall).
`VV_CONF=0` hides the line; `python bench/conf_probe.py <index.db>` prints the same table for your
notes (set `VV_RERANKER` to calibrate that mode too).

## Configuration

Everything is an environment variable. Defaults are sensible; the `neurovault` command sets `VV_HOME` and `VV_DB` for you.

| Variable | Default | What it does |
|---|---|---|
| `VV_HOME` | `~/Neurovault` | Folder of notes to index |
| `VV_DB` | `~/.neurovault/index.db` (set by the installer) | The index file |
| `VV_RERANKER` | off | Cross-encoder model, e.g. `jinaai/jina-reranker-v1-turbo-en` |
| `VV_RERANK_N` | `10` | How many top hits the reranker re-reads |
| `VV_RERANK_CHARS` | `0` (off) | Send the reranker at most this many characters per hit, chosen around the query words (with the chunk's first line kept as a title/breadcrumb); `0` sends the full chunk text. Only the reranker input changes, never the returned hits |
| `VV_MODE` | `hybrid` | `fts` or `vec` switches one half off (for experiments) |
| `VV_MODEL`, `VV_DIM` | `BAAI/bge-small-en-v1.5`, `384` | Embedding model. `neurovault index` rebuilds automatically when the model changes; a mismatched index is refused for search, and the daemon must be restarted to use the new model |
| `VV_CHUNK`, `VV_OVERLAP` | `1000`, `200` | Chunk size in characters |
| `VV_RRF_K` | `8` | Rank-fusion constant; lower favours the top of each list |
| `VV_WEIGHT_HS`, `VV_WEIGHT_SESS`, `VV_WEIGHT_FACTS` | `0.6`, `0.85`, `1.0` | Ranking weight for machine-written folders |
| `VV_W_FTS`, `VV_W_VEC` | `1.0`, `1.0` | Per-list fusion weights for the keyword (BM25) and vector result lists; `0` drops a list from the fused score |
| `VV_WEIGHT_FACTS_FTS`, `VV_WEIGHT_FACTS_VEC` | `VV_WEIGHT_FACTS` | Per-list ranking weight for mirrored fact chunks (`HINDSIGHT/facts`), multiplied by `VV_FACT_WEIGHTS` per fact type. All four per-list weights must be finite and non-negative |
| `VV_STOP` | off | Drop filler words from the keyword half |
| `VV_FIELD` | on | Score notes whose title/path contains the question's words higher (`VV_FIELD=0` turns it off) |
| `VV_SKIP` | off | Extra private folders to never index, comma-separated (`VV_SKIP="Private/,Work/hr/"`) |
| `VV_WORKERS`, `VV_QUEUE_NOTICE_MS` | `4`, `25` | Daemon worker threads; report a request that waited this long in the queue |
| `VV_SOCK_MODE` | `600` | Socket permissions; `660` for a shared group |
| `VV_CONF` | on | `0` hides the `# confidence … gap …` first line of every answer |
| `VV_QPREFIX`, `VV_QPREFIX_MAXWORDS` | off, `0` | Instruction prefix for the query embedding only; with a word limit it applies to short questions only (measured: no gain) |
| `VV_FACT_WEIGHTS` | off | Per-fact-type multipliers, `observation=0.25,experience=0.5` (measured: loses hits, observations carry answers) |
| `VV_PATHCAP` | `0` (off) | Keep at most N chunks of one note in the top-k; mirror facts are exempt (measured: −1 without reranker, flat with it) |
| `VV_CRUMB`, `VV_ROWS` | `0`, `1` | Heading-aware chunks with breadcrumbs instead of fixed-size ones (needs a full re-chunk; measured: worse on hard table questions) and one extra chunk per table row (`column: value` pairs) |
| `VV_QUERY_LOG` | off (unset) | Opt-in **local-only** JSONL log of daemon `search` requests (one line per answered search, with `ts`, `coll`, `q`, `k`, `rerank`, `conf`, `gap`, `ms`, `paths`). Off by default; nothing is written when unset, and the file is created mode `0600` with no implicit parent directories. Never sent anywhere |
| `VV_QUERY_LOG_MAX` | `5000000` | Rotation size in bytes for `VV_QUERY_LOG` (rotates to `<path>.1` before the next append; local-only, only used when `VV_QUERY_LOG` is set) |
| `NEUROVAULT_QUERY_LOG` | off (unset) | Opt-in **local-only** JSONL log of successful MCP `neurovault_read` calls (one line with `ts`, `op: "read"`, `path`). Off by default; passed automatically by `neurovault mcp-config` only when `VV_QUERY_LOG` is set. Never sent anywhere |

`install.sh` honours `NV_PREFIX`, `NV_VAULT`, `NV_BIN`, `NV_HERMES_HOME`, `NV_NO_SYSTEMD=1`, `NV_NO_PLUGIN=1`, `NV_PLUGIN=1`
and `NV_PRESET=default|multilingual`. The preset chooses the embedding model written into the `neurovault`
wrapper *and* the daemon unit (`VV_MODEL`/`VV_DIM`), so a warm daemon uses the same model as the index.
For non-English notes set it before the first index. To switch later, re-run `install.sh` with the new
preset: it rewrites the wrapper and the unit, rebuilds the index, and restarts the daemon. If you change
`VV_MODEL`/`VV_DIM` by hand instead, update both the wrapper and the daemon unit, run `neurovault index`,
and restart the daemon — it refuses (instead of mis-searching) when the index no longer matches.

Never indexed: `Credentials/`, `.obsidian/`, `.git/`, `.trash/`, `_tools/`, `.neurovault/`.
Safety guard: if more than 20 files and over 20% of the indexed files vanish at once (wrong path,
unmounted drive), `neurovault index` stops instead of wiping the index. `VV_FORCE=1` overrides it.

## Optional: fact mirror

If a memory service writes short facts about you, `tools/sync_facts.py` mirrors them into the same index so
one search covers both your notes and those facts (run it from a timer, e.g. hourly). Choose the source with
`--source hindsight|honcho` or `NV_FACT_SOURCE` (default `hindsight`, so existing Hindsight timers keep
working unchanged). A fact source of `none` simply means not running the sync. The mirror speaks to
[Hindsight](https://github.com/vectorize-io/hindsight) (`HS_API_URL`, `HS_BANK`) or
[Honcho](https://github.com/plastic-labs/honcho):

| Variable | Default | What it does |
|---|---|---|
| `NV_FACT_SOURCE` | `hindsight` | Which adapter to run: `hindsight` or `honcho` |
| `HONCHO_URL` | `http://127.0.0.1:8000` | Honcho API base URL |
| `HONCHO_WORKSPACE` | — (required for Honcho) | Workspace whose conclusions are mirrored |
| `HONCHO_API_KEY` | unset | Optional bearer token; the `Authorization` header is sent only when set |
| `HONCHO_MIN_CHARS` | `30` | Skip Honcho conclusions shorter than this (counted in the sync state) |
| `HONCHO_INCLUDE_PEERS`, `HONCHO_EXCLUDE_PEERS` | unset | Comma-separated peer ids; keep only conclusions whose session includes a listed peer / drop sessions with any excluded peer (exclude wins; conclusions without a session are dropped when include is set) |

Honcho conclusions repeated by several observers in the same session with the same whitespace-normalised
content collapse into one fact (earliest `created_at`, union of `source_ids`), and peer routing fetches each
session's peers once. It refuses to run if the API reply looks truncated, so a flaky response cannot erase
your mirrored facts; its guard, updates, deletions and orphan sweep are scoped per source, so one provider
never touches the other's chunks. It writes vectors into the same index, so its `VV_MODEL`/`VV_DIM` must
match the index — update its unit too after a preset switch, or it refuses (safe failure, visible in the
journal). Switching model rebuilds the mirror on the next sync.

Each mirrored fact carries its type and date in its citation path and its text starts with `[type]`, so a
hit tells you what kind of memory it is and when it was written. Hindsight keeps the legacy layout
`HINDSIGHT/facts/observation/2026-12-09` (`…/experience/…`, `…/world/…`); provider-neutral sources use
`FACTS/<source>/<type>/<YYYY-MM-DD>`, e.g. Honcho's `FACTS/honcho/explicit/2026-12-18`. Facts already in an
older index are re-pathed in place by the next sync (no re-embedding: 42.8k facts in 6.7 s on the author's
mirror, then back to seconds). To delete every mirrored chunk and bookkeeping row of one source under the
writer lock (no API call), run `tools/sync_facts.py --drop hindsight` or `--drop honcho`; it prints the
number of chunks removed and leaves the other source untouched.

## Repository map

| Path | What |
|---|---|
| `neurovault/vaultvec.py` | The whole engine: indexing, search, daemon (one file) |
| `neurovault/__main__.py` | `python -m neurovault index\|search\|serve` |
| `install.sh`, `tools/templates/` | Installer, CLI wrapper, systemd unit |
| `plugin/neurovault/` | Hermes plugin |
| `mcp/neurovault_mcp.py` | MCP server |
| `tools/sync_facts.py` | Optional fact mirror |
| `bench/`, `bench/public/` | Public benchmark, distractor generator, paraphrase set, Dutch/French set, chart generator |
| `tests/` | Unit tests: front doors (plugin, MCP, fact sync) + engine (chunking, supersede, mass-delete guard, title boost, daemon, ranking knobs) |
| `.github/workflows/bench.yml` | CI: unit tests + easy/hard/para/Dutch-French with thresholds |

## Contributing

Issues and pull requests are welcome, especially macOS and Windows testing, more languages in the
Dutch/French set, and harder public benchmark questions. If you change ranking, show the before/after on `bench/public_bench.py`
and, ideally, on a set of your own questions.

## License

[MIT](LICENSE) © 2026 Kevin De Herdt