#!/bin/sh
# Neurovault installer: venv + deps, vault folder, `neurovault` command, optional systemd user daemon.
# Env: NV_PREFIX (default ~/.neurovault) NV_VAULT (default ~/Neurovault) NV_BIN (default ~/.local/bin)
#      NV_NO_SYSTEMD=1 skip daemon unit   NV_HERMES_HOME (default ~/.hermes) plugin target
#      NV_NO_PLUGIN=1 skip plugin   NV_PLUGIN=1 install it even if another vault_search tool exists
#      NV_PRESET=default|multilingual  embedding model written into the wrapper (default: English bge-small)
set -eu
SRC=$(cd "$(dirname "$0")" && pwd)
# Never inherit an existing installation's engine env: it would point index at someone else's DB.
unset VV_DB VV_HOME VV_VAULT VV_VAULTS VV_SOCK VV_COLLECTIONS VV_RERANKER VV_WEIGHT_FACTS VV_WEIGHT_HS VV_WEIGHT_SESS VV_MODEL VV_DIM 2>/dev/null || true
NV_PREFIX=${NV_PREFIX:-$HOME/.neurovault}; NV_VAULT=${NV_VAULT:-$HOME/Neurovault}
NV_BIN=${NV_BIN:-$HOME/.local/bin}; NV_HERMES_HOME=${NV_HERMES_HOME:-$HOME/.hermes}
case "${NV_PRESET:-default}" in
  default)      DEF_MODEL=BAAI/bge-small-en-v1.5; DEF_DIM=384 ;;
  multilingual) DEF_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2; DEF_DIM=384 ;;
  *) echo "unknown NV_PRESET=$NV_PRESET (use default or multilingual)" >&2; exit 1 ;;
esac
NV_MODEL=${NV_MODEL:-$DEF_MODEL}; NV_DIM=${NV_DIM:-$DEF_DIM}
mkdir -p "$NV_PREFIX" "$NV_VAULT" "$NV_BIN"
if [ ! -x "$NV_PREFIX/venv/bin/python" ]; then
  if command -v uv >/dev/null; then uv venv -q "$NV_PREFIX/venv"
  else python3 -m venv "$NV_PREFIX/venv" || { echo "need python3-venv (apt install python3-venv) or uv"; exit 1; }; fi
fi
if command -v uv >/dev/null; then uv pip install -q --python "$NV_PREFIX/venv/bin/python" --upgrade fastembed sqlite-vec
else "$NV_PREFIX/venv/bin/pip" install -q --upgrade fastembed sqlite-vec; fi
sub() { sed -e "s#@@SRC@@#$SRC#g" -e "s#@@PREFIX@@#$NV_PREFIX#g" -e "s#@@VAULT@@#$NV_VAULT#g" -e "s#@@PY@@#$NV_PREFIX/venv/bin/python#g" -e "s#@@MODEL@@#$NV_MODEL#g" -e "s#@@DIM@@#$NV_DIM#g" "$1"; }
sub "$SRC/tools/templates/neurovault.sh" > "$NV_BIN/neurovault"; chmod +x "$NV_BIN/neurovault"
# Hermes plugin: only when asked for (NV_PLUGIN=1) or when no other plugin provides the same
# neurovault_search tool, so a machine that already has one does not end up with duplicates.
if [ -z "${NV_NO_PLUGIN:-}" ]; then
  other=$(grep -rls 'neurovault_search' "$NV_HERMES_HOME/plugins" --include=plugin.yaml 2>/dev/null | grep -v '/plugins/neurovault/plugin.yaml' || true)
  if [ "${NV_PLUGIN:-0}" = 1 ] || [ -z "$other" ]; then
    mkdir -p "$NV_HERMES_HOME/plugins"; rm -rf "$NV_HERMES_HOME/plugins/neurovault"
    cp -r "$SRC/plugin/neurovault" "$NV_HERMES_HOME/plugins/neurovault"
    echo "Hermes plugin installed at $NV_HERMES_HOME/plugins/neurovault"
    if command -v hermes >/dev/null 2>&1; then
      hermes config set plugins.entries.neurovault.settings.socket "$NV_PREFIX/index.db.sock" >/dev/null 2>&1 || true
      hermes config set plugins.entries.neurovault.settings.db "$NV_PREFIX/index.db" >/dev/null 2>&1 || true
      hermes config set plugins.entries.neurovault.settings.collection main >/dev/null 2>&1 || true
      hermes plugins enable neurovault >/dev/null 2>&1 || true
    else
      echo "Next: enable the plugin and set socket=$NV_PREFIX/index.db.sock, db=$NV_PREFIX/index.db in Hermes (Settings -> neurovault, or 'hermes plugins enable neurovault')."
    fi
  else
    echo "Hermes plugin skipped: $other already provides a neurovault_search tool (set NV_PLUGIN=1 to force)"
  fi
fi
[ -z "$(ls -A "$NV_VAULT" 2>/dev/null)" ] && printf '# Welcome\nDrop Markdown notes in this folder; `neurovault index` makes them searchable.\n' > "$NV_VAULT/Welcome.md"
echo "Indexing $NV_VAULT (first run downloads the embedding model; a large vault can take several minutes)..."
"$NV_BIN/neurovault" index
# Start the warm daemon only after the index exists, so it warms up on a correctly-stamped DB.
# A daemon that cached an empty DB would answer queries with the wrong model until restarted.
if [ -z "${NV_NO_SYSTEMD:-}" ] && command -v systemctl >/dev/null; then
  U=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user; mkdir -p "$U"
  sub "$SRC/tools/templates/neurovault-daemon.service" > "$U/neurovault-daemon.service"
  # `restart` (not `enable --now`) also replaces a daemon left over from an earlier install, so it
  # never keeps serving with the previous preset's model.
  systemctl --user daemon-reload && systemctl --user enable neurovault-daemon.service \
    && systemctl --user restart neurovault-daemon.service || echo "systemd user unit written; start it manually"
fi
echo "Installed. Try: neurovault search \"welcome\"   (vault: $NV_VAULT)"
