#!/bin/sh
# Neurovault installer: venv + deps, vault folder, `neurovault` command, optional systemd user daemon.
# Env: NV_PREFIX (default ~/.neurovault) NV_VAULT (default ~/Neurovault) NV_BIN (default ~/.local/bin)
#      NV_NO_SYSTEMD=1 skip daemon unit   NV_HERMES_HOME (default ~/.hermes) plugin target; NV_NO_PLUGIN=1 skip
set -eu
SRC=$(cd "$(dirname "$0")" && pwd)
# Never inherit an existing installation's engine env: it would point index at someone else's DB.
unset VV_DB VV_HOME VV_VAULT VV_VAULTS VV_SOCK VV_COLLECTIONS VV_RERANKER VV_WEIGHT_FACTS VV_WEIGHT_HS VV_WEIGHT_SESS VV_MODEL 2>/dev/null || true
NV_PREFIX=${NV_PREFIX:-$HOME/.neurovault}; NV_VAULT=${NV_VAULT:-$HOME/Neurovault}
NV_BIN=${NV_BIN:-$HOME/.local/bin}; NV_HERMES_HOME=${NV_HERMES_HOME:-$HOME/.hermes}
mkdir -p "$NV_PREFIX" "$NV_VAULT" "$NV_BIN"
if [ ! -x "$NV_PREFIX/venv/bin/python" ]; then
  if command -v uv >/dev/null; then uv venv -q "$NV_PREFIX/venv"
  else python3 -m venv "$NV_PREFIX/venv" || { echo "need python3-venv (apt install python3-venv) or uv"; exit 1; }; fi
fi
if command -v uv >/dev/null; then uv pip install -q --python "$NV_PREFIX/venv/bin/python" --upgrade fastembed sqlite-vec
else "$NV_PREFIX/venv/bin/pip" install -q --upgrade fastembed sqlite-vec; fi
sub() { sed -e "s#@@SRC@@#$SRC#g" -e "s#@@PREFIX@@#$NV_PREFIX#g" -e "s#@@VAULT@@#$NV_VAULT#g" -e "s#@@PY@@#$NV_PREFIX/venv/bin/python#g" "$1"; }
sub "$SRC/tools/templates/neurovault.sh" > "$NV_BIN/neurovault"; chmod +x "$NV_BIN/neurovault"
if [ -z "${NV_NO_PLUGIN:-}" ]; then
  mkdir -p "$NV_HERMES_HOME/plugins"; rm -rf "$NV_HERMES_HOME/plugins/neurovault"
  cp -r "$SRC/plugin/neurovault" "$NV_HERMES_HOME/plugins/neurovault"
fi
if [ -z "${NV_NO_SYSTEMD:-}" ] && command -v systemctl >/dev/null; then
  U=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user; mkdir -p "$U"
  sub "$SRC/tools/templates/neurovault-daemon.service" > "$U/neurovault-daemon.service"
  systemctl --user daemon-reload && systemctl --user enable --now neurovault-daemon.service || echo "systemd user unit written; start it manually"
fi
[ -z "$(ls -A "$NV_VAULT" 2>/dev/null)" ] && printf '# Welcome\nDrop Markdown notes in this folder; `neurovault index` makes them searchable.\n' > "$NV_VAULT/Welcome.md"
"$NV_BIN/neurovault" index
echo "Installed. Try: neurovault search \"welcome\"   (vault: $NV_VAULT)"
