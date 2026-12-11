#!/bin/sh
# neurovault index | search "q" [-k N] | serve | stats
export VV_HOME="${VV_HOME:-@@VAULT@@}"
export VV_DB="${VV_DB:-@@PREFIX@@/index.db}"
exec env -u PYTHONPATH -u VIRTUAL_ENV @@PY@@ @@SRC@@/neurovault/vaultvec.py "$@"
