#!/bin/sh
# neurovault index | search "q" [-k N] | serve | stats
export VV_HOME="${VV_HOME:-@@VAULT@@}"
export VV_DB="${VV_DB:-@@PREFIX@@/index.db}"
export VV_MODEL="${VV_MODEL:-@@MODEL@@}"
export VV_DIM="${VV_DIM:-@@DIM@@}"
exec env -u PYTHONPATH -u VIRTUAL_ENV @@PY@@ @@SRC@@/neurovault/vaultvec.py "$@"
