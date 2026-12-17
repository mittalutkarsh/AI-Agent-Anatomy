#!/bin/sh
set -eu
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME
python3.12 -c 'import os,sys; p=os.path.realpath(sys.executable); os.execv(p,[p,"-m","venv",".venv"])' 
.venv/bin/python -m pip --isolated --disable-pip-version-check install --no-index --find-links wheelhouse --require-hashes -r requirements.lock
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B article/v2/reproduce.py
