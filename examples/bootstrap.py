"""Locate the checkout or extracted reproduction bundle; no network or API keys."""
from pathlib import Path
import sys
import os

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'experiments/incident_agent').is_dir())
if (ROOT/'tokenizer-cache').is_dir():
    os.environ['TIKTOKEN_CACHE_DIR']=str(ROOT/'tokenizer-cache')
sys.path[:0] = [str(ROOT/'article/v2'), str(ROOT/'experiments'), str(ROOT/'article/runtime')]
FIXTURES = ROOT/'experiments/fixtures/incident_alpha'
