from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures" / "incident_alpha"
OUT = ROOT / "out"
OUT.mkdir(parents=True, exist_ok=True)