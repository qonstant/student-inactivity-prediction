"""Check that the supplied files needed to reproduce the model are present."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / '26-fall-stat-3612-group-project'
NAMES = ['train.csv', 'test.csv', 'sample_submission.csv', 'vle_events.parquet', 'past_assessments.parquet']
missing = [name for name in NAMES if not (DATA / name).is_file()]
if missing:
    raise SystemExit(f"Missing files in {DATA}: {', '.join(missing)}")
print(f'All {len(NAMES)} competition input files are present.')
