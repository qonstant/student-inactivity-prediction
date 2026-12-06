"""Validate the generated submission format and grouped validation output."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / '26-fall-stat-3612-group-project'
SUBMISSION = ROOT / 'results/submissions/neural_architecture_sweep/submission_128_20.csv'
OOF = ROOT / 'results/validation/neural_128_predictions.csv'
required = [DATA / 'train.csv', DATA / 'sample_submission.csv', SUBMISSION, OOF]
missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
if missing:
    raise SystemExit('Missing files: ' + ', '.join(missing) + '. Run make reproduce first.')
sample = pd.read_csv(DATA / 'sample_submission.csv')
train = pd.read_csv(DATA / 'train.csv')
submission = pd.read_csv(SUBMISSION)
oof = pd.read_csv(OOF)
if list(submission.columns) != list(sample.columns):
    raise SystemExit('Submission columns do not match the sample submission.')
if not submission.sample_id.equals(sample.sample_id) or submission.sample_id.duplicated().any():
    raise SystemExit('Submission identifiers do not match the sample submission in order.')
if not np.isfinite(submission.prediction).all() or not submission.prediction.between(0, 1).all():
    raise SystemExit('Submission probabilities must be finite and between 0 and 1.')
oof = oof[oof.architecture.astype(str).eq('128') & oof.weight.eq(20)]
if oof.sample_id.duplicated().any() or len(oof) != len(train):
    raise SystemExit('Grouped validation predictions must contain one row per training record.')
aligned = train[['sample_id', 'target']].merge(oof[['sample_id', 'target', 'prediction']],
    on='sample_id', how='left', validate='one_to_one', suffixes=('_train', '_oof'))
if aligned.prediction.isna().any() or not aligned.target_train.equals(aligned.target_oof):
    raise SystemExit('Grouped validation predictions or labels do not match training rows.')
print(f'Submission validated: {len(submission):,} rows.')
print(f'Grouped validation log loss: {log_loss(aligned.target_train, aligned.prediction):.6f}')
print(f'Submission file: {SUBMISSION.relative_to(ROOT)}')
