"""Compare personal study rhythm features using training data only."""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from run_feature_pca_experiments import (COMPETITION_DIR, VALIDATION_DIR, CATEGORICAL_COLUMNS, CATBOOST_PARAMETERS, CATBOOST_SEEDS, load_feature_helpers, make_logistic_pipeline)

build, prepare = load_feature_helpers()
train = pd.read_csv(COMPETITION_DIR / 'train.csv')
test = pd.read_csv(COMPETITION_DIR / 'test.csv')
main = pd.concat([train.drop(columns='target'), test], ignore_index=True)
events = pd.read_parquet(COMPETITION_DIR / 'vle_events.parquet')
assessments = pd.read_parquet(COMPETITION_DIR / 'past_assessments.parquet')
features = build(main, events, assessments)
features['target'] = features.sample_id.map(train.set_index('sample_id').target)
daily = events[events.day.between(0, 28)].groupby(['sample_id', 'day']).clicks.sum().unstack(fill_value=0).reindex(index=features.sample_id, columns=range(29), fill_value=0).fillna(0).to_numpy() > 0
rhythm = []
for row in daily:
    early = np.flatnonzero(row[:22])
    gaps = np.diff(early)
    last = np.flatnonzero(row)[-1] if row.any() else -1
    current_gap = 28 - last
    median = np.median(gaps) if len(gaps) else np.nan
    counts = np.array([row[:22][np.arange(22) % 7 == day].sum() for day in range(7)])
    missed = sum(counts[day % 7] >= 2 for day in range(last + 1, 29)) if last >= 0 else 0
    rhythm.append([median, len(gaps), int(len(gaps) < 2), current_gap - median, missed, *counts])
cols = ['rhythm_median_gap', 'rhythm_gap_count', 'rhythm_little_history', 'rhythm_gap_difference', 'rhythm_missed_days'] + [f'rhythm_day_{i}' for i in range(7)]
base = prepare(features, CATEGORICAL_COLUMNS)
extra = base.copy()
extra[cols] = pd.DataFrame(rhythm, index=extra.index).fillna(-999)

train_mask = features.target.notna()
X_train = extra.loc[train_mask]
X_test = extra.loc[~train_mask]
y = features.loc[train_mask, 'target'].astype(int)
numeric = [column for column in extra if column not in CATEGORICAL_COLUMNS]
logistic = make_logistic_pipeline(numeric, CATEGORICAL_COLUMNS)
logistic.fit(X_train, y)
predictions = []
for seed, iterations in CATBOOST_SEEDS:
    model = CatBoostClassifier(iterations=iterations, random_seed=seed, **CATBOOST_PARAMETERS)
    model.fit(X_train, y, cat_features=CATEGORICAL_COLUMNS)
    predictions.append(model.predict_proba(X_test)[:, 1])
probability = np.clip(0.75 * np.mean(predictions, axis=0) + 0.25 * logistic.predict_proba(X_test)[:, 1], 1e-6, 1 - 1e-6)
submission = pd.DataFrame({'sample_id': features.loc[~train_mask, 'sample_id'], 'prediction': probability})
template = pd.read_csv(COMPETITION_DIR / 'sample_submission.csv')
assert submission.sample_id.reset_index(drop=True).equals(template.sample_id)
assert np.isfinite(probability).all()
path = COMPETITION_DIR.parent / 'results' / 'submissions' / 'submission_rhythm_blend.csv'
submission.to_csv(path, index=False)
print(f'Saved {len(submission)} predictions to {path}')
