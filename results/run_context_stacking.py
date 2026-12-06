"""Nested group-disjoint evaluation of calibration, MLP stacking and corrections."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from catboost import CatBoostClassifier
from run_feature_pca_experiments import (
    COMPETITION_DIR, VALIDATION_DIR, CATEGORICAL_COLUMNS,
    CATBOOST_PARAMETERS, CATBOOST_SEEDS, make_logistic_pipeline,
)

# Reuse the submission's feature construction without executing model training.
source = Path(__file__).with_name('train_rhythm_submission.py').read_text()
namespace = {'__file__': str(Path(__file__).with_name('train_rhythm_submission.py'))}
exec(compile(source.split('train_mask = features.target.notna()')[0], 'rhythm_features', 'exec'), namespace)
features = namespace['features']
matrix = namespace['extra']
mask = features.target.notna()
X = matrix.loc[mask].drop(columns=['presentation']).reset_index(drop=True)
X_test = matrix.loc[~mask].drop(columns=['presentation']).reset_index(drop=True)
CATEGORICAL_COLUMNS = [column for column in CATEGORICAL_COLUMNS if column != 'presentation']
y = features.loc[mask, 'target'].astype(int).to_numpy()
groups = features.loc[mask, 'student_group'].to_numpy()
presentations = features.loc[mask, 'presentation'].reset_index(drop=True)
numeric = [c for c in X if c not in CATEGORICAL_COLUMNS]
context_columns = ['days_since_last_activity', 'active_days_total', 'assessment_count']

def base_predictions(fit, valid_X):
    xfit, target = X.iloc[fit], y[fit]
    logistic = make_logistic_pipeline(numeric, CATEGORICAL_COLUMNS)
    logistic.fit(xfit, target)
    cats = []
    for seed, iterations in CATBOOST_SEEDS:
        params = dict(CATBOOST_PARAMETERS)
        params['thread_count'] = 4
        model = CatBoostClassifier(iterations=iterations, random_seed=seed, **params)
        model.fit(xfit, target, cat_features=CATEGORICAL_COLUMNS)
        cats.append(model.predict_proba(valid_X)[:, 1])
    prep = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_COLUMNS),
        ('num', StandardScaler(), numeric),
    ])
    mlp = make_pipeline(prep, MLPClassifier(hidden_layer_sizes=(128, 32), alpha=5,
        max_iter=100, learning_rate_init=0.0005, random_state=3612, early_stopping=False))
    mlp.fit(xfit, target)
    return np.column_stack([np.mean(cats, axis=0), logistic.predict_proba(valid_X)[:, 1],
                            mlp.predict_proba(valid_X)[:, 1]])

def train_meta(base, inputs, target):
    blend = .75 * base[:, 0] + .25 * base[:, 1]
    z = logit(np.clip(base, 1e-6, 1-1e-6))
    blend_logit = logit(np.clip(blend, 1e-6, 1-1e-6))
    calibrator = LogisticRegression(C=1, max_iter=1000).fit(blend_logit[:, None], target)
    stack = LogisticRegression(C=0.1, max_iter=1000).fit(z, target)
    context = inputs[context_columns].replace(-999, np.nan)
    medians = context.median().fillna(0)
    context = context.fillna(medians)
    scaler = StandardScaler().fit(context)
    context_scaled = scaler.transform(context)
    # Penalized log-odds correction with the baseline logit held as an offset.
    def objective(beta):
        eta = blend_logit + beta[0] + context_scaled @ beta[1:]
        loss = np.logaddexp(0, eta).sum() - target @ eta
        return loss + 50 * (beta[1:] @ beta[1:]) + 5 * beta[0] ** 2
    fit = minimize(objective, np.zeros(1 + len(context_columns)), method='BFGS')
    if not fit.success and np.linalg.norm(fit.jac) > 0.01:
        raise RuntimeError(fit.message)
    module_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    module_values = module_encoder.fit_transform(inputs[['module']])
    context_stack = LogisticRegression(C=0.05, max_iter=1000).fit(
        np.column_stack([z, context_scaled, module_values]), target)
    return calibrator, stack, (medians, scaler, fit.x), (module_encoder, context_stack)

def evaluate_meta(base, inputs, fitted):
    cal, stack, (medians, scaler, beta), (module_encoder, context_stack) = fitted
    blend = .75 * base[:, 0] + .25 * base[:, 1]
    blend_logit = logit(np.clip(blend, 1e-6, 1-1e-6))
    z = logit(np.clip(base, 1e-6, 1-1e-6))
    context = inputs[context_columns].replace(-999, np.nan).fillna(medians)
    return {
        'rhythm_baseline': blend,
        'mlp': base[:, 2],
        'mlp_fixed_blend': .9 * blend + .1 * base[:, 2],
        'calibrated': cal.predict_proba(blend_logit[:, None])[:, 1],
        'stacked': stack.predict_proba(z)[:, 1],
        'residual': expit(blend_logit + beta[0] + scaler.transform(context) @ beta[1:]),
        'context_stacked': context_stack.predict_proba(np.column_stack(
            [z, scaler.transform(context), module_encoder.transform(inputs[['module']])]))[:, 1],
    }

splits = [(f'fold_{i}', a, b) for i, (a, b) in enumerate(GroupKFold(n_splits=3).split(X, y, groups), 1)]
for name in ['2013J', '2014B']:
    valid = np.flatnonzero(presentations.eq(name))
    fit = np.flatnonzero(~np.isin(groups, groups[valid]))
    splits.append((name, fit, valid))

records = []
for name, outer_fit, outer_valid in splits:
    inner_predictions = np.zeros((len(outer_fit), 3))
    for inner_number, (a, b) in enumerate(GroupKFold(n_splits=3).split(X.iloc[outer_fit], y[outer_fit], groups[outer_fit]), 1):
        assert not set(groups[outer_fit[a]]) & set(groups[outer_fit[b]])
        inner_predictions[b] = base_predictions(outer_fit[a], X.iloc[outer_fit[b]])
        print(name, 'inner', inner_number, flush=True)
    meta = train_meta(inner_predictions, X.iloc[outer_fit], y[outer_fit])
    valid_X = X_test if outer_valid is None else X.iloc[outer_valid]
    base = base_predictions(outer_fit, valid_X)
    predictions = evaluate_meta(base, valid_X, meta)
    if outer_valid is None:
        ids = features.loc[~mask, 'sample_id'].reset_index(drop=True)
        template = pd.read_csv(COMPETITION_DIR / 'sample_submission.csv')
        assert ids.equals(template.sample_id)
        for model, probability in predictions.items():
            path = COMPETITION_DIR.parent / 'results' / 'submissions' / f'submission_nested_{model}.csv'
            pd.DataFrame({'sample_id': ids, 'prediction': np.clip(probability, 1e-6, 1-1e-6)}).to_csv(path, index=False)
        continue
    assert not set(groups[outer_fit]) & set(groups[outer_valid])
    for model, probability in predictions.items():
        probability = np.clip(probability, 1e-6, 1-1e-6)
        print(name, model, log_loss(y[outer_valid], probability), flush=True)
        records.extend({'split': name, 'model': model, 'sample_id': features.loc[mask, 'sample_id'].iloc[idx],
                        'target': y[idx], 'prediction': pred}
                       for idx, pred in zip(outer_valid, probability))
    pd.DataFrame(records).to_csv(VALIDATION_DIR / 'context_stacking_predictions.csv', index=False)
