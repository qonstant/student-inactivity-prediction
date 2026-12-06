"""Compare feature groups and PCA using group-disjoint CV on train.csv only."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
COMPETITION_DIR = ROOT / "26-fall-stat-3612-group-project"
VALIDATION_DIR = ROOT / "results" / "validation"
SUMMARY_PATH = VALIDATION_DIR / "feature_pca_cv_results.csv"
FOLD_PATH = VALIDATION_DIR / "feature_pca_cv_fold_scores.csv"

CATEGORICAL_COLUMNS = [
    "module",
    "presentation",
    "age_band",
    "highest_education",
    "registration_day_bin",
]
CATEGORICAL_BASE = [
    "module",
    "presentation",
    "age_band",
    "highest_education",
]
BASE_NUMERIC = [
    "registration_day",
    "previous_attempts",
    "studied_credits",
]
CATBOOST_SEEDS = [(3612, 200), (1507, 220), (2026, 240)]
FOLD_COUNT = 3
PCA_COMPONENTS = [10, 30, 60]
CATBOOST_PARAMETERS = {
    "depth": 7,
    "learning_rate": 0.03,
    "l2_leaf_reg": 20,
    "random_strength": 0.7,
    "loss_function": "Logloss",
    "verbose": False,
    "allow_writing_files": False,
    "thread_count": -1,
}


def load_feature_helpers() -> tuple[object, object]:
    """Load feature helpers without executing final submission training."""
    source_path = ROOT / "train_final_model.py"
    module = ast.parse(source_path.read_text())
    helpers = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"build_features", "prepare_model_data"}
    ]
    if {node.name for node in helpers} != {
        "build_features",
        "prepare_model_data",
    }:
        raise RuntimeError(f"Could not load feature helpers from {source_path}.")
    helper_module = ast.Module(
        body=[
            ast.Import(names=[ast.alias(name="numpy", asname="np")]),
            ast.ImportFrom(
                module="pathlib",
                names=[ast.alias(name="Path")],
                level=0,
            ),
            *helpers,
        ],
        type_ignores=[],
    )
    namespace: dict[str, object] = {"pd": pd}
    exec(
        compile(ast.fix_missing_locations(helper_module), str(source_path), "exec"),
        namespace,
    )
    return namespace["build_features"], namespace["prepare_model_data"]


def add_temporal_features(
    feature_frame: pd.DataFrame, events: pd.DataFrame
) -> pd.DataFrame:
    """Add deterministic early-click trajectory summaries from days 0-28."""
    daily = (
        events.groupby(["sample_id", "day"]).clicks.sum()
        .unstack(fill_value=0)
        .reindex(columns=range(29), fill_value=0)
    )
    values = daily.to_numpy(dtype=float)
    log_values = np.log1p(values)
    result = pd.DataFrame(index=daily.index)

    for name, start, end in [
        ("early", 0, 13),
        ("middle", 7, 20),
        ("late", 14, 28),
        ("full", 0, 28),
    ]:
        indices = np.arange(start, end + 1)
        x = indices - indices.mean()
        y = log_values[:, start : end + 1]
        result[f"trend_{name}"] = (
            (y - y.mean(axis=1, keepdims=True)) @ x
        ) / np.square(x).sum()

    result["trend_click_change_recent"] = (
        np.log1p(values[:, 22:29].sum(axis=1))
        - np.log1p(values[:, 15:22].sum(axis=1))
    )
    active = values > 0
    result["active_days_last_7"] = active[:, 22:29].sum(axis=1)
    result["trailing_inactive_days"] = (
        np.where(active[:, ::-1].any(axis=1), active[:, ::-1].argmax(axis=1), 29)
    )
    inactive = ~active
    longest_streak = np.zeros(len(values), dtype=int)
    current_streak = np.zeros(len(values), dtype=int)
    for day_index in range(29):
        current_streak = np.where(
            inactive[:, day_index], current_streak + 1, 0
        )
        longest_streak = np.maximum(longest_streak, current_streak)
    result["longest_inactive_streak"] = longest_streak

    result.index.name = "sample_id"
    return feature_frame.merge(
        result.reset_index(),
        on="sample_id",
        how="left",
        validate="one_to_one",
    )


def make_feature_sets(columns: list[str]) -> dict[str, list[str]]:
    temporal_columns = [
        column
        for column in columns
        if column.startswith("trend_")
        or column
        in {
            "active_days_last_7",
            "trailing_inactive_days",
            "longest_inactive_streak",
        }
    ]
    baseline_columns = [
        column for column in columns if column not in temporal_columns
    ]
    metadata = [
        column
        for column in baseline_columns
        if column in {
            *CATEGORICAL_COLUMNS,
            "registration_day",
            "previous_attempts",
            "studied_credits",
        }
    ]
    daily = [
        column
        for column in baseline_columns
        if column.startswith(("clicks_day_", "active_day_"))
    ]
    content = [
        column for column in baseline_columns if column.startswith("content_")
    ]
    assessment = [
        column
        for column in baseline_columns
        if column.startswith(("assessment_", "TMA_", "CMA_"))
        or column in {
            "due_mean",
            "submitted_mean",
            "lateness_mean",
            "lateness_min",
            "late_count",
            "early_count",
        }
    ]
    trends = temporal_columns
    daily_features = daily + [
        column
        for column in baseline_columns
        if column.startswith(
            (
                "week",
                "early_",
                "late_",
                "recent_",
                "total_",
                "active_days_",
                "max_",
                "click_std",
                "last_active_day",
                "first_active_day",
                "days_since_last_activity",
                "late_to_early_ratio",
                "recent_to_previous_ratio",
                "event_rows",
                "content_types_used",
                "recent_content_types",
            )
        )
        and column not in daily
    ]
    without_assessment = [
        column for column in baseline_columns if column not in assessment
    ]
    without_content = [
        column for column in baseline_columns if column not in content
    ]
    metadata_daily = metadata + daily
    metadata_aggregated = metadata + [
        column for column in daily_features if column not in daily
    ]
    metadata_activity_no_daily = metadata + [
        column
        for column in daily_features
        if column not in daily and not column.startswith("content_")
    ]
    feature_sets = {
        "full_baseline": baseline_columns,
        "without_assessment_features": without_assessment,
        "without_content_type_features": without_content,
        "metadata_and_daily_activity": metadata_daily,
        "metadata_and_aggregated_activity": metadata_aggregated,
        "metadata_only": metadata,
        "full_plus_temporal_features": baseline_columns + trends,
    }
    return {
        name: list(dict.fromkeys(feature_columns))
        for name, feature_columns in feature_sets.items()
    }


def make_logistic_pipeline(
    numeric_columns: list[str],
    categorical_columns: list[str],
    *,
    n_components: int | None = None,
) -> object:
    numeric_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ]
    if n_components is not None:
        numeric_steps.append(("pca", PCA(n_components=n_components, svd_solver="full")))
    numeric_pipeline = make_pipeline_from_steps(numeric_steps)
    preprocessor = ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns,
            ),
            ("numeric", numeric_pipeline, numeric_columns),
        ]
    )
    return make_pipeline(
        preprocessor,
        LogisticRegression(C=0.25, max_iter=2000),
    )


def make_pipeline_from_steps(steps: list[tuple[str, object]]) -> object:
    from sklearn.pipeline import Pipeline

    return Pipeline(steps)


def numeric_pca_fit_transform(
    X_fit: pd.DataFrame,
    X_valid: pd.DataFrame,
    numeric_columns: list[str],
    n_components: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pipeline = make_pipeline_from_steps(
        [
            (
                "imputer",
                SimpleImputer(strategy="median", keep_empty_features=True),
            ),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=n_components, svd_solver="full")),
        ]
    )
    fit_components = pipeline.fit_transform(X_fit[numeric_columns])
    valid_components = pipeline.transform(X_valid[numeric_columns])
    component_columns = [
        f"pca_component_{index + 1}" for index in range(n_components)
    ]
    fit_pca = pd.DataFrame(fit_components, columns=component_columns, index=X_fit.index)
    valid_pca = pd.DataFrame(
        valid_components,
        columns=component_columns,
        index=X_valid.index,
    )
    for column in CATEGORICAL_COLUMNS:
        if column in X_fit:
            fit_pca[column] = X_fit[column]
            valid_pca[column] = X_valid[column]
    return fit_pca, valid_pca


def add_result(
    results: list[dict[str, object]],
    fold_scores: list[dict[str, object]],
    *,
    experiment: str,
    model: str,
    y: np.ndarray,
    oof_probability: np.ndarray,
    fold_probabilities: list[tuple[np.ndarray, np.ndarray]],
    feature_count: int,
    n_components: int | None = None,
) -> None:
    probability = np.clip(oof_probability, 1e-6, 1 - 1e-6)
    score = float(log_loss(y, probability, labels=[0, 1]))
    results.append(
        {
            "experiment": experiment,
            "model": model,
            "n_features": feature_count,
            "pca_components": n_components,
            "n": len(y),
            "grouped_oof_log_loss": score,
        }
    )
    for fold_number, (validation_indices, fold_probability) in enumerate(
        fold_probabilities,
        start=1,
    ):
        fold_scores.append(
            {
                "experiment": experiment,
                "model": model,
                "fold": fold_number,
                "n_features": feature_count,
                "pca_components": n_components,
                "n": len(validation_indices),
                "positive_rate": float(y[validation_indices].mean()),
                "log_loss": float(
                    log_loss(
                        y[validation_indices],
                        np.clip(fold_probability, 1e-6, 1 - 1e-6),
                        labels=[0, 1],
                    )
                ),
            }
        )


def main() -> None:
    build_features, prepare_model_data = load_feature_helpers()
    train = pd.read_csv(COMPETITION_DIR / "train.csv")
    events = pd.read_parquet(COMPETITION_DIR / "vle_events.parquet")
    assessments = pd.read_parquet(COMPETITION_DIR / "past_assessments.parquet")

    features = build_features(train.drop(columns="target"), events, assessments)
    features["target"] = train.set_index("sample_id").target.reindex(
        features.sample_id
    ).to_numpy()
    features = features.reset_index(drop=True)
    extended_features = add_temporal_features(features, events)
    extended_features = extended_features.reset_index(drop=True)
    y = features.target.astype(int).to_numpy()
    groups = features.student_group.to_numpy()

    categorical_columns = [
        column for column in CATEGORICAL_COLUMNS if column in features.columns
    ]
    baseline_X = prepare_model_data(features, categorical_columns)
    X = prepare_model_data(extended_features, categorical_columns)
    feature_columns = list(X.columns)
    feature_sets = make_feature_sets(feature_columns)
    folds = list(
        GroupKFold(n_splits=FOLD_COUNT).split(
            baseline_X,
            y,
            groups=groups,
        )
    )

    results: list[dict[str, object]] = []
    fold_scores: list[dict[str, object]] = []
    oof_by_model: dict[str, np.ndarray] = {}
    fold_probabilities_by_model: dict[
        str, list[tuple[np.ndarray, np.ndarray]]
    ] = {}

    for set_name, columns in feature_sets.items():
        set_cats = [column for column in categorical_columns if column in columns]
        set_numeric = [column for column in columns if column not in set_cats]
        catboost_oof = np.zeros(len(y), dtype=float)
        logistic_oof = np.zeros(len(y), dtype=float)
        catboost_fold_probabilities: list[tuple[np.ndarray, np.ndarray]] = []
        logistic_fold_probabilities: list[tuple[np.ndarray, np.ndarray]] = []

        for fold_index, (fit_indices, valid_indices) in enumerate(folds, start=1):
            X_fit = X.iloc[fit_indices][columns]
            X_valid = X.iloc[valid_indices][columns]

            logistic = make_logistic_pipeline(set_numeric, set_cats)
            logistic.fit(X_fit, y[fit_indices])
            logistic_probability = logistic.predict_proba(X_valid)[:, 1]
            logistic_oof[valid_indices] = logistic_probability
            logistic_fold_probabilities.append(
                (valid_indices, logistic_probability)
            )

            catboost_predictions = []
            for seed, iterations in CATBOOST_SEEDS:
                catboost = CatBoostClassifier(
                    iterations=iterations,
                    random_seed=seed,
                    **CATBOOST_PARAMETERS,
                )
                catboost.fit(
                    X_fit,
                    y[fit_indices],
                    cat_features=set_cats,
                )
                catboost_predictions.append(
                    catboost.predict_proba(X_valid)[:, 1]
                )
            catboost_probability = np.mean(catboost_predictions, axis=0)
            catboost_oof[valid_indices] = catboost_probability
            catboost_fold_probabilities.append(
                (valid_indices, catboost_probability)
            )
            print(f"{set_name}: completed fold {fold_index}/{FOLD_COUNT}")

        oof_by_model[f"{set_name}/CatBoost"] = catboost_oof
        oof_by_model[f"{set_name}/Logistic"] = logistic_oof
        fold_probabilities_by_model[f"{set_name}/CatBoost"] = (
            catboost_fold_probabilities
        )
        fold_probabilities_by_model[f"{set_name}/Logistic"] = (
            logistic_fold_probabilities
        )
        add_result(
            results,
            fold_scores,
            experiment=set_name,
            model="CatBoost seed ensemble",
            y=y,
            oof_probability=catboost_oof,
            fold_probabilities=catboost_fold_probabilities,
            feature_count=len(columns),
        )
        add_result(
            results,
            fold_scores,
            experiment=set_name,
            model="Logistic regression",
            y=y,
            oof_probability=logistic_oof,
            fold_probabilities=logistic_fold_probabilities,
            feature_count=len(columns),
        )
        for weight in [0.75, 0.80]:
            blend_probability = (
                weight * catboost_oof + (1 - weight) * logistic_oof
            )
            blend_folds = [
                (
                    validation_indices,
                    weight * cat_probability
                    + (1 - weight) * logistic_probability,
                )
                for (validation_indices, cat_probability), (
                    _,
                    logistic_probability,
                ) in zip(
                    catboost_fold_probabilities,
                    logistic_fold_probabilities,
                )
            ]
            add_result(
                results,
                fold_scores,
                experiment=set_name,
                model=f"CatBoost/logistic {weight:.0%}/{1-weight:.0%}",
                y=y,
                oof_probability=blend_probability,
                fold_probabilities=blend_folds,
                feature_count=len(columns),
            )

    pca_numeric = [
        column for column in baseline_X.columns if column not in categorical_columns
    ]
    for n_components in PCA_COMPONENTS:
        catboost_oof = np.zeros(len(y), dtype=float)
        logistic_oof = np.zeros(len(y), dtype=float)
        catboost_fold_probabilities = []
        logistic_fold_probabilities = []

        for fold_index, (fit_indices, valid_indices) in enumerate(folds, start=1):
            X_fit_raw = baseline_X.iloc[fit_indices]
            X_valid_raw = baseline_X.iloc[valid_indices]
            X_fit_pca, X_valid_pca = numeric_pca_fit_transform(
                X_fit_raw,
                X_valid_raw,
                pca_numeric,
                n_components,
            )
            component_columns = [
                column
                for column in X_fit_pca
                if column not in categorical_columns
            ]
            logistic = make_logistic_pipeline(
                component_columns,
                categorical_columns,
            )
            logistic.fit(X_fit_pca, y[fit_indices])
            logistic_probability = logistic.predict_proba(X_valid_pca)[:, 1]
            logistic_oof[valid_indices] = logistic_probability
            logistic_fold_probabilities.append(
                (valid_indices, logistic_probability)
            )

            catboost_predictions = []
            for seed, iterations in CATBOOST_SEEDS:
                catboost = CatBoostClassifier(
                    iterations=iterations,
                    random_seed=seed,
                    **CATBOOST_PARAMETERS,
                )
                catboost.fit(
                    X_fit_pca,
                    y[fit_indices],
                    cat_features=categorical_columns,
                )
                catboost_predictions.append(
                    catboost.predict_proba(X_valid_pca)[:, 1]
                )
            catboost_probability = np.mean(catboost_predictions, axis=0)
            catboost_oof[valid_indices] = catboost_probability
            catboost_fold_probabilities.append(
                (valid_indices, catboost_probability)
            )
            print(
                f"PCA-{n_components}: completed fold {fold_index}/{FOLD_COUNT}"
            )

        experiment = f"PCA_{n_components}_numeric_components"
        feature_count = n_components + len(categorical_columns)
        add_result(
            results,
            fold_scores,
            experiment=experiment,
            model="CatBoost seed ensemble",
            y=y,
            oof_probability=catboost_oof,
            fold_probabilities=catboost_fold_probabilities,
            feature_count=feature_count,
            n_components=n_components,
        )
        add_result(
            results,
            fold_scores,
            experiment=experiment,
            model="Logistic regression",
            y=y,
            oof_probability=logistic_oof,
            fold_probabilities=logistic_fold_probabilities,
            feature_count=feature_count,
            n_components=n_components,
        )
        for weight in [0.75, 0.80]:
            blend_probability = (
                weight * catboost_oof + (1 - weight) * logistic_oof
            )
            blend_folds = [
                (
                    validation_indices,
                    weight * cat_probability
                    + (1 - weight) * logistic_probability,
                )
                for (validation_indices, cat_probability), (
                    _,
                    logistic_probability,
                ) in zip(
                    catboost_fold_probabilities,
                    logistic_fold_probabilities,
                )
            ]
            add_result(
                results,
                fold_scores,
                experiment=experiment,
                model=f"CatBoost/logistic {weight:.0%}/{1-weight:.0%}",
                y=y,
                oof_probability=blend_probability,
                fold_probabilities=blend_folds,
                feature_count=feature_count,
                n_components=n_components,
            )

    summary = pd.DataFrame(results).sort_values(
        "grouped_oof_log_loss"
    ).reset_index(drop=True)
    summary.insert(0, "rank", np.arange(1, len(summary) + 1))
    fold_frame = pd.DataFrame(fold_scores).sort_values(
        ["experiment", "model", "fold"]
    )
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_PATH, index=False)
    fold_frame.to_csv(FOLD_PATH, index=False)
    print("\nRanked group-disjoint OOF results (lower log loss is better):")
    print(
        summary[
            [
                "rank",
                "experiment",
                "model",
                "n_features",
                "pca_components",
                "grouped_oof_log_loss",
            ]
        ].head(25).to_string(index=False)
    )
    print(f"\nSaved summary: {SUMMARY_PATH}")
    print(f"Saved fold scores: {FOLD_PATH}")


if __name__ == "__main__":
    main()
