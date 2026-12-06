"""Train the validated CatBoost/logistic blend and write a Kaggle submission.

Uses only the files supplied in the STAT3612 competition data directory.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_DIR = Path(__file__).parent / "26-fall-stat-3612-group-project"
OUTPUT_PATH = DATA_DIR / "submission_catboost_logistic_blend.csv"


def build_features(main_rows: pd.DataFrame, events: pd.DataFrame,
                   assessments: pd.DataFrame) -> pd.DataFrame:
    """Aggregate only records supplied through presentation day 28."""
    daily = (
        events.groupby(["sample_id", "day"]).clicks.sum()
        .unstack(fill_value=0)
        .reindex(columns=range(29), fill_value=0)
    )
    daily.columns = [f"clicks_day_{day}" for day in daily.columns]
    feature_table = pd.DataFrame(index=daily.index)

    for column in daily:
        feature_table[column] = np.log1p(daily[column])
        feature_table[column.replace("clicks", "active")] = (daily[column] > 0).astype(int)

    windows = [
        ("week1", 0, 6), ("week2", 7, 13), ("week3", 14, 20),
        ("week4", 21, 28), ("early", 0, 13), ("late", 14, 28),
        ("recent", 22, 28),
    ]
    for name, first_day, last_day in windows:
        window = daily[[f"clicks_day_{day}" for day in range(first_day, last_day + 1)]]
        feature_table[f"{name}_clicks"] = np.log1p(window.sum(axis=1))
        feature_table[f"{name}_active_days"] = (window > 0).sum(axis=1)
        feature_table[f"{name}_max_clicks"] = np.log1p(window.max(axis=1))

    feature_table["total_clicks"] = np.log1p(daily.sum(axis=1))
    feature_table["active_days_total"] = (daily > 0).sum(axis=1)
    feature_table["max_daily_clicks"] = np.log1p(daily.max(axis=1))
    feature_table["click_std"] = np.log1p(daily.std(axis=1))
    feature_table["last_active_day"] = 28 - daily.iloc[:, ::-1].gt(0).to_numpy().argmax(axis=1)
    feature_table["first_active_day"] = daily.gt(0).to_numpy().argmax(axis=1)
    feature_table["days_since_last_activity"] = 28 - feature_table["last_active_day"]
    feature_table["late_to_early_ratio"] = (
        daily.iloc[:, 14:].sum(axis=1) + 1
    ) / (daily.iloc[:, :14].sum(axis=1) + 1)
    feature_table["recent_to_previous_ratio"] = (
        daily.iloc[:, 22:].sum(axis=1) + 1
    ) / (daily.iloc[:, 14:22].sum(axis=1) + 1)

    content_clicks = events.pivot_table(
        index="sample_id", columns="content_type", values="clicks",
        aggfunc="sum", fill_value=0,
    )
    content_clicks.columns = [f"content_{name}" for name in content_clicks.columns]
    feature_table = feature_table.join(np.log1p(content_clicks), how="left").fillna(0)
    feature_table["event_rows"] = np.log1p(events.groupby("sample_id").size())
    feature_table["content_types_used"] = events.groupby("sample_id").content_type.nunique()
    feature_table["recent_content_types"] = (
        events[events.day >= 22].groupby("sample_id").content_type.nunique()
    )

    assessment_table = assessments.copy()
    assessment_table["lateness"] = (
        assessment_table.submitted_day - assessment_table.due_day
    )
    assessment_features = assessment_table.groupby("sample_id").agg(
        assessment_count=("assessment_type", "size"),
        assessment_weight_sum=("weight", "sum"),
        assessment_weight_mean=("weight", "mean"),
        due_mean=("due_day", "mean"),
        submitted_mean=("submitted_day", "mean"),
        lateness_mean=("lateness", "mean"),
        lateness_min=("lateness", "min"),
        late_count=("lateness", lambda value: (value > 0).sum()),
        early_count=("lateness", lambda value: (value < 0).sum()),
    )
    for assessment_type in ["TMA", "CMA"]:
        per_type = assessment_table[
            assessment_table.assessment_type == assessment_type
        ].groupby("sample_id").agg(
            **{
                f"{assessment_type}_count": ("assessment_type", "size"),
                f"{assessment_type}_weight_sum": ("weight", "sum"),
                f"{assessment_type}_lateness_mean": ("lateness", "mean"),
            }
        )
        assessment_features = assessment_features.join(per_type, how="outer")

    output = (
        main_rows.set_index("sample_id")
        .join(feature_table, how="left")
        .join(assessment_features, how="left")
        .reset_index()
    )
    output["registration_day_bin"] = pd.cut(
        output.registration_day,
        bins=[-np.inf, -180, -90, -30, 0, 28],
        labels=["very_early", "early", "before_start", "days_0_to_28", "late"],
    ).astype(str)
    return output


def prepare_model_data(frame: pd.DataFrame, categorical_columns: list[str]) -> pd.DataFrame:
    """Drop identifiers and make CatBoost-compatible missing-value representations."""
    matrix = frame.drop(columns=["sample_id", "student_group", "target"])
    for column in categorical_columns:
        matrix[column] = matrix[column].astype(str)
    for column in matrix.columns:
        if column not in categorical_columns:
            matrix[column] = matrix[column].fillna(-999)
    return matrix


train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
events = pd.read_parquet(DATA_DIR / "vle_events.parquet")
assessments = pd.read_parquet(DATA_DIR / "past_assessments.parquet")
all_main = pd.concat([train.drop(columns="target"), test], ignore_index=True)
all_features = build_features(all_main, events, assessments)
all_features["target"] = all_features.sample_id.map(train.set_index("sample_id").target)

categorical_columns = [
    "module", "presentation", "age_band", "highest_education", "registration_day_bin",
]
train_features = all_features[all_features.target.notna()].reset_index(drop=True)
test_features = all_features[all_features.target.isna()].reset_index(drop=True)
X_train = prepare_model_data(train_features, categorical_columns)
X_test = prepare_model_data(test_features, categorical_columns)
y_train = train_features.target.astype(int)
assert list(X_train.columns) == list(X_test.columns)

# The 75/25 blend improved log loss on grouped and presentation holdouts.
catboost_predictions = []
for seed, iterations in [(3612, 200), (1507, 220), (2026, 240)]:
    catboost = CatBoostClassifier(
        iterations=iterations,
        depth=7,
        learning_rate=0.03,
        l2_leaf_reg=20,
        random_strength=0.7,
        loss_function="Logloss",
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )
    catboost.fit(X_train, y_train, cat_features=categorical_columns)
    catboost_predictions.append(catboost.predict_proba(X_test)[:, 1])

numeric_columns = [
    column for column in X_train.columns if column not in categorical_columns
]
logistic_preprocessor = ColumnTransformer([
    ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
    ("numeric", StandardScaler(), numeric_columns),
])
logistic = make_pipeline(
    logistic_preprocessor,
    LogisticRegression(C=0.25, max_iter=2000),
)
logistic.fit(X_train, y_train)

prediction = np.clip(
    0.75 * np.mean(catboost_predictions, axis=0)
    + 0.25 * logistic.predict_proba(X_test)[:, 1],
    1e-6,
    1 - 1e-6,
)
submission = pd.DataFrame({
    "sample_id": test_features.sample_id,
    "prediction": prediction,
})
template = pd.read_csv(DATA_DIR / "sample_submission.csv")
assert submission.shape == template.shape
assert submission.sample_id.equals(template.sample_id)
assert np.isfinite(submission.prediction).all()
assert submission.prediction.between(1e-6, 1 - 1e-6).all()
submission.to_csv(OUTPUT_PATH, index=False)
print(f"Saved {OUTPUT_PATH} with {len(submission):,} predictions.")
