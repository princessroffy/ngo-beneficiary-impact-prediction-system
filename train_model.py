from __future__ import annotations

from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from utils.prediction_utils import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    FEATURE_COLUMNS,
    MODEL_PATH,
    NUMERIC_FEATURES,
    apply_rule_labels,
)


RANDOM_STATE = 42


def create_sample_dataset(
    rows: int = 750,
    random_state: int = RANDOM_STATE,
    output_path: Path = DATA_PATH,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    data = pd.DataFrame(
        {
            "beneficiary_id": [f"BEN-{index:04d}" for index in range(1, rows + 1)],
            "age": rng.integers(16, 61, rows),
            "gender": rng.choice(["Female", "Male"], rows, p=[0.58, 0.42]),
            "education_level": rng.choice(
                ["None", "Primary", "Secondary", "Tertiary"],
                rows,
                p=[0.08, 0.24, 0.46, 0.22],
            ),
            "employment_status": rng.choice(
                ["Employed", "Unemployed", "Student", "Self-employed"],
                rows,
                p=[0.2, 0.34, 0.24, 0.22],
            ),
            "income_level": rng.choice(["Low", "Medium", "High"], rows, p=[0.62, 0.31, 0.07]),
            "program_type": rng.choice(
                ["Health", "Tech Skills", "Financial Literacy", "Livelihood"],
                rows,
                p=[0.25, 0.3, 0.2, 0.25],
            ),
            "support_received": rng.choice(["Yes", "No"], rows, p=[0.56, 0.44]),
            "has_smartphone": rng.choice(["Yes", "No"], rows, p=[0.68, 0.32]),
            "internet_access": rng.choice(["Good", "Poor", "None"], rows, p=[0.48, 0.36, 0.16]),
            "financial_difficulty": rng.choice(
                ["Low", "Medium", "High"],
                rows,
                p=[0.28, 0.43, 0.29],
            ),
            "distance_to_center": rng.choice(
                ["Near", "Moderate", "Far"],
                rows,
                p=[0.42, 0.38, 0.2],
            ),
        }
    )

    attendance = rng.normal(74, 14, rows)
    attendance += np.where(data["support_received"] == "Yes", 7, -2)
    attendance += np.where(data["distance_to_center"] == "Far", -13, 0)
    attendance += np.where(data["distance_to_center"] == "Moderate", -5, 0)
    attendance += np.where(data["financial_difficulty"] == "High", -10, 0)
    attendance += np.where(data["financial_difficulty"] == "Medium", -4, 0)
    attendance += np.where(data["internet_access"] == "Poor", -5, 0)
    attendance += np.where(data["internet_access"] == "None", -9, 0)
    attendance += np.where(data["has_smartphone"] == "No", -4, 0)
    data["attendance_rate"] = np.round(np.clip(attendance, 20, 100), 1)

    participation = (
        data["attendance_rate"] / 12
        + rng.normal(0, 1.3, rows)
        + np.where(data["support_received"] == "Yes", 0.9, -0.4)
        + np.where(data["program_type"] == "Tech Skills", 0.2, 0)
        - np.where(data["financial_difficulty"] == "High", 0.6, 0)
    )
    data["participation_score"] = np.round(np.clip(participation, 1, 10)).astype(int)

    education_skill_base = data["education_level"].map(
        {"None": 1.8, "Primary": 2.8, "Secondary": 4.0, "Tertiary": 5.0}
    )
    data["pre_skill_score"] = np.round(
        np.clip(education_skill_base + rng.normal(0, 1.0, rows), 1, 8)
    ).astype(int)

    improvement = (
        (data["attendance_rate"] / 100) * rng.uniform(1.2, 3.8, rows)
        + (data["participation_score"] / 10) * rng.uniform(1.0, 3.6, rows)
        + np.where(data["support_received"] == "Yes", rng.uniform(0.4, 1.4, rows), 0)
        - np.where(data["financial_difficulty"] == "High", rng.uniform(0.0, 0.9, rows), 0)
    )
    data["post_skill_score"] = np.round(
        np.clip(data["pre_skill_score"] + improvement + rng.normal(0, 0.7, rows), 1, 10)
    ).astype(int)

    completion_signal = (
        data["attendance_rate"]
        + data["participation_score"] * 5.8
        + np.where(data["support_received"] == "Yes", 8, -5)
        - np.where(data["distance_to_center"] == "Far", 9, 0)
        - np.where(data["financial_difficulty"] == "High", 8, 0)
        - np.where(data["internet_access"] == "None", 6, 0)
        + rng.normal(0, 10, rows)
    )
    data["completed_program"] = np.where(completion_signal >= 92, "Yes", "No")

    data = apply_rule_labels(data)
    data = data[
        [
            "beneficiary_id",
            "age",
            "gender",
            "education_level",
            "employment_status",
            "income_level",
            "program_type",
            "attendance_rate",
            "participation_score",
            "pre_skill_score",
            "post_skill_score",
            "support_received",
            "has_smartphone",
            "internet_access",
            "financial_difficulty",
            "distance_to_center",
            "completed_program",
            "impact_score",
            "impact_category",
            "dropout_risk",
        ]
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)
    return data


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def build_candidate_models() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=8,
                        min_samples_leaf=8,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=350,
                        max_depth=12,
                        min_samples_leaf=4,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def train_best_model(
    dataframe: pd.DataFrame,
    target_column: str,
) -> tuple[Pipeline, dict[str, object]]:
    x = dataframe[FEATURE_COLUMNS]
    y = dataframe[target_column]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.22,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    evaluations: dict[str, dict[str, object]] = {}
    trained_models: dict[str, Pipeline] = {}

    for model_name, model in build_candidate_models().items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        evaluations[model_name] = {
            "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "f1_weighted": round(float(f1_score(y_test, predictions, average="weighted")), 4),
            "classification_report": classification_report(
                y_test,
                predictions,
                output_dict=True,
                zero_division=0,
            ),
        }
        trained_models[model_name] = model

    best_model_name = max(
        evaluations,
        key=lambda name: (
            evaluations[name]["f1_weighted"],
            evaluations[name]["accuracy"],
        ),
    )

    return trained_models[best_model_name], {
        "best_model": best_model_name,
        "evaluations": evaluations,
    }


def train_and_save_models(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
) -> dict[str, object]:
    dataframe = pd.read_csv(data_path) if data_path.exists() else create_sample_dataset()

    impact_model, impact_metrics = train_best_model(dataframe, "impact_category")
    dropout_model, dropout_metrics = train_best_model(dataframe, "dropout_risk")

    bundle = {
        "impact_model": impact_model,
        "dropout_model": dropout_model,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "metrics": {
            "impact_category": impact_metrics,
            "dropout_risk": dropout_metrics,
        },
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "training_rows": len(dataframe),
    }

    joblib.dump(bundle, model_path)
    return bundle


def main() -> None:
    dataframe = create_sample_dataset()
    bundle = train_and_save_models()

    print(f"Created dataset: {DATA_PATH}")
    print(f"Rows: {len(dataframe)}")
    print(f"Saved model bundle: {MODEL_PATH}")
    print(
        "Best impact model:",
        bundle["metrics"]["impact_category"]["best_model"],
    )
    print(
        "Best dropout model:",
        bundle["metrics"]["dropout_risk"]["best_model"],
    )


if __name__ == "__main__":
    main()
