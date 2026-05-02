from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "model.pkl"
DATA_PATH = BASE_DIR / "data.csv"

NUMERIC_FEATURES = [
    "age",
    "attendance_rate",
    "participation_score",
    "pre_skill_score",
    "post_skill_score",
]

CATEGORICAL_FEATURES = [
    "gender",
    "education_level",
    "employment_status",
    "income_level",
    "program_type",
    "support_received",
    "has_smartphone",
    "internet_access",
    "financial_difficulty",
    "distance_to_center",
    "completed_program",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET_COLUMNS = ["impact_score", "impact_category", "dropout_risk"]

ALL_COLUMNS = ["beneficiary_id"] + FEATURE_COLUMNS + TARGET_COLUMNS

CHOICES = {
    "gender": ["Female", "Male"],
    "education_level": ["None", "Primary", "Secondary", "Tertiary"],
    "employment_status": ["Employed", "Unemployed", "Student", "Self-employed"],
    "income_level": ["Low", "Medium", "High"],
    "program_type": ["Health", "Tech Skills", "Financial Literacy", "Livelihood"],
    "support_received": ["Yes", "No"],
    "has_smartphone": ["Yes", "No"],
    "internet_access": ["Good", "Poor", "None"],
    "financial_difficulty": ["Low", "Medium", "High"],
    "distance_to_center": ["Near", "Moderate", "Far"],
    "completed_program": ["Yes", "No"],
}


def clamp(value: float, lower: float = 0, upper: float = 100) -> float:
    return max(lower, min(upper, value))


def impact_category_from_score(score: float) -> str:
    if score >= 75:
        return "High"
    if score >= 50:
        return "Medium"
    return "Low"


def dropout_category_from_score(score: float) -> str:
    if score >= 65:
        return "High"
    if score >= 35:
        return "Medium"
    return "Low"


def calculate_impact_score(row: dict[str, Any] | pd.Series) -> dict[str, Any]:
    attendance_rate = float(row["attendance_rate"])
    participation_score = float(row["participation_score"])
    pre_skill_score = float(row["pre_skill_score"])
    post_skill_score = float(row["post_skill_score"])
    completed_program = str(row["completed_program"])
    support_received = str(row["support_received"])

    skill_improvement = post_skill_score - pre_skill_score

    attendance_points = attendance_rate * 0.35
    participation_points = participation_score * 2.0
    improvement_points = clamp(skill_improvement, 0, 10) * 2.5
    completion_points = 12 if completed_program == "Yes" else 0
    support_points = 8 if support_received == "Yes" else 0

    impact_score = round(
        clamp(
            attendance_points
            + participation_points
            + improvement_points
            + completion_points
            + support_points
        )
    )

    return {
        "skill_improvement": round(skill_improvement, 1),
        "impact_score": int(impact_score),
        "impact_category": impact_category_from_score(impact_score),
    }


def calculate_dropout_risk(row: dict[str, Any] | pd.Series) -> dict[str, Any]:
    attendance_rate = float(row["attendance_rate"])
    participation_score = float(row["participation_score"])

    risk_score = 0

    if attendance_rate < 50:
        risk_score += 30
    elif attendance_rate < 70:
        risk_score += 18
    elif attendance_rate < 85:
        risk_score += 8

    if participation_score <= 3:
        risk_score += 20
    elif participation_score <= 6:
        risk_score += 10

    internet_access = str(row["internet_access"])
    if internet_access == "None":
        risk_score += 15
    elif internet_access == "Poor":
        risk_score += 8

    financial_difficulty = str(row["financial_difficulty"])
    if financial_difficulty == "High":
        risk_score += 18
    elif financial_difficulty == "Medium":
        risk_score += 8

    distance_to_center = str(row["distance_to_center"])
    if distance_to_center == "Far":
        risk_score += 15
    elif distance_to_center == "Moderate":
        risk_score += 7

    if str(row["completed_program"]) == "No":
        risk_score += 15

    if str(row["has_smartphone"]) == "No":
        risk_score += 6

    if str(row["support_received"]) == "No":
        risk_score += 6

    risk_score = round(clamp(risk_score))

    return {
        "dropout_risk_score": int(risk_score),
        "dropout_risk": dropout_category_from_score(risk_score),
    }


def identify_key_barriers(row: dict[str, Any] | pd.Series) -> list[str]:
    barriers: list[str] = []

    if float(row["attendance_rate"]) < 70:
        barriers.append("Low attendance")

    if float(row["participation_score"]) <= 5:
        barriers.append("Low participation")

    if str(row["financial_difficulty"]) == "High":
        barriers.append("High financial difficulty")
    elif str(row["financial_difficulty"]) == "Medium":
        barriers.append("Moderate financial difficulty")

    if str(row["distance_to_center"]) == "Far":
        barriers.append("Far from program center")
    elif str(row["distance_to_center"]) == "Moderate":
        barriers.append("Moderate distance to program center")

    if str(row["internet_access"]) == "None":
        barriers.append("No internet access")
    elif str(row["internet_access"]) == "Poor":
        barriers.append("Poor internet access")

    if str(row["has_smartphone"]) == "No":
        barriers.append("No smartphone access")

    if str(row["support_received"]) == "No":
        barriers.append("No support received")

    if str(row["completed_program"]) == "No":
        barriers.append("Program not completed")

    return barriers or ["No major barrier flagged"]


def generate_recommended_action(
    row: dict[str, Any] | pd.Series,
    result: dict[str, Any],
) -> str:
    impact_category = result["impact_category"]
    dropout_risk = result["dropout_risk"]

    if dropout_risk == "High":
        return (
            "Urgent follow-up: provide transport or data support, counselling, "
            "and a mentor check-in."
        )

    if impact_category == "High" and dropout_risk == "Low":
        return "Continue mentorship and consider advanced training or impact storytelling."

    if impact_category == "Low":
        return "Create a targeted support plan with skills coaching and weekly follow-up."

    if dropout_risk == "Medium":
        return "Monitor attendance closely and assign light-touch mentoring support."

    if float(row["post_skill_score"]) - float(row["pre_skill_score"]) >= 3:
        return "Continue mentorship and offer opportunities to practise new skills."

    return "Continue mentorship and monitor progress in the next program cycle."


def generate_recommendation(row: dict[str, Any] | pd.Series, result: dict[str, Any]) -> str:
    actions: list[str] = []

    if result["dropout_risk"] == "High":
        actions.append(
            "This beneficiary may require urgent follow-up. Consider transport support, data/internet support, counselling, or a mentor check-in."
        )
    elif result["dropout_risk"] == "Medium":
        actions.append(
            "This beneficiary shows some dropout warning signs. Monitor attendance, check barriers early, and provide light-touch coaching before risk increases."
        )
    elif result["impact_category"] == "High":
        actions.append(
            "This beneficiary shows strong improvement and regular attendance. They may be suitable for advanced training, mentorship opportunities, or impact storytelling."
        )
    else:
        actions.append(
            "This beneficiary is currently stable. Continue mentorship, monitor progress, and review support needs during routine check-ins."
        )

    if float(row["attendance_rate"]) < 70:
        actions.append("Investigate attendance barriers and create a recovery attendance plan.")

    if float(row["participation_score"]) <= 5:
        actions.append("Use mentor support or peer groups to increase participation.")

    if str(row["financial_difficulty"]) == "High":
        actions.append("Consider transport support, emergency stipends, or financial counselling.")
    elif str(row["financial_difficulty"]) == "Medium":
        actions.append("Offer financial literacy support and monitor affordability challenges.")

    if str(row["distance_to_center"]) == "Far":
        actions.append("Provide transport assistance or remote participation options.")

    if str(row["internet_access"]) in {"Poor", "None"} or str(row["has_smartphone"]) == "No":
        actions.append("Provide data support, shared devices, or offline learning materials.")

    if result["impact_category"] == "Low":
        actions.append(
            "Review the beneficiary's learning plan and provide targeted skills support."
        )

    return " ".join(actions)


def evaluate_beneficiary(row: dict[str, Any] | pd.Series) -> dict[str, Any]:
    result = {}
    result.update(calculate_impact_score(row))
    result.update(calculate_dropout_risk(row))
    result["key_barriers"] = identify_key_barriers(row)
    result["recommended_action"] = generate_recommended_action(row, result)
    result["recommendation"] = generate_recommendation(row, result)
    return result


def prepare_input_frame(row: dict[str, Any] | pd.Series) -> pd.DataFrame:
    clean_row = {column: row[column] for column in FEATURE_COLUMNS}
    return pd.DataFrame([clean_row])


def load_model_bundle(model_path: Path = MODEL_PATH) -> dict[str, Any] | None:
    if not model_path.exists():
        return None
    return joblib.load(model_path)


def predict_with_model(
    row: dict[str, Any] | pd.Series,
    model_bundle: dict[str, Any] | None,
) -> dict[str, Any]:
    rule_result = evaluate_beneficiary(row)

    if model_bundle is None:
        return {
            **rule_result,
            "model_impact_category": rule_result["impact_category"],
            "model_dropout_risk": rule_result["dropout_risk"],
            "model_available": False,
        }

    input_frame = prepare_input_frame(row)
    impact_prediction = model_bundle["impact_model"].predict(input_frame)[0]
    dropout_prediction = model_bundle["dropout_model"].predict(input_frame)[0]

    impact_proba = _class_probability(
        model_bundle["impact_model"], input_frame, impact_prediction
    )
    dropout_proba = _class_probability(
        model_bundle["dropout_model"], input_frame, dropout_prediction
    )

    final_result = {
        **rule_result,
        "model_impact_category": str(impact_prediction),
        "model_dropout_risk": str(dropout_prediction),
        "impact_confidence": impact_proba,
        "dropout_confidence": dropout_proba,
        "model_available": True,
    }
    model_basis = {
        **rule_result,
        "impact_category": final_result["model_impact_category"],
        "dropout_risk": final_result["model_dropout_risk"],
    }
    final_result["recommended_action"] = generate_recommended_action(row, model_basis)
    final_result["recommendation"] = generate_recommendation(row, model_basis)
    return final_result


def _class_probability(model: Any, input_frame: pd.DataFrame, prediction: str) -> float | None:
    if not hasattr(model, "predict_proba"):
        return None

    probabilities = model.predict_proba(input_frame)[0]
    classes = list(model.classes_)
    if prediction not in classes:
        return None

    return round(float(probabilities[classes.index(prediction)]) * 100, 1)


def apply_rule_labels(dataframe: pd.DataFrame) -> pd.DataFrame:
    scored = dataframe.copy()
    results = scored.apply(evaluate_beneficiary, axis=1, result_type="expand")
    scored["impact_score"] = results["impact_score"]
    scored["impact_category"] = results["impact_category"]
    scored["dropout_risk"] = results["dropout_risk"]
    return scored


def validate_columns(dataframe: pd.DataFrame) -> list[str]:
    return [column for column in FEATURE_COLUMNS if column not in dataframe.columns]
