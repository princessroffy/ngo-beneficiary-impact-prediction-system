from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from train_model import create_sample_dataset, train_and_save_models
from utils.prediction_utils import (
    CHOICES,
    DATA_PATH,
    FEATURE_COLUMNS,
    MODEL_PATH,
    apply_rule_labels,
    load_model_bundle,
    predict_with_model,
    validate_columns,
)
from utils.report_utils import build_beneficiary_report_pdf


BASE_DIR = Path(__file__).resolve().parent


st.set_page_config(
    page_title="Beneficiary Impact Prediction System",
    page_icon="BI",
    layout="wide",
)


st.markdown(
    """
    <style>
    .block-container { padding-top: 1.25rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e7e9ef;
        border-radius: 8px;
        padding: 0.85rem 0.95rem;
    }
    .result-band {
        border-left: 5px solid #1f8a70;
        background: #f6fbf9;
        border-radius: 8px;
        padding: 1rem 1.15rem;
        margin-bottom: 1rem;
    }
    .risk-band {
        border-left: 5px solid #d97706;
        background: #fffaf1;
        border-radius: 8px;
        padding: 1rem 1.15rem;
        margin-bottom: 1rem;
    }
    .small-note { color: #5f6877; font-size: 0.92rem; }
    .prediction-card {
        background: #ffffff;
        border: 1px solid #e4e8ef;
        border-top: 4px solid #1f8a70;
        border-radius: 8px;
        min-height: 150px;
        padding: 1rem;
        box-shadow: 0 8px 18px rgba(18, 38, 63, 0.06);
        word-break: break-word;
    }
    .prediction-card-title {
        color: #5b6472;
        font-size: 0.9rem;
        margin-bottom: 0.45rem;
    }
    .prediction-card-value {
        color: #182230;
        font-size: 1.45rem;
        font-weight: 700;
        line-height: 1.2;
        margin-bottom: 0.6rem;
    }
    .prediction-card-detail {
        color: #475467;
        font-size: 0.92rem;
        line-height: 1.35;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return create_sample_dataset()


@st.cache_resource(show_spinner=False)
def load_models() -> dict[str, Any] | None:
    if not MODEL_PATH.exists():
        train_and_save_models()
    return load_model_bundle()


def build_sidebar() -> str:
    logo_path = BASE_DIR / "assets" / "logo.png"
    if logo_path.exists():
        st.sidebar.image(str(logo_path), width=84)
    st.sidebar.title("Beneficiary Impact")
    return st.sidebar.radio(
        "Workspace",
        [
            "Prediction Form",
            "NGO Dashboard",
            "CSV Upload",
            "Model Performance",
            "Project Notes",
        ],
    )


def safe_text(value: Any) -> str:
    return html.escape(str(value))


def format_impact_label(category: str) -> str:
    return f"{category} Impact"


def format_risk_label(risk: str) -> str:
    return f"{risk} Risk"


def render_result_card(
    title: str,
    value: str,
    detail: str,
    accent: str,
    background: str = "#ffffff",
) -> None:
    st.markdown(
        f"""
        <div class="prediction-card" style="border-top-color: {accent}; background: {background};">
            <div class="prediction-card-title">{safe_text(title)}</div>
            <div class="prediction-card-value">{safe_text(value)}</div>
            <div class="prediction-card-detail">{safe_text(detail)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def prediction_result_dataframe(
    beneficiary: dict[str, Any],
    prediction: dict[str, Any],
) -> pd.DataFrame:
    row = {
        **beneficiary,
        "impact_score": prediction["impact_score"],
        "impact_category": prediction["impact_category"],
        "dropout_risk": prediction["dropout_risk"],
        "model_impact_category": prediction["model_impact_category"],
        "model_dropout_risk": prediction["model_dropout_risk"],
        "skill_improvement": prediction["skill_improvement"],
        "dropout_risk_score": prediction["dropout_risk_score"],
        "key_barriers": "; ".join(prediction.get("key_barriers", [])),
        "recommended_action": prediction["recommended_action"],
        "recommendation": prediction["recommendation"],
    }
    return pd.DataFrame([row])


def add_analysis_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
    analyzed = dataframe.copy()
    if "skill_improvement" not in analyzed.columns:
        pre_skill = pd.to_numeric(analyzed["pre_skill_score"], errors="coerce").fillna(0)
        post_skill = pd.to_numeric(analyzed["post_skill_score"], errors="coerce").fillna(0)
        analyzed["skill_improvement"] = (
            post_skill - pre_skill
        )

    if "model_impact_category" in analyzed.columns:
        analyzed["dashboard_impact_category"] = analyzed["model_impact_category"].fillna(
            analyzed["impact_category"]
        )
    else:
        analyzed["dashboard_impact_category"] = analyzed["impact_category"]

    if "model_dropout_risk" in analyzed.columns:
        analyzed["dashboard_dropout_risk"] = analyzed["model_dropout_risk"].fillna(
            analyzed["dropout_risk"]
        )
    else:
        analyzed["dashboard_dropout_risk"] = analyzed["dropout_risk"]
    return analyzed


def create_dashboard_summary(dataframe: pd.DataFrame) -> pd.DataFrame:
    analyzed = add_analysis_columns(dataframe)
    rows: list[dict[str, Any]] = []

    def add_row(section: str, metric: str, group: str, value: Any) -> None:
        rows.append(
            {
                "section": section,
                "metric": metric,
                "group": group,
                "value": round(float(value), 2)
                if isinstance(value, (float, int))
                else value,
            }
        )

    add_row("Overview", "Total beneficiaries", "All", len(analyzed))
    add_row(
        "Overview",
        "High impact beneficiaries",
        "All",
        (analyzed["dashboard_impact_category"] == "High").sum(),
    )
    add_row(
        "Overview",
        "High dropout risk beneficiaries",
        "All",
        (analyzed["dashboard_dropout_risk"] == "High").sum(),
    )
    add_row(
        "Overview",
        "Completion rate",
        "All",
        analyzed["completed_program"].eq("Yes").mean() * 100,
    )
    add_row("Overview", "Average attendance", "All", analyzed["attendance_rate"].mean())
    add_row("Overview", "Average impact score", "All", analyzed["impact_score"].mean())

    for program, value in analyzed.groupby("program_type")["impact_score"].mean().items():
        add_row("Program", "Average impact score", program, value)

    for program, value in analyzed.groupby("program_type")["attendance_rate"].mean().items():
        add_row("Program", "Average attendance", program, value)

    completion = (
        analyzed.assign(completed_flag=analyzed["completed_program"].eq("Yes").astype(int))
        .groupby("program_type")["completed_flag"]
        .mean()
        .mul(100)
    )
    for program, value in completion.items():
        add_row("Program", "Completion rate", program, value)

    risk_by_gender = pd.crosstab(
        analyzed["gender"],
        analyzed["dashboard_dropout_risk"],
    )
    for gender, row in risk_by_gender.iterrows():
        for risk, value in row.items():
            add_row("Risk by gender", str(risk), str(gender), value)

    financial_risk = pd.crosstab(
        analyzed["financial_difficulty"],
        analyzed["dashboard_dropout_risk"],
    )
    for difficulty, row in financial_risk.iterrows():
        for risk, value in row.items():
            add_row("Financial difficulty vs dropout risk", str(risk), str(difficulty), value)

    return pd.DataFrame(rows)


def prediction_form(model_bundle: dict[str, Any] | None) -> None:
    st.title("Beneficiary Impact Prediction System")

    with st.form("beneficiary_prediction_form"):
        st.subheader("Beneficiary Profile")
        beneficiary_id = st.text_input("Beneficiary ID", value="NEW-001")

        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.slider("Age", min_value=15, max_value=70, value=28)
            gender = st.selectbox("Gender", CHOICES["gender"])
            education_level = st.selectbox(
                "Education Level",
                ["Secondary", "Primary", "Tertiary", "None"],
            )
            employment_status = st.selectbox(
                "Employment Status",
                CHOICES["employment_status"],
            )
        with col2:
            income_level = st.selectbox("Income Level", CHOICES["income_level"])
            program_type = st.selectbox("Program Type", CHOICES["program_type"])
            attendance_rate = st.slider(
                "Attendance Rate (%)",
                min_value=0,
                max_value=100,
                value=78,
            )
            participation_score = st.slider(
                "Participation Score",
                min_value=1,
                max_value=10,
                value=7,
            )
        with col3:
            pre_skill_score = st.slider("Pre Skill Score", 1, 10, 4)
            post_skill_score = st.slider("Post Skill Score", 1, 10, 7)
            support_received = st.selectbox("Support Received", CHOICES["support_received"])
            completed_program = st.selectbox("Completed Program", CHOICES["completed_program"])

        st.subheader("Access and Barriers")
        col4, col5, col6, col7 = st.columns(4)
        with col4:
            has_smartphone = st.selectbox("Has Smartphone", CHOICES["has_smartphone"])
        with col5:
            internet_access = st.selectbox("Internet Access", CHOICES["internet_access"])
        with col6:
            financial_difficulty = st.selectbox(
                "Financial Difficulty",
                CHOICES["financial_difficulty"],
                index=1,
            )
        with col7:
            distance_to_center = st.selectbox(
                "Distance To Center",
                CHOICES["distance_to_center"],
            )

        submitted = st.form_submit_button("Predict Beneficiary Outcome", type="primary")

    if not submitted:
        return

    beneficiary = {
        "beneficiary_id": beneficiary_id or "NEW-001",
        "age": age,
        "gender": gender,
        "education_level": education_level,
        "employment_status": employment_status,
        "income_level": income_level,
        "program_type": program_type,
        "attendance_rate": attendance_rate,
        "participation_score": participation_score,
        "pre_skill_score": pre_skill_score,
        "post_skill_score": post_skill_score,
        "support_received": support_received,
        "has_smartphone": has_smartphone,
        "internet_access": internet_access,
        "financial_difficulty": financial_difficulty,
        "distance_to_center": distance_to_center,
        "completed_program": completed_program,
    }

    prediction = predict_with_model(beneficiary, model_bundle)

    st.divider()
    st.subheader("Prediction Result")
    result_col, risk_col, score_col, action_col = st.columns(4)
    with result_col:
        render_result_card(
            "Impact Category",
            format_impact_label(prediction["model_impact_category"]),
            f"Rule-based score: {prediction['impact_score']}/100",
            "#1f8a70",
            "#f6fbf9",
        )
    with risk_col:
        render_result_card(
            "Dropout Risk",
            format_risk_label(prediction["model_dropout_risk"]),
            f"Risk score: {prediction['dropout_risk_score']}/100",
            "#d97706" if prediction["model_dropout_risk"] != "Low" else "#2f80ed",
            "#fffaf1" if prediction["model_dropout_risk"] != "Low" else "#f4f8ff",
        )
    with score_col:
        render_result_card(
            "Impact Score",
            f"{prediction['impact_score']}/100",
            f"Skill improvement: {prediction['skill_improvement']}",
            "#344054",
        )
    with action_col:
        render_result_card(
            "Recommended Action",
            "Action Plan",
            prediction["recommended_action"],
            "#7c3aed",
            "#f8f5ff",
        )

    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        st.markdown(
            f"""
            <div class="result-band">
                <strong>Recommendation</strong><br>
                {safe_text(prediction["recommendation"])}
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_b:
        key_barriers = ", ".join(prediction.get("key_barriers", []))
        st.markdown(
            f"""
            <div class="risk-band">
                <strong>Monitoring Summary</strong><br>
                Skill improvement: {prediction["skill_improvement"]}<br>
                Dropout risk score: {prediction["dropout_risk_score"]}/100<br>
                Key barriers: {safe_text(key_barriers)}<br>
                Rule-based impact category: {prediction["impact_category"]}<br>
                Rule-based dropout risk: {prediction["dropout_risk"]}
            </div>
            """,
            unsafe_allow_html=True,
        )

    if prediction["model_available"]:
        confidence_col1, confidence_col2 = st.columns(2)
        confidence_col1.progress(
            int(prediction.get("impact_confidence") or 0),
            text=f"Impact model confidence: {prediction.get('impact_confidence', 0)}%",
        )
        confidence_col2.progress(
            int(prediction.get("dropout_confidence") or 0),
            text=f"Dropout model confidence: {prediction.get('dropout_confidence', 0)}%",
        )

    prediction_result = prediction_result_dataframe(beneficiary, prediction)
    updated_dataset = pd.concat(
        [load_dataset(), prediction_result],
        ignore_index=True,
        sort=False,
    )
    dashboard_summary = create_dashboard_summary(updated_dataset)

    st.subheader("Downloads")
    download_col1, download_col2, download_col3, download_col4 = st.columns(4)
    with download_col1:
        st.download_button(
            "Download Prediction CSV",
            data=prediction_result.to_csv(index=False).encode("utf-8"),
            file_name=f"{beneficiary['beneficiary_id']}_prediction_result.csv",
            mime="text/csv",
        )
    with download_col2:
        st.download_button(
            "Download Updated Dataset",
            data=updated_dataset.to_csv(index=False).encode("utf-8"),
            file_name="updated_beneficiary_dataset.csv",
            mime="text/csv",
        )
    with download_col3:
        st.download_button(
            "Download Dashboard Summary",
            data=dashboard_summary.to_csv(index=False).encode("utf-8"),
            file_name="dashboard_summary.csv",
            mime="text/csv",
        )
    with download_col4:
        pdf_bytes = build_beneficiary_report_pdf(beneficiary, prediction)
        st.download_button(
            "Download PDF Report",
            data=pdf_bytes,
            file_name=f"{beneficiary['beneficiary_id']}_impact_report.pdf",
            mime="application/pdf",
        )


def dashboard(dataframe: pd.DataFrame, key_prefix: str = "dashboard") -> None:
    st.title("NGO Monitoring Dashboard")

    analyzed = add_analysis_columns(dataframe)
    summary = create_dashboard_summary(analyzed)

    total_beneficiaries = len(analyzed)
    high_impact = int((analyzed["dashboard_impact_category"] == "High").sum())
    high_risk = int((analyzed["dashboard_dropout_risk"] == "High").sum())
    completion_rate = (analyzed["completed_program"] == "Yes").mean() * 100
    average_attendance = analyzed["attendance_rate"].mean()
    average_impact = analyzed["impact_score"].mean()

    metric_cols = st.columns(6)
    metric_cols[0].metric("Total Beneficiaries", f"{total_beneficiaries:,}")
    metric_cols[1].metric("High Impact", f"{high_impact:,}")
    metric_cols[2].metric("High Dropout Risk", f"{high_risk:,}")
    metric_cols[3].metric("Completion Rate", f"{completion_rate:.1f}%")
    metric_cols[4].metric("Avg Attendance", f"{average_attendance:.1f}%")
    metric_cols[5].metric("Avg Impact Score", f"{average_impact:.1f}")

    download_col1, download_col2 = st.columns(2)
    with download_col1:
        st.download_button(
            "Download Updated Beneficiary Dataset",
            data=analyzed.to_csv(index=False).encode("utf-8"),
            file_name="updated_beneficiary_dataset.csv",
            mime="text/csv",
            key=f"{key_prefix}_dataset_download",
        )
    with download_col2:
        st.download_button(
            "Download Dashboard Summary",
            data=summary.to_csv(index=False).encode("utf-8"),
            file_name="dashboard_summary.csv",
            mime="text/csv",
            key=f"{key_prefix}_summary_download",
        )

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Impact Categories")
        impact_counts = analyzed["dashboard_impact_category"].value_counts().reindex(
            ["High", "Medium", "Low"],
            fill_value=0,
        )
        st.bar_chart(impact_counts)
    with col2:
        st.subheader("Dropout Risk Levels")
        risk_counts = analyzed["dashboard_dropout_risk"].value_counts().reindex(
            ["Low", "Medium", "High"],
            fill_value=0,
        )
        st.bar_chart(risk_counts)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Impact by Program Type")
        impact_by_program = analyzed.groupby("program_type")["impact_score"].mean().sort_values()
        st.bar_chart(impact_by_program)
    with col4:
        st.subheader("Dropout Risk by Gender")
        dropout_by_gender = pd.crosstab(
            analyzed["gender"],
            analyzed["dashboard_dropout_risk"],
        ).reindex(columns=["Low", "Medium", "High"], fill_value=0)
        st.bar_chart(dropout_by_gender)

    col5, col6 = st.columns(2)
    with col5:
        st.subheader("Completion Rate by Program Type")
        completion_by_program = (
            analyzed.assign(completed_flag=analyzed["completed_program"].eq("Yes").astype(int))
            .groupby("program_type")["completed_flag"]
            .mean()
            .mul(100)
            .sort_values()
        )
        st.bar_chart(completion_by_program)
    with col6:
        st.subheader("Average Attendance by Program Type")
        attendance_by_program = (
            analyzed.groupby("program_type")["attendance_rate"].mean().sort_values()
        )
        st.bar_chart(attendance_by_program)

    col7, col8 = st.columns(2)
    with col7:
        st.subheader("Skill Improvement Distribution")
        skill_bins = pd.cut(
            analyzed["skill_improvement"],
            bins=[-10, -1, 0, 2, 4, 10],
            labels=["Declined", "No change", "1-2", "3-4", "5+"],
            include_lowest=True,
        )
        st.bar_chart(skill_bins.value_counts().sort_index())
    with col8:
        st.subheader("Financial Difficulty vs Dropout Risk")
        financial_risk = pd.crosstab(
            analyzed["financial_difficulty"],
            analyzed["dashboard_dropout_risk"],
        ).reindex(index=["Low", "Medium", "High"], columns=["Low", "Medium", "High"], fill_value=0)
        st.bar_chart(financial_risk)

    st.subheader("Beneficiary Data")
    st.dataframe(analyzed, width="stretch", height=360)


def csv_upload(model_bundle: dict[str, Any] | None) -> None:
    st.title("CSV Upload Analysis")

    uploaded_file = st.file_uploader("Upload beneficiary CSV", type=["csv"])
    if uploaded_file is None:
        st.info("Using the sample dataset until a CSV is uploaded.")
        dashboard(load_dataset(), key_prefix="upload_sample")
        return

    uploaded = pd.read_csv(uploaded_file)
    missing_columns = validate_columns(uploaded)
    if missing_columns:
        st.error(f"Missing required columns: {', '.join(missing_columns)}")
        return

    if not {"impact_score", "impact_category", "dropout_risk"}.issubset(uploaded.columns):
        uploaded = apply_rule_labels(uploaded)

    scored_rows = []
    for _, row in uploaded.iterrows():
        prediction = predict_with_model(row, model_bundle)
        scored_rows.append(
            {
                "model_impact_category": prediction["model_impact_category"],
                "model_dropout_risk": prediction["model_dropout_risk"],
                "recommendation": prediction["recommendation"],
            }
        )

    scored = pd.concat([uploaded.reset_index(drop=True), pd.DataFrame(scored_rows)], axis=1)
    dashboard(scored, key_prefix="upload_scored")
    summary = create_dashboard_summary(scored)

    download_col1, download_col2 = st.columns(2)
    with download_col1:
        st.download_button(
            "Download Prediction Results",
            data=scored.to_csv(index=False).encode("utf-8"),
            file_name="beneficiary_prediction_results.csv",
            mime="text/csv",
            key="upload_prediction_results_download",
        )
    with download_col2:
        st.download_button(
            "Download Upload Summary",
            data=summary.to_csv(index=False).encode("utf-8"),
            file_name="uploaded_dashboard_summary.csv",
            mime="text/csv",
            key="upload_summary_download",
        )


def model_performance(model_bundle: dict[str, Any] | None) -> None:
    st.title("Model Performance")

    if model_bundle is None:
        st.warning("No trained model was found.")
        return

    metrics = model_bundle["metrics"]
    st.caption(
        f"Training rows: {model_bundle['training_rows']} | Trained at: {model_bundle['trained_at']}"
    )

    for target_name, label in [
        ("impact_category", "Impact Category"),
        ("dropout_risk", "Dropout Risk"),
    ]:
        target_metrics = metrics[target_name]
        st.subheader(label)
        st.write(f"Best model: **{target_metrics['best_model']}**")

        comparison = pd.DataFrame(
            [
                {
                    "Model": model_name,
                    "Accuracy": values["accuracy"],
                    "Weighted F1": values["f1_weighted"],
                }
                for model_name, values in target_metrics["evaluations"].items()
            ]
        ).sort_values("Weighted F1", ascending=False)
        st.dataframe(comparison, width="stretch", hide_index=True)

        best_report = target_metrics["evaluations"][target_metrics["best_model"]][
            "classification_report"
        ]
        report_rows = []
        for class_name, values in best_report.items():
            if isinstance(values, dict):
                report_rows.append(
                    {
                        "Class": class_name,
                        "Precision": round(values.get("precision", 0), 3),
                        "Recall": round(values.get("recall", 0), 3),
                        "F1-score": round(values.get("f1-score", 0), 3),
                        "Support": int(values.get("support", 0)),
                    }
                )
        st.dataframe(pd.DataFrame(report_rows), width="stretch", hide_index=True)


def project_notes() -> None:
    st.title("Project Notes")
    st.markdown(
        """
        **Problem Statement**  
        NGOs need a practical way to identify beneficiaries who are improving, beneficiaries
        who may need extra support, and program factors that affect completion and impact.

        **Solution**  
        This system combines transparent scoring logic with trained machine learning models.
        The rule-based layer explains the impact score and risk drivers. The ML layer learns
        from historical beneficiary records and predicts impact category plus dropout risk.

        **Model Explanation**  
        This model is designed to support NGO decision-making by identifying beneficiaries
        with high impact potential and those at risk of dropping out. The system uses
        demographic, participation, access, and program completion data to generate
        predictions and recommendations.

        **Ethical Disclaimer**  
        This tool is a decision-support system. It should not replace human judgment.
        NGO staff should use the predictions alongside field observations and beneficiary
        conversations.

        **Portfolio Stack**  
        Python, Pandas, NumPy, Scikit-learn, Joblib, Streamlit, and built-in PDF export.
        """
    )


def main() -> None:
    dataframe = load_dataset()
    model_bundle = load_models()
    view = build_sidebar()

    if view == "Prediction Form":
        prediction_form(model_bundle)
    elif view == "NGO Dashboard":
        dashboard(dataframe)
    elif view == "CSV Upload":
        csv_upload(model_bundle)
    elif view == "Model Performance":
        model_performance(model_bundle)
    else:
        project_notes()


if __name__ == "__main__":
    main()
