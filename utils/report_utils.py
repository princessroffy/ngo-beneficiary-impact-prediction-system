from __future__ import annotations

import textwrap
from datetime import datetime
from typing import Any


def _escape_pdf_text(value: Any) -> str:
    text = str(value)
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _wrap(label: str, value: Any, width: int = 86) -> list[str]:
    text = f"{label}: {value}"
    return textwrap.wrap(text, width=width) or [text]


def build_beneficiary_report_pdf(
    beneficiary: dict[str, Any],
    prediction: dict[str, Any],
) -> bytes:
    """Create a simple single-page PDF using only the Python standard library."""

    lines: list[tuple[str, int]] = [
        ("Beneficiary Impact Report", 18),
        (f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", 10),
        ("", 10),
        ("Beneficiary Details", 13),
    ]

    detail_fields = [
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
    ]

    for field in detail_fields:
        if field in beneficiary:
            label = field.replace("_", " ").title()
            for wrapped in _wrap(label, beneficiary[field]):
                lines.append((wrapped, 10))

    lines.extend(
        [
            ("", 10),
            ("Prediction Summary", 13),
            (f"Impact Category: {prediction['model_impact_category']} Impact", 11),
            (f"Dropout Risk: {prediction['model_dropout_risk']} Risk", 11),
            (f"Impact Score: {prediction['impact_score']}/100", 11),
            (f"Dropout Risk Score: {prediction['dropout_risk_score']}/100", 11),
            (f"Skill Improvement: {prediction['skill_improvement']}", 11),
            ("", 10),
            ("Key Barriers", 13),
        ]
    )

    barriers = prediction.get("key_barriers", ["No major barrier flagged"])
    for wrapped in textwrap.wrap(", ".join(barriers), width=92):
        lines.append((wrapped, 10))

    lines.extend(
        [
            ("", 10),
            ("Recommended Action", 13),
        ]
    )
    for wrapped in textwrap.wrap(prediction["recommended_action"], width=92):
        lines.append((wrapped, 10))

    lines.extend(
        [
            ("", 10),
            ("Recommendation", 13),
        ]
    )

    for wrapped in textwrap.wrap(prediction["recommendation"], width=92):
        lines.append((wrapped, 10))

    content_parts = []
    y_position = 780
    for line, font_size in lines:
        if y_position < 60:
            break
        safe_text = _escape_pdf_text(line)
        content_parts.append(
            f"BT /F1 {font_size} Tf 72 {y_position} Td ({safe_text}) Tj ET"
        )
        y_position -= font_size + 7
    content = "\n".join(content_parts).encode("latin-1", errors="replace")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length "
        + str(len(content)).encode("ascii")
        + b" >>\nstream\n"
        + content
        + b"\nendstream",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{index} 0 obj\n".encode("ascii"))
        pdf.extend(obj)
        pdf.extend(b"\nendobj\n")

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))

    pdf.extend(
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(pdf)
