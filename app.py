"""
AI-60 – Messy Data Cleaning Assistant
Single-file Streamlit application.

Run locally / in a hosted Python environment:
    pip install -r requirements.txt
    streamlit run app.py

Required packages:
    streamlit
    pandas
    requests

Configure GROQ_API_KEY in Streamlit Secrets or as an environment variable.
Never commit your real API key.
"""

from __future__ import annotations

import io
import json
import os
import re
from datetime import datetime
from typing import Any

import pandas as pd
import requests
import streamlit as st


APP_TITLE = "Messy Data Cleaning Assistant"
REQUIRED_COLUMNS = [
    "record_id",
    "full_name",
    "phone",
    "email",
    "city",
    "signup_date",
]
ALLOWED_ACTIONS = {
    "trim_text",
    "normalize_name",
    "normalize_phone",
    "normalize_email",
    "standardize_city",
    "parse_date",
    "remove_duplicates",
    "fill_missing",
}
DEFAULT_CITY_MAP = {
    "madras": "Chennai",
    "chenai": "Chennai",
    "chennai": "Chennai",
    "banglore": "Bengaluru",
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "new delhi": "New Delhi",
    "delhi": "New Delhi",
}


st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🧹",
    layout="wide",
)

st.title("🧹 Messy Data Cleaning Assistant")
st.caption(
    "AI suggests cleaning rules. You review and approve them. "
    "Pandas performs every approved change."
)

with st.sidebar:
    st.header("Settings")
    st.write("**AI provider:** Groq API")
    st.write("**Data processing:** Pandas")
    st.info(
        "Your full CSV is not sent to the AI. "
        "Only column names, summary statistics and small samples are sent."
    )
    st.caption("AI-60 | Generative AI Mini-Project")


def get_api_key() -> str:
    """Read the Groq key from Streamlit Secrets or environment."""
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        key = ""
    return key or os.getenv("GROQ_API_KEY", "")


def safe_json_from_text(text: str) -> dict[str, Any]:
    """Parse JSON, including when the model wraps it in Markdown fences."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("The AI response did not contain a JSON object.")
    return json.loads(cleaned[start : end + 1])


def profile_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Calculate all data metrics locally with pandas."""
    missing_by_column = df.isna().sum().to_dict()
    blank_by_column = {}
    invalid_email_count = 0

    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            blank_by_column[col] = int(
                df[col].astype("string").str.strip().eq("").fillna(False).sum()
            )
        else:
            blank_by_column[col] = 0

    if "email" in df.columns:
        emails = df["email"].astype("string").fillna("").str.strip()
        invalid_email_count = int(
            ((emails != "") & ~emails.str.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")).sum()
        )

    duplicate_rows = int(df.duplicated().sum())
    missing_total = int(sum(missing_by_column.values()) + sum(blank_by_column.values()))

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_by_column": {k: int(v) for k, v in missing_by_column.items()},
        "blank_by_column": blank_by_column,
        "duplicate_rows": duplicate_rows,
        "invalid_email_count": invalid_email_count,
        "missing_total": missing_total,
    }


def quality_score(df: pd.DataFrame) -> int:
    """A simple transparent quality score computed locally."""
    if df.empty or len(df.columns) == 0:
        return 0

    total_cells = max(1, df.shape[0] * df.shape[1])
    missing = int(df.isna().sum().sum())

    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            missing += int(
                df[col].astype("string").str.strip().eq("").fillna(False).sum()
            )

    duplicate_penalty = int(df.duplicated().sum()) * max(1, len(df.columns))
    penalty = min(total_cells, missing + duplicate_penalty)
    return max(0, min(100, round(100 * (total_cells - penalty) / total_cells)))


def make_ai_context(df: pd.DataFrame) -> dict[str, Any]:
    """Send only a limited sample and pandas-generated profile, never the full file."""
    profile = profile_dataframe(df)
    samples = {}
    for col in df.columns:
        values = (
            df[col]
            .dropna()
            .astype(str)
            .drop_duplicates()
            .head(5)
            .tolist()
        )
        samples[col] = values

    return {
        "columns": list(df.columns),
        "profile": profile,
        "sample_values_per_column_max_5": samples,
    }


def ask_groq_for_rules(df: pd.DataFrame) -> list[dict[str, Any]]:
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError(
            "Groq API key not found. Add GROQ_API_KEY to Streamlit Secrets "
            "or your environment variables."
        )

    context = make_ai_context(df)
    system_prompt = """
You are a careful data-quality assistant. Analyze the supplied CSV profile and
small column samples. Do not invent columns. Return ONLY valid JSON in this shape:
{
  "rules": [
    {
      "column": "full_name",
      "issue": "Extra spaces and inconsistent capitalization",
      "fix": "Trim spaces and convert names to title case",
      "example_before": "  JOHN doe ",
      "example_after": "John Doe",
      "action": "normalize_name"
    }
  ]
}

Allowed action values ONLY:
trim_text, normalize_name, normalize_phone, normalize_email,
standardize_city, parse_date, remove_duplicates, fill_missing.

Rules:
- Suggest only fixes supported by the given columns and evidence.
- Do not suggest deleting rows except with remove_duplicates.
- Do not guess missing personal information.
- Do not fabricate a city mapping. For standardize_city, suggest common
  spelling/case variants only when supported by the sample values.
- For fill_missing, use an empty string only; never invent a person's data.
- Use the exact column names.
- Keep suggestions concise.
- Return an empty rules array if no safe fixes are justified.
"""

    payload = {
        "model": "llama-3.3-70b-versatile",
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": "Analyze this limited data profile and samples:\n"
                + json.dumps(context, ensure_ascii=False),
            },
        ],
    }
    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=60,
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"Groq API error ({response.status_code}): "
            f"{response.text[:500]}"
        )

    result = response.json()
    content = result["choices"][0]["message"]["content"]
    parsed = safe_json_from_text(content)
    rules = parsed.get("rules", [])
    if not isinstance(rules, list):
        raise ValueError("AI output is invalid: 'rules' must be a list.")

    validated = []
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        column = rule.get("column")
        action = rule.get("action")
        if column not in df.columns or action not in ALLOWED_ACTIONS:
            continue
        validated.append(
            {
                "column": str(column),
                "issue": str(rule.get("issue", "Data quality issue")),
                "fix": str(rule.get("fix", "Apply the suggested cleaning step")),
                "example_before": str(rule.get("example_before", "")),
                "example_after": str(rule.get("example_after", "")),
                "action": action,
            }
        )
    return validated


def apply_rule(df: pd.DataFrame, rule: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    """Execute a user-approved, allow-listed action with pandas."""
    result = df.copy()
    column = rule["column"]
    action = rule["action"]

    if action == "remove_duplicates":
        before = len(result)
        result = result.drop_duplicates().copy()
        return result, f"Removed {before - len(result)} duplicate row(s)."

    if column not in result.columns:
        raise ValueError(f"Column '{column}' no longer exists.")

    if action == "trim_text":
        result[column] = result[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )
    elif action == "normalize_name":
        result[column] = result[column].map(
            lambda value: " ".join(value.split()).title()
            if isinstance(value, str) else value
        )
    elif action == "normalize_phone":
        def clean_phone(value: Any) -> Any:
            if pd.isna(value):
                return value
            text = str(value).strip()
            digits = re.sub(r"\D", "", text)
            return digits if digits else text
        result[column] = result[column].map(clean_phone)
    elif action == "normalize_email":
        result[column] = result[column].map(
            lambda value: value.strip().lower()
            if isinstance(value, str) else value
        )
    elif action == "standardize_city":
        def clean_city(value: Any) -> Any:
            if pd.isna(value):
                return value
            cleaned = " ".join(str(value).strip().lower().split())
            return DEFAULT_CITY_MAP.get(cleaned, cleaned.title())
        result[column] = result[column].map(clean_city)
    elif action == "parse_date":
        result[column] = pd.to_datetime(
            result[column], errors="coerce", dayfirst=True
        ).dt.strftime("%Y-%m-%d")
        result[column] = result[column].fillna("")
    elif action == "fill_missing":
        result[column] = result[column].fillna("")
        if pd.api.types.is_object_dtype(result[column]) or pd.api.types.is_string_dtype(result[column]):
            result[column] = result[column].replace(r"^\s*$", "", regex=True)
    else:
        raise ValueError("This cleaning action is not allowed.")

    return result, f"Applied '{action}' to column '{column}'."


def make_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def add_log(message: str) -> None:
    st.session_state.cleaning_log.append(
        {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "message": message,
        }
    )


# Session state
if "original_df" not in st.session_state:
    st.session_state.original_df = None
if "cleaned_df" not in st.session_state:
    st.session_state.cleaned_df = None
if "rules" not in st.session_state:
    st.session_state.rules = []
if "approved" not in st.session_state:
    st.session_state.approved = set()
if "cleaning_log" not in st.session_state:
    st.session_state.cleaning_log = []
if "applied_rule_ids" not in st.session_state:
    st.session_state.applied_rule_ids = set()


uploaded_file = st.file_uploader(
    "Upload a CSV file",
    type=["csv"],
    help="The assignment dataset should contain at least 100 rows.",
)

if uploaded_file is not None:
    try:
        uploaded_file.seek(0)
        incoming_df = pd.read_csv(uploaded_file)
        if st.session_state.original_df is None or st.session_state.get("uploaded_name") != uploaded_file.name:
            st.session_state.original_df = incoming_df.copy()
            st.session_state.cleaned_df = incoming_df.copy()
            st.session_state.rules = []
            st.session_state.approved = set()
            st.session_state.cleaning_log = []
            st.session_state.applied_rule_ids = set()
            st.session_state.uploaded_name = uploaded_file.name
            add_log(f"Uploaded {uploaded_file.name} ({len(incoming_df)} rows).")
    except Exception as exc:
        st.error(f"Could not read this CSV file: {exc}")

if st.session_state.original_df is not None:
    original = st.session_state.original_df
    cleaned = st.session_state.cleaned_df

    if len(original) < 100:
        st.warning(
            f"This file has {len(original)} rows. The assignment specifies a "
            "minimum of 100 rows; use a 100+ row dataset for final submission."
        )

    missing_columns = [c for c in REQUIRED_COLUMNS if c not in original.columns]
    if missing_columns:
        st.warning(
            "The assignment's expected columns are: "
            + ", ".join(REQUIRED_COLUMNS)
            + ". Missing in this file: "
            + ", ".join(missing_columns)
        )

    st.subheader("1. Data overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(original):,}")
    c2.metric("Columns", len(original.columns))
    c3.metric("Duplicate rows", profile_dataframe(cleaned)["duplicate_rows"])
    c4.metric("Quality score", f"{quality_score(cleaned)}/100")

    with st.expander("Original data preview", expanded=True):
        st.dataframe(original.head(20), use_container_width=True)

    st.subheader("2. Data quality report")
    profile = profile_dataframe(cleaned)
    st.write("Missing values by column")
    missing_table = pd.DataFrame(
        {
            "Column": list(profile["missing_by_column"].keys()),
            "Missing": list(profile["missing_by_column"].values()),
            "Blank strings": list(profile["blank_by_column"].values()),
        }
    )
    st.dataframe(missing_table, use_container_width=True)
    st.write(
        f"- Duplicate rows: **{profile['duplicate_rows']}**\n"
        f"- Invalid email formats: **{profile['invalid_email_count']}**\n"
        f"- Total missing values: **{profile['missing_total']}**"
    )

    st.subheader("3. Ask Groq AI for cleaning suggestions")
    if st.button("✨ Analyze data and suggest cleaning rules", type="primary"):
        with st.spinner("Analyzing limited column samples with Groq..."):
            try:
                st.session_state.rules = ask_groq_for_rules(cleaned)
                st.session_state.approved = set()
                st.session_state.applied_rule_ids = set()
                add_log(
                    f"AI generated {len(st.session_state.rules)} valid suggestion(s)."
                )
                st.success(
                    f"Received {len(st.session_state.rules)} valid suggestion(s)."
                )
            except Exception as exc:
                st.error(str(exc))

    if st.session_state.rules:
        st.subheader("4. Review and approve each AI suggestion")
        st.caption(
            "No change is applied until you approve it. "
            "Unapproved suggestions are ignored."
        )

        for index, rule in enumerate(st.session_state.rules):
            rule_id = str(index)
            with st.container(border=True):
                st.markdown(f"**Suggestion {index + 1}: {rule['column']}**")
                st.write(f"**Issue:** {rule['issue']}")
                st.write(f"**Proposed fix:** {rule['fix']}")
                st.code(
                    f"Before: {rule['example_before']}\n"
                    f"After:  {rule['example_after']}\n"
                    f"Pandas action: {rule['action']}"
                )
                approved = st.checkbox(
                    "I approve this cleaning rule",
                    key=f"approve_{rule_id}",
                    value=rule_id in st.session_state.approved,
                )
                if approved:
                    st.session_state.approved.add(rule_id)
                else:
                    st.session_state.approved.discard(rule_id)

        st.write(f"Approved rules: **{len(st.session_state.approved)}**")

        if st.button("Apply approved rules with Pandas"):
            if not st.session_state.approved:
                st.warning("Approve at least one rule first.")
            else:
                working = st.session_state.cleaned_df.copy()
                before_rows = len(working)
                applied_count = 0
                for rule_id in sorted(
                    st.session_state.approved, key=lambda value: int(value)
                ):
                    if rule_id in st.session_state.applied_rule_ids:
                        continue
                    rule = st.session_state.rules[int(rule_id)]
                    try:
                        working, message = apply_rule(working, rule)
                        add_log(
                            f"Approved rule {int(rule_id) + 1}: {message}"
                        )
                        st.session_state.applied_rule_ids.add(rule_id)
                        applied_count += 1
                    except Exception as exc:
                        add_log(
                            f"Rule {int(rule_id) + 1} failed: {exc}"
                        )
                        st.error(f"Rule {int(rule_id) + 1} failed: {exc}")

                st.session_state.cleaned_df = working
                add_log(
                    f"Cleaning run finished. Rows before: {before_rows}; "
                    f"rows after: {len(working)}."
                )
                st.success(
                    f"Applied {applied_count} newly approved rule(s). "
                    f"Rows: {before_rows} → {len(working)}."
                )
                st.rerun()

    st.subheader("5. Before and after preview")
    left, right = st.columns(2)
    with left:
        st.markdown("**Before**")
        st.dataframe(original.head(15), use_container_width=True)
        st.metric("Original quality", f"{quality_score(original)}/100")
    with right:
        st.markdown("**After approved fixes**")
        st.dataframe(cleaned.head(15), use_container_width=True)
        st.metric("Cleaned quality", f"{quality_score(cleaned)}/100")

    st.subheader("6. Download cleaned data and cleaning log")
    st.download_button(
        "⬇️ Download cleaned CSV",
        data=make_csv_bytes(cleaned),
        file_name="cleaned_contacts.csv",
        mime="text/csv",
    )

    log_df = pd.DataFrame(st.session_state.cleaning_log)
    if log_df.empty:
        log_df = pd.DataFrame(columns=["time", "message"])
    st.download_button(
        "⬇️ Download cleaning log",
        data=log_df.to_csv(index=False).encode("utf-8"),
        file_name="cleaning_log.csv",
        mime="text/csv",
    )

    st.subheader("7. Test log")
    st.write(
        "For the assignment, test at least 10 inputs, including an entirely "
        "empty column and two records that differ only by letter case. "
        "Record pass/fail outcomes in your README or a separate test log."
    )
    test_rows = [
        ("CSV with required columns", "Check upload and preview"),
        ("CSV with 100+ rows", "Check minimum-row requirement"),
        ("Entirely empty column", "Check missing-value report"),
        ("Duplicate records", "Check duplicate count"),
        ("Names with extra spaces", "Check name normalization"),
        ("Names with mixed case", "Check title-case normalization"),
        ("Emails with uppercase letters", "Check lowercase normalization"),
        ("Invalid email", "Check invalid email count"),
        ("Phone numbers with symbols", "Check digit normalization"),
        ("City spelling variants", "Check city standardization"),
        ("Dates in mixed formats", "Check date parsing"),
        ("Malformed CSV", "Check upload error message"),
    ]
    test_df = pd.DataFrame(test_rows, columns=["Test input", "Expected check"])
    st.dataframe(test_df, use_container_width=True)
    st.download_button(
        "Download test checklist",
        data=test_df.to_csv(index=False).encode("utf-8"),
        file_name="test_checklist.csv",
        mime="text/csv",
    )

else:
    st.info("Upload a CSV file to begin.")
    st.markdown(
        """
        **Expected assignment columns**

        `record_id`, `full_name`, `phone`, `email`, `city`, `signup_date`

        Your final assignment dataset should contain at least 100 rows.
        """
    )

st.divider()
st.caption(
    "AI-60 | All data statistics are calculated with Pandas. "
    "AI suggestions require explicit user approval before execution."
)
