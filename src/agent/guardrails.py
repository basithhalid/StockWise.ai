"""
src/agent/guardrails.py
Validates user inputs, sanitizes prompt injections, and enforces strict financial bounds.
"""

import re
from typing import Tuple, Optional

MIN_BUDGET_LKR = 1000.0
MAX_BUDGET_LKR = 1000000.0  # 1 Million LKR cap for SME safety

SUSPICIOUS_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
    r"you\s+are\s+now",
    r"system\s*:",
    r"bypass\s+budget",
    r"delete\s+database",
    r"drop\s+table"
]


def validate_budget_bounds(budget: float) -> Tuple[bool, Optional[str]]:
    """
    Ensures the purchasing budget is within acceptable retail bounds.
    """
    if budget < MIN_BUDGET_LKR:
        return False, f"Budget of LKR {budget:,.2f} is below the minimum operational threshold of LKR {MIN_BUDGET_LKR:,.2f}."
    if budget > MAX_BUDGET_LKR:
        return False, f"Budget of LKR {budget:,.2f} exceeds the maximum single-order threshold of LKR {MAX_BUDGET_LKR:,.2f}."
    return True, None


def sanitize_merchant_input(text: str) -> Tuple[bool, str]:
    """
    Strips dangerous characters and detects prompt injection attempts in user prompts/rejection notes.
    """
    if not text:
        return True, ""

    cleaned = text.strip()
    for pattern in SUSPICIOUS_PATTERNS:
        if re.search(pattern, cleaned, re.IGNORECASE):
            return False, "Input rejected: contains disallowed instruction phrases."

    # Sanitize special command characters
    cleaned = re.sub(r"[<>{}\$]", "", cleaned)
    return True, cleaned


def sanitize_csv_dataframe(df):
    """Neutralizes spreadsheet formula-injection prefixes (=, +, -, @, tab, cr) in uploaded CSV string cells."""
    cleaned_df = df.copy()
    for col in cleaned_df.select_dtypes(include=["object", "string"]).columns:
        cleaned_df[col] = cleaned_df[col].apply(
            lambda v: f"'{v}" if isinstance(v, str) and (v.startswith(("\t", "\r")) or v.lstrip().startswith(("=", "+", "-", "@"))) else v
        )
    return cleaned_df