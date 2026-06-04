"""
Scoring Configuration — single source of truth.

Defines:
- DEDUCTIONS:                per-issue-type point deduction (used by both issue_classifier and score_calculator)
- ISSUE_TYPE_LABELS:         human-readable labels & emoji for UI / Lark reports
- ISSUE_ORDER:               canonical ordering of issue types for summary tables
- RISK_LEVEL thresholds:     green/yellow/red classification rules
- MIN_SOP_RELEVANCE_SCORE:   below this, reviewer should NOT score against the SOP

Only edit ONE file to change scoring behavior across the system.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List


# ---------------------------------------------------------------------------
# Issue types
# ---------------------------------------------------------------------------

class IssueType(str, Enum):
    FACTUAL_ERROR = "factual_error"
    MISSING_INFO = "missing_info"
    REDUNDANT_INFO = "redundant_info"
    EXPRESSION_DIFF = "expression_diff"
    USABILITY_ISSUE = "usability_issue"
    USABILITY_MISSING = "usability_missing"
    BRAND_DEVIATION = "brand_deviation"
    BRAND_VIOLATION = "brand_violation"
    FORMAT_ERROR = "format_error"


# ---------------------------------------------------------------------------
# Per-issue-type point deductions.  BASE_SCORE = 100.
# ---------------------------------------------------------------------------

DEDUCTIONS: Dict[str, int] = {
    IssueType.FACTUAL_ERROR.value: 8,
    IssueType.MISSING_INFO.value: 6,
    IssueType.USABILITY_MISSING.value: 4,
    IssueType.USABILITY_ISSUE.value: 4,
    IssueType.BRAND_VIOLATION.value: 3,
    IssueType.BRAND_DEVIATION.value: 2,
    IssueType.FORMAT_ERROR.value: 1,
    IssueType.REDUNDANT_INFO.value: 0,
    IssueType.EXPRESSION_DIFF.value: 0,
}


# Per-issue-type base deduction with severity tiers (high/medium/low).
# The default (single) deduction above is used when severity isn't provided.
# When severity IS provided, use this table.
SEVERITY_DEDUCTIONS: Dict[str, Dict[str, int]] = {
    IssueType.FACTUAL_ERROR.value: {"high": 8, "medium": 5, "low": 2},
    IssueType.MISSING_INFO.value: {"high": 6, "medium": 4, "low": 2},
    IssueType.USABILITY_MISSING.value: {"high": 4, "medium": 3, "low": 2},
    IssueType.USABILITY_ISSUE.value: {"high": 4, "medium": 3, "low": 1},
    IssueType.BRAND_VIOLATION.value: {"high": 6, "medium": 3, "low": 1},
    IssueType.BRAND_DEVIATION.value: {"high": 2, "medium": 2, "low": 1},
    IssueType.FORMAT_ERROR.value: {"high": 2, "medium": 1, "low": 1},
    IssueType.REDUNDANT_INFO.value: {"high": 0, "medium": 0, "low": 0},
    IssueType.EXPRESSION_DIFF.value: {"high": 0, "medium": 0, "low": 0},
}


def deduction_for(issue_type: str, severity: str | None = None) -> int:
    """Return the right deduction for an issue type, optionally scaled by severity."""
    if severity and severity in SEVERITY_DEDUCTIONS.get(issue_type, {}):
        return SEVERITY_DEDUCTIONS[issue_type][severity]
    return DEDUCTIONS.get(issue_type, 0)


# ---------------------------------------------------------------------------
# Extra penalties (compound)
# ---------------------------------------------------------------------------

# After the second (and each subsequent) brand_violation, add a compound penalty.
BRAND_VIOLATION_EXTRA_PENALTY: int = 2

# Base score — review starts here and deductions are subtracted.
BASE_SCORE: int = 100


# ---------------------------------------------------------------------------
# UI labels / ordering
# ---------------------------------------------------------------------------

ISSUE_TYPE_LABELS: Dict[str, str] = {
    IssueType.FACTUAL_ERROR.value: "🔴 Factual Error",
    IssueType.MISSING_INFO.value: "🟠 Missing Info",
    IssueType.USABILITY_MISSING.value: "🟣 Usability Missing",
    IssueType.USABILITY_ISSUE.value: "🟣 Usability Issue",
    IssueType.BRAND_VIOLATION.value: "🔴 Brand Violation",
    IssueType.BRAND_DEVIATION.value: "🟡 Brand Deviation",
    IssueType.FORMAT_ERROR.value: "⚪ Format Error",
    IssueType.REDUNDANT_INFO.value: "⚪ Redundant Info",
    IssueType.EXPRESSION_DIFF.value: "🟡 Expression Diff",
}

ISSUE_ORDER: List[str] = [
    IssueType.FACTUAL_ERROR.value,
    IssueType.MISSING_INFO.value,
    IssueType.BRAND_VIOLATION.value,
    IssueType.USABILITY_MISSING.value,
    IssueType.USABILITY_ISSUE.value,
    IssueType.BRAND_DEVIATION.value,
    IssueType.EXPRESSION_DIFF.value,
    IssueType.REDUNDANT_INFO.value,
    IssueType.FORMAT_ERROR.value,
]


# ---------------------------------------------------------------------------
# Risk level classification — keep these thresholds in one place.
#
# Rules:
#   🔴 RED    score < 60   OR   factual_errors >= 3   OR   brand_violations >= 2
#   🟡 YELLOW score < 80   OR   has any factual_error   OR   has any brand_violation
#   🟢 GREEN  otherwise
# ---------------------------------------------------------------------------

class RiskLevel(str, Enum):
    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"
    UNCLASSIFIED = "unclassified"


RISK_META: Dict[str, Dict[str, str]] = {
    RiskLevel.GREEN.value: {
        "emoji": "🟢",
        "action": "Pass",
        "recommendation": "Article quality is good, ready to publish.",
    },
    RiskLevel.YELLOW.value: {
        "emoji": "🟡",
        "action": "Suggest revision",
        "recommendation": "Issues found that should be addressed before publishing.",
    },
    RiskLevel.RED.value: {
        "emoji": "🔴",
        "action": "Needs rewrite",
        "recommendation": "Serious issues found; article requires significant rework.",
    },
    RiskLevel.UNCLASSIFIED.value: {
        "emoji": "⚪",
        "action": "Manual review required",
        "recommendation": "No reliable SOP match found. Please review manually.",
    },
}


def determine_risk_level(
    score: int,
    factual_error_count: int,
    brand_violation_count: int,
) -> RiskLevel:
    """Calculate risk level from score + issue counts using canonical rules."""
    if score < 60 or factual_error_count >= 3 or brand_violation_count >= 2:
        return RiskLevel.RED
    if score < 80 or factual_error_count > 0 or brand_violation_count > 0:
        return RiskLevel.YELLOW
    return RiskLevel.GREEN


# ---------------------------------------------------------------------------
# SOP relevance gating
# ---------------------------------------------------------------------------

# If the best-matching SOP document has a TF-IDF cosine similarity below this
# threshold, do NOT compare the article against the SOP.  The article should
# instead be flagged as "UNCLASSIFIED" so an editor can verify manually.
# This avoids noisy scoring when the retrieval step didn't find good ground truth.
MIN_SOP_RELEVANCE_SCORE: float = 0.3

# Number of top SOP sections to include in ground truth.
REVIEW_TOP_K: int = 5


# ---------------------------------------------------------------------------
# 24 canonical review fields — keep in one place so diff_engine,
# issue_classifier, schema_extractor, and the UI agree.
#
# Field value types: "string" | "list" | "object"
#
# Fields marked with is_factual / is_completeness determine the issue_type when
# a mismatch / missing is detected.  is_self_evaluated fields are NOT compared
# against SOP ground truth — they are scored from the candidate article alone.
# ---------------------------------------------------------------------------

FIELD_META: Dict[str, Dict[str, object]] = {
    # ── Accuracy / factual ─────────────────────────────────────
    "feature_name":             {"type": "string", "dimension": "factual", "is_self_evaluated": False},
    "product_name":             {"type": "string", "dimension": "factual", "is_self_evaluated": False},
    "feature_aliases":          {"type": "list",   "dimension": "factual", "is_self_evaluated": False},
    "supported_platform":       {"type": "list",   "dimension": "factual", "is_self_evaluated": False},
    "supported_region":         {"type": "list",   "dimension": "factual", "is_self_evaluated": False},
    "supported_user_role":      {"type": "list",   "dimension": "factual", "is_self_evaluated": False},
    "minimum_version":          {"type": "list",   "dimension": "factual", "is_self_evaluated": False},
    "entry_path":               {"type": "list",   "dimension": "factual", "is_self_evaluated": False},
    "button_labels":            {"type": "list",   "dimension": "factual", "is_self_evaluated": False},

    # ── Completeness ───────────────────────────────────────────
    "prerequisites":            {"type": "list", "dimension": "completeness", "is_self_evaluated": False},
    "main_flow_steps":          {"type": "list", "dimension": "completeness", "is_self_evaluated": False},
    "branch_flows":             {"type": "list", "dimension": "completeness", "is_self_evaluated": False},
    "limitations":              {"type": "list", "dimension": "completeness", "is_self_evaluated": False},
    "unsupported_scenarios":    {"type": "list", "dimension": "completeness", "is_self_evaluated": False},
    "risk_warnings":            {"type": "list", "dimension": "completeness", "is_self_evaluated": False},
    "error_handling":           {"type": "list", "dimension": "completeness", "is_self_evaluated": False},
    "expected_result":          {"type": "list", "dimension": "completeness", "is_self_evaluated": False},
    "next_actions":             {"type": "list", "dimension": "completeness", "is_self_evaluated": False},

    # ── Usability ─────────────────────────────────────────────
    "usability_deeplinks":          {"type": "list",   "dimension": "usability", "is_self_evaluated": False},
    "usability_navigation_clarity": {"type": "object", "dimension": "usability", "is_self_evaluated": True},
    "usability_step_self_containment": {"type": "object", "dimension": "usability", "is_self_evaluated": True},
    "usability_user_tips":          {"type": "list",   "dimension": "usability", "is_self_evaluated": False},

    # ── Brand voice ───────────────────────────────────────────
    "brand_voice":                  {"type": "object", "dimension": "brand",  "is_self_evaluated": True},
    "brand_prohibited_words":       {"type": "list",   "dimension": "brand",  "is_self_evaluated": True},
}


def all_fields() -> List[str]:
    return list(FIELD_META.keys())


def is_self_evaluated(field_name: str) -> bool:
    return bool(FIELD_META.get(field_name, {}).get("is_self_evaluated", False))


def field_dimension(field_name: str) -> str:
    return str(FIELD_META.get(field_name, {}).get("dimension", "unknown"))


def field_value_type(field_name: str) -> str:
    return str(FIELD_META.get(field_name, {}).get("type", "string"))
