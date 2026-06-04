#!/usr/bin/env python3
"""
Issue Classifier — Turn FieldDiffs into scored Issue objects.

Key design changes vs. V3:

* Deductions & issue-type constants are imported from `scoring_config`
  (single source of truth across the system).
* Issue-type deductions are applied per-issue with severity-aware values
  via `deduction_for(issue_type, severity)`.
* Each Issue carries cleaned candidate/ground_truth values, explanation,
  and evidence_snippet — consumed by the UI for "click-through" evidence.
* Expression-diff gate: for issues that could be semantically equivalent
  (partial match, wording differences without content change), the classifier
  first runs `field_comparators.quick_heuristic_equivalence`.  If that
  returns `None` ("uncertain") and an optional `llm_validator` callable is
  provided, it defers the decision to the LLM.  Equivalent pairs are
  silently dropped instead of being reported as expression_diff issues.

The issue_type field in the Issue dataclass is a plain string (one of the
`IssueType` enum values), which keeps the resulting JSON easy to consume
without dataclass/Enum imports on the client side.
"""

from __future__ import annotations

from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass, field as _field

from reviewer_scripts.scoring_config import (
    DEDUCTIONS,
    deduction_for,
    field_dimension,
    IssueType,
)


# ===========================================================================
# Issue dataclass
# ===========================================================================
@dataclass
class Issue:
    """A single classified, scored issue."""
    field_name: str
    issue_type: str             # IssueType.value — plain string for JSON round-trip
    severity: str               # "high" | "medium" | "low"
    candidate_value: Any
    ground_truth_value: Any
    description: str
    deduction: int              # severity-aware, resolved via deduction_for()
    rule_id: str
    explanation: str = ""
    evidence_snippet: str = ""
    cleaned_candidate: str = ""
    cleaned_ground_truth: str = ""


# ===========================================================================
# IssueClassifier
# ===========================================================================
class IssueClassifier:
    """Classify FieldDiff objects into Issue objects with score."""

    def __init__(self, llm_validator: Optional[Callable[[str, Any, Any], bool]] = None):
        """
        Args:
            llm_validator: Optional callable(field_name, candidate, gt) -> bool.
                Return True when the two are *semantically equivalent* — the
                issue is then suppressed.  If None, only the local heuristic
                is used and partial matches are reported conservatively.
        """
        self.issues: List[Issue] = []
        self.llm_validator = llm_validator

    # ------------------------------------------------------------------
    # Base (factual + completeness) fields
    # ------------------------------------------------------------------
    def classify_base_field(
        self,
        field_name: str,
        match_level: str,
        match_type: str,
        candidate_value: Any,
        ground_truth_value: Any,
        explanation: str = "",
    ) -> List[Issue]:
        """Classify a factual / completeness field diff.

        Returns a (possibly empty) Issue list.
        """
        issues: List[Issue] = []
        dim = field_dimension(field_name)

        if dim == "factual" and match_level == "mismatch":
            issues.append(Issue(
                field_name=field_name,
                issue_type=IssueType.FACTUAL_ERROR.value,
                severity="high",
                candidate_value=candidate_value,
                ground_truth_value=ground_truth_value,
                description=(
                    f"Factual error in `{field_name}`: the article statement "
                    f"does not match the SOP reference. "
                    + (explanation[:200] if explanation else "")
                ).strip(),
                deduction=deduction_for(IssueType.FACTUAL_ERROR.value, "high"),
                rule_id=f"F-{field_name[:6].upper()}-01",
                explanation=explanation,
            ))

        if dim == "completeness":
            if match_level == "mismatch":
                if match_type == "candidate_extra" or not candidate_value:
                    severity = "high"
                    issues.append(Issue(
                        field_name=field_name,
                        issue_type=IssueType.MISSING_INFO.value,
                        severity=severity,
                        candidate_value=candidate_value,
                        ground_truth_value=ground_truth_value,
                        description=(
                            f"Missing information for `{field_name}`: the SOP "
                            f"covers this but the article omits it. "
                            + (explanation[:200] if explanation else "")
                        ).strip(),
                        deduction=deduction_for(IssueType.MISSING_INFO.value, severity),
                        rule_id=f"M-{field_name[:6].upper()}-01",
                        explanation=explanation,
                    ))
                else:
                    # article has content, SOP has content, but they disagree
                    severity = "medium"
                    issues.append(Issue(
                        field_name=field_name,
                        issue_type=IssueType.MISSING_INFO.value,
                        severity=severity,
                        candidate_value=candidate_value,
                        ground_truth_value=ground_truth_value,
                        description=(
                            f"Content in `{field_name}` differs from the reference. "
                            + (explanation[:200] if explanation else "")
                        ).strip(),
                        deduction=deduction_for(IssueType.MISSING_INFO.value, severity),
                        rule_id=f"M-{field_name[:6].upper()}-02",
                        explanation=explanation,
                    ))
            elif match_level == "partial":
                # Gate through semantic equivalence (may drop the issue).
                if self._is_semantically_equivalent(
                    field_name, candidate_value, ground_truth_value,
                ):
                    pass  # suppress — same meaning, different wording
                else:
                    severity = "low"
                    issues.append(Issue(
                        field_name=field_name,
                        issue_type=IssueType.MISSING_INFO.value,
                        severity=severity,
                        candidate_value=candidate_value,
                        ground_truth_value=ground_truth_value,
                        description=(
                            f"`{field_name}` partially matches the SOP reference — "
                            f"some content may be missing or phrased differently. "
                            + (explanation[:200] if explanation else "")
                        ).strip(),
                        deduction=deduction_for(IssueType.MISSING_INFO.value, severity),
                        rule_id=f"M-{field_name[:6].upper()}-03",
                        explanation=explanation,
                    ))

        # Candidate-only (SOP has nothing, article has content)
        if match_type == "candidate_extra":
            issues.append(Issue(
                field_name=field_name,
                issue_type=IssueType.REDUNDANT_INFO.value,
                severity="low",
                candidate_value=candidate_value,
                ground_truth_value=ground_truth_value,
                description=(
                    f"Redundant info: `{field_name}` mentions content not referenced "
                    f"in the SOP — likely harmless, worth a glance. "
                    + (explanation[:200] if explanation else "")
                ).strip(),
                deduction=deduction_for(IssueType.REDUNDANT_INFO.value),
                rule_id=f"R-{field_name[:6].upper()}-01",
                explanation=explanation,
            ))

        # Factual partial match — gated through the expression-diff check.
        if dim == "factual" and match_level == "partial":
            if not self._is_semantically_equivalent(
                field_name, candidate_value, ground_truth_value,
            ):
                issues.append(Issue(
                    field_name=field_name,
                    issue_type=IssueType.EXPRESSION_DIFF.value,
                    severity="low",
                    candidate_value=candidate_value,
                    ground_truth_value=ground_truth_value,
                    description=(
                        f"Wording for `{field_name}` differs from the reference but "
                        f"meaning may be equivalent. "
                        + (explanation[:200] if explanation else "")
                    ).strip(),
                    deduction=deduction_for(IssueType.EXPRESSION_DIFF.value),
                    rule_id=f"E-{field_name[:6].upper()}-01",
                    explanation=explanation,
                ))

        return issues

    # ------------------------------------------------------------------
    # Expression-diff semantic equivalence gate
    # ------------------------------------------------------------------
    def _is_semantically_equivalent(
        self,
        field_name: str,
        candidate_value: Any,
        ground_truth_value: Any,
    ) -> bool:
        """True <=> candidate & ground truth mean the same thing.

        Strategy:
        1. Local heuristic via field_comparators.
        2. If uncertain + llm_validator is provided → ask the LLM.
        3. Default: report the issue (conservative).
        """
        from reviewer_scripts.field_comparators import (
            quick_heuristic_equivalence,
        )
        heuristic = quick_heuristic_equivalence(
            field_name, candidate_value, ground_truth_value,
        )
        if heuristic is True:
            return True
        if heuristic is False:
            return False
        # Uncertain — try LLM validator.
        if self.llm_validator is not None:
            try:
                return bool(self.llm_validator(
                    field_name, candidate_value, ground_truth_value,
                ))
            except Exception:
                pass
        return False  # conservative: keep the issue

    # ------------------------------------------------------------------
    # Usability fields
    # ------------------------------------------------------------------
    def classify_usability_field(
        self,
        field_name: str,
        match_level: str,
        match_type: str,
        candidate_value: Any,
        ground_truth_value: Any,
    ) -> List[Issue]:
        """Score usability fields.

        * `usability_deeplinks` & `usability_user_tips` are compared to SOP
          (the SOP may call out expected links / tips).
        * `usability_navigation_clarity` & `usability_step_self_containment`
          are self-evaluated from the candidate (dict-based).
        """
        issues: List[Issue] = []

        if field_name == "usability_deeplinks":
            gt_has = bool(ground_truth_value) and (
                isinstance(ground_truth_value, list) and len(ground_truth_value) > 0
            )
            cand_has = bool(candidate_value) and (
                isinstance(candidate_value, list) and len(candidate_value) > 0
            )
            if gt_has and not cand_has:
                issues.append(Issue(
                    field_name=field_name,
                    issue_type=IssueType.USABILITY_MISSING.value,
                    severity="medium",
                    candidate_value=candidate_value,
                    ground_truth_value=ground_truth_value,
                    description=(
                        "Deep links are present in the SOP but missing from the article — "
                        "readers may struggle to navigate from here."
                    ),
                    deduction=deduction_for(IssueType.USABILITY_MISSING.value, "medium"),
                    rule_id="U-DL-01",
                ))
            elif gt_has and cand_has:
                g_set = {str(x).strip() for x in ground_truth_value}
                c_set = {str(x).strip() for x in candidate_value}
                if g_set != c_set and not c_set.issubset(g_set):
                    issues.append(Issue(
                        field_name=field_name,
                        issue_type=IssueType.USABILITY_ISSUE.value,
                        severity="low",
                        candidate_value=candidate_value,
                        ground_truth_value=ground_truth_value,
                        description=(
                            "Deeplinks inconsistent between the article and the SOP — "
                            "URLs point to different destinations or use different formats."
                        ),
                        deduction=deduction_for(IssueType.USABILITY_ISSUE.value, "low"),
                        rule_id="U-DL-02",
                    ))

        if field_name == "usability_navigation_clarity":
            if isinstance(candidate_value, dict):
                if not candidate_value.get("entry_path_complete"):
                    issues.append(Issue(
                        field_name=field_name,
                        issue_type=IssueType.USABILITY_MISSING.value,
                        severity="medium",
                        candidate_value=candidate_value,
                        ground_truth_value=ground_truth_value,
                        description="Entry path missing or incomplete — unclear how to reach the described screen.",
                        deduction=deduction_for(IssueType.USABILITY_MISSING.value, "medium"),
                        rule_id="U-NC-01",
                    ))
                if candidate_value.get("depth_level", 0) > 5:
                    issues.append(Issue(
                        field_name=field_name,
                        issue_type=IssueType.USABILITY_ISSUE.value,
                        severity="low",
                        candidate_value=candidate_value,
                        ground_truth_value=ground_truth_value,
                        description="Path too deep (>5 levels) without shortcut links.",
                        deduction=deduction_for(IssueType.USABILITY_ISSUE.value, "low"),
                        rule_id="U-NC-02",
                    ))

        if field_name == "usability_step_self_containment":
            if isinstance(candidate_value, dict):
                ratio = float(candidate_value.get("self_containment_ratio") or 1.0)
                if ratio < 0.7:
                    issues.append(Issue(
                        field_name=field_name,
                        issue_type=IssueType.USABILITY_MISSING.value,
                        severity="medium",
                        candidate_value=candidate_value,
                        ground_truth_value=ground_truth_value,
                        description=(
                            f"Steps reference external content without linking them "
                            f"(self-containment ratio {ratio:.0%})."
                        ),
                        deduction=deduction_for(IssueType.USABILITY_MISSING.value, "medium"),
                        rule_id="U-SS-01",
                    ))

        if field_name == "usability_user_tips":
            if (
                match_level == "mismatch"
                and (match_type == "candidate_missing" or match_type == "candidate_empty" or not candidate_value)
            ):
                issues.append(Issue(
                    field_name=field_name,
                    issue_type=IssueType.USABILITY_MISSING.value,
                    severity="low",
                    candidate_value=candidate_value,
                    ground_truth_value=ground_truth_value,
                    description=(
                        "High-risk operation missing tips / warnings — readers may benefit "
                        "from a brief heads-up."
                    ),
                    deduction=deduction_for(IssueType.USABILITY_MISSING.value, "low"),
                    rule_id="U-UT-01",
                ))

        return issues

    # ------------------------------------------------------------------
    # Brand fields
    # ------------------------------------------------------------------
    def classify_brand_field(
        self,
        field_name: str,
        match_level: str,
        match_type: str,
        candidate_value: Any,
        ground_truth_value: Any,
    ) -> List[Issue]:
        """Brand field scoring.

        These are *self-evaluated* from the candidate article — never compared
        against the SOP ground truth.
        """
        issues: List[Issue] = []

        if field_name == "brand_voice" and isinstance(candidate_value, dict):
            scores = candidate_value.get("scores") or {}
            deductions = candidate_value.get("deductions") or []
            dim_display = {
                "inclusivity": "Inclusivity",
                "naturalness": "Natural tone",
                "clarity":     "Clarity",
                "tone":        "Tone",
            }

            for dim_key, score_val in scores.items():
                try:
                    score = int(score_val)
                except (TypeError, ValueError):
                    continue

                reason = ""
                for d in deductions:
                    if d.get("dimension") == dim_key:
                        reason = d.get("reason") or ""
                        break

                dim_label = dim_display.get(dim_key, dim_key.title())

                if score == 3:
                    issues.append(Issue(
                        field_name=field_name,
                        issue_type=IssueType.BRAND_DEVIATION.value,
                        severity="low",
                        candidate_value=f"[{dim_label}] score=3/5",
                        ground_truth_value=None,
                        description=(
                            f"[{dim_label}] {reason or 'could be more aligned with our voice guidelines'}."
                        ),
                        deduction=deduction_for(IssueType.BRAND_DEVIATION.value, "low"),
                        rule_id=f"B-BV-{dim_key[:3].upper()}",
                        explanation=reason,
                    ))
                elif score == 2:
                    issues.append(Issue(
                        field_name=field_name,
                        issue_type=IssueType.BRAND_VIOLATION.value,
                        severity="medium",
                        candidate_value=f"[{dim_label}] score=2/5",
                        ground_truth_value=None,
                        description=(
                            f"[{dim_label}] {reason or 'significantly off-brand — please rephrase'}."
                        ),
                        deduction=deduction_for(IssueType.BRAND_VIOLATION.value, "medium"),
                        rule_id=f"B-BV-{dim_key[:3].upper()}",
                        explanation=reason,
                    ))
                elif score <= 1:
                    issues.append(Issue(
                        field_name=field_name,
                        issue_type=IssueType.BRAND_VIOLATION.value,
                        severity="high",
                        candidate_value=f"[{dim_label}] score={score}/5",
                        ground_truth_value=None,
                        description=(
                            f"[{dim_label}] {reason or 'severely non-compliant — needs rewrite'}."
                        ),
                        deduction=deduction_for(IssueType.BRAND_VIOLATION.value, "high"),
                        rule_id=f"B-BV-{dim_key[:3].upper()}",
                        explanation=reason,
                    ))

            # Score=4 with a note — still flag as soft deviation
            for d in deductions:
                dim = d.get("dimension", "")
                sc = scores.get(dim, 5)
                if sc >= 4 and d.get("reason"):
                    label = dim_display.get(dim, dim.title())
                    issues.append(Issue(
                        field_name=field_name,
                        issue_type=IssueType.BRAND_DEVIATION.value,
                        severity="low",
                        candidate_value=d.get("original_text", ""),
                        ground_truth_value=d.get("suggestion", ""),
                        description=f"[{label}] {d['reason']}",
                        deduction=deduction_for(IssueType.BRAND_DEVIATION.value, "low"),
                        rule_id="B-BV-NOTE",
                        explanation=d.get("reason", ""),
                    ))

        if field_name == "brand_prohibited_words" and candidate_value:
            # candidate_value is a list of matches like:
            #   [{"word": ..., "category": ..., "context": ...}, ...]
            # but also accept a flat list of strings.
            normalized: List[Dict[str, str]] = []
            if isinstance(candidate_value, list):
                for item in candidate_value:
                    if isinstance(item, dict):
                        normalized.append({
                            "word": str(item.get("word") or item.get("token") or item.get("match") or str(item)),
                            "category": str(item.get("category") or item.get("type") or "unknown"),
                            "context": str(item.get("context") or ""),
                        })
                    else:
                        normalized.append({
                            "word": str(item),
                            "category": "unknown",
                            "context": "",
                        })

            category_to_issue = {
                "absolute":     (IssueType.BRAND_VIOLATION.value, "high",   "Absolute claim"),
                "exaggerated":  (IssueType.BRAND_VIOLATION.value, "high",   "Exaggerated / marketing tone"),
                "competitive":  (IssueType.BRAND_VIOLATION.value, "high",   "Competitor negativity"),
                "threatening":  (IssueType.BRAND_VIOLATION.value, "high",   "Threatening language"),
                "commanding":   (IssueType.BRAND_DEVIATION.value, "medium", "Commanding / pushy tone"),
                "exclusionary": (IssueType.BRAND_DEVIATION.value, "medium", "Exclusionary language"),
                "informal":     (IssueType.BRAND_DEVIATION.value, "medium", "Inappropriately informal"),
            }

            for item in normalized:
                cat = item.get("category", "unknown")
                cfg = category_to_issue.get(cat)
                if cfg:
                    itype, severity, desc = cfg
                    issues.append(Issue(
                        field_name=field_name,
                        issue_type=itype,
                        severity=severity,
                        candidate_value=item.get("word", ""),
                        ground_truth_value=None,
                        description=f"{desc}: `{item.get('word', '')}`",
                        deduction=deduction_for(itype, severity),
                        rule_id=f"B-PW-{cat[:3].upper()}",
                        evidence_snippet=item.get("context", "")[:300],
                    ))
                else:
                    # Unknown category — soft deviation
                    issues.append(Issue(
                        field_name=field_name,
                        issue_type=IssueType.BRAND_DEVIATION.value,
                        severity="low",
                        candidate_value=item.get("word", ""),
                        ground_truth_value=None,
                        description=f"Prohibited word ({cat}): `{item.get('word', '')}`",
                        deduction=deduction_for(IssueType.BRAND_DEVIATION.value, "low"),
                        rule_id="B-PW-UNK",
                        evidence_snippet=item.get("context", "")[:300],
                    ))

        return issues

    # ------------------------------------------------------------------
    # Single-entry classify — used by classify_all
    # ------------------------------------------------------------------
    def classify(
        self,
        field_name: str,
        match_level: str,
        match_type: str,
        candidate_value: Any,
        ground_truth_value: Any,
        explanation: str = "",
    ) -> List[Issue]:
        dim = field_dimension(field_name)
        if dim == "usability":
            return self.classify_usability_field(
                field_name, match_level, match_type,
                candidate_value, ground_truth_value,
            )
        if dim == "brand":
            return self.classify_brand_field(
                field_name, match_level, match_type,
                candidate_value, ground_truth_value,
            )
        # factual / completeness / unknown → base handler
        return self.classify_base_field(
            field_name, match_level, match_type,
            candidate_value, ground_truth_value,
            explanation=explanation,
        )

    # ------------------------------------------------------------------
    # Batch entry point
    # ------------------------------------------------------------------
    def classify_all(self, diffs: List[Dict]) -> List[Issue]:
        """Classify a list of diff-dicts from DiffEngine.compare_schemas()."""
        self.issues = []
        for d in diffs:
            field_name = d.get("field_name", "")
            match_level = d.get("match_level", "")
            match_type = d.get("match_type", "")
            candidate_value = d.get("candidate_value")
            ground_truth_value = d.get("ground_truth_value")
            explanation = d.get("explanation", "") or ""
            cleaned_cand = str(d.get("cleaned_candidate") or "")[:300]
            cleaned_gt = str(d.get("cleaned_ground_truth") or "")[:300]

            new_issues = self.classify(
                field_name=field_name,
                match_level=match_level,
                match_type=match_type,
                candidate_value=candidate_value,
                ground_truth_value=ground_truth_value,
                explanation=explanation,
            )
            for issue in new_issues:
                if cleaned_cand and not issue.cleaned_candidate:
                    issue.cleaned_candidate = cleaned_cand
                if cleaned_gt and not issue.cleaned_ground_truth:
                    issue.cleaned_ground_truth = cleaned_gt
                self.issues.append(issue)

        return self.issues

    def get_summary(self) -> Dict:
        if not self.issues:
            return {
                "total": 0,
                "by_type": {},
                "by_severity": {},
                "total_deduction": 0,
            }
        by_type: Dict[str, int] = {}
        by_severity: Dict[str, int] = {}
        total_deduction = 0
        for issue in self.issues:
            by_type[issue.issue_type] = by_type.get(issue.issue_type, 0) + 1
            by_severity[issue.severity] = by_severity.get(issue.severity, 0) + 1
            total_deduction += issue.deduction
        return {
            "total": len(self.issues),
            "by_type": by_type,
            "by_severity": by_severity,
            "total_deduction": total_deduction,
        }


# ===========================================================================
# CLI
# ===========================================================================
def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Issue Classifier V4")
    parser.add_argument("--diffs", "-d", required=True, help="Diffs JSON file")
    parser.add_argument("-o", "--output", help="Output JSON file")

    args = parser.parse_args()
    diff_data = json.loads(Path(args.diffs).read_text(encoding="utf-8"))
    diffs = diff_data.get("differences", [])

    classifier = IssueClassifier()
    issues = classifier.classify_all(diffs)

    result = {
        "summary": classifier.get_summary(),
        "issues": [
            {
                "field_name": i.field_name,
                "issue_type": i.issue_type,
                "severity": i.severity,
                "candidate_value": i.candidate_value,
                "ground_truth_value": i.ground_truth_value,
                "description": i.description,
                "deduction": i.deduction,
                "rule_id": i.rule_id,
                "explanation": i.explanation,
                "cleaned_candidate": i.cleaned_candidate,
                "cleaned_ground_truth": i.cleaned_ground_truth,
                "evidence_snippet": i.evidence_snippet,
            }
            for i in issues
        ],
    }

    output = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(output, encoding="utf-8")
        print(f"Output written to: {args.output}")
    else:
        print(output)


if __name__ == "__main__":
    main()
