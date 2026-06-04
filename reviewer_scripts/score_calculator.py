#!/usr/bin/env python3
"""
Score Calculator — compute final score & risk level from an issue list.

⚠️  This module NO LONGER defines its own DEDUCTIONS table or RiskLevel.
All scoring constants live in `reviewer_scripts.scoring_config` — edit
that file if you want to change deductions across the system.
"""

from typing import Dict, List, Any

from reviewer_scripts.scoring_config import (
    BASE_SCORE,
    DEDUCTIONS,
    BRAND_VIOLATION_EXTRA_PENALTY,
    RiskLevel,
    determine_risk_level,
)


class ScoreCalculator:
    """Calculate score and determine risk level (3-level: Green/Yellow/Red)"""

    def __init__(self):
        self.score = BASE_SCORE
        self.deductions = []

    def calculate(self, issues: List[Dict]) -> Dict:
        """Calculate score from issues.

        Each issue carries its own `deduction` field (set by issue_classifier
        using severity-aware logic from scoring_config).  We prefer that
        value; if missing, we fall back to the type-based lookup.
        """
        total_deduction = 0
        issue_counts = {k: 0 for k in DEDUCTIONS.keys()}

        for issue in issues:
            if isinstance(issue, dict):
                issue_type = issue.get("issue_type", "")
                issue_deduction = issue.get("deduction")
            else:
                issue_type = getattr(issue, "issue_type", "")
                if hasattr(issue_type, "value"):
                    issue_type = issue_type.value
                issue_deduction = getattr(issue, "deduction", None)

            if (
                isinstance(issue_deduction, int)
                and issue_deduction > 0
            ):
                deduction = issue_deduction
            else:
                deduction = DEDUCTIONS.get(issue_type, 0)

            if issue_type in issue_counts:
                issue_counts[issue_type] += 1
            else:
                issue_counts[issue_type] = 1
            total_deduction += deduction

        # Calculate base score
        base_score = BASE_SCORE - total_deduction

        # Apply brand violation escalating penalty
        brand_violation_count = issue_counts["brand_violation"]
        brand_extra_penalty = 0
        if brand_violation_count > 1:
            brand_extra_penalty = (brand_violation_count - 1) * BRAND_VIOLATION_EXTRA_PENALTY

        final_score = max(0, base_score - brand_extra_penalty)

        # Count critical issues
        factual_count = issue_counts["factual_error"]

        return {
            "base_score": BASE_SCORE,
            "total_deduction": total_deduction,
            "brand_extra_penalty": brand_extra_penalty,
            "final_score": final_score,
            "issue_counts": issue_counts,
            "factual_error_count": factual_count,
            "brand_violation_count": brand_violation_count
        }

    def determine_risk_level(
        self,
        score: int,
        factual_error_count: int,
        brand_violation_count: int,
    ) -> RiskLevel:
        """Delegate to the canonical rules in scoring_config."""
        return determine_risk_level(score, factual_error_count, brand_violation_count)

    def get_recommendation(self, risk_level: RiskLevel, brand_violation_count: int) -> str:
        """Get recommendation based on risk level"""
        recommendations = {
            RiskLevel.GREEN: "Pass - Article quality is good, ready to publish",
            RiskLevel.YELLOW: "Suggest revision - Issues found that should be addressed before publishing",
            RiskLevel.RED: "Needs rewrite - Serious issues found, article requires significant rework"
        }

        recommendation = recommendations.get(risk_level, "Unknown")

        # Add brand violation note
        if brand_violation_count > 0:
            if risk_level == RiskLevel.YELLOW:
                recommendation += f" (Contains {brand_violation_count} brand violation(s))"
            elif risk_level == RiskLevel.RED and brand_violation_count >= 2:
                recommendation += f" (Excessive brand violations: {brand_violation_count})"

        return recommendation

    def calculate_final_result(self, issues_data: Dict) -> Dict:
        """Calculate complete final result"""
        issues = issues_data.get("issues", [])

        # Calculate score
        score_details = self.calculate(issues)
        final_score = score_details["final_score"]

        # Determine risk level
        risk_level = self.determine_risk_level(
            final_score,
            score_details["factual_error_count"],
            score_details["brand_violation_count"]
        )

        # Get recommendation
        recommendation = self.get_recommendation(
            risk_level,
            score_details["brand_violation_count"]
        )

        # Build deduction details
        deduction_details = {}
        for issue_type, count in score_details["issue_counts"].items():
            if count > 0:
                deduction_per = DEDUCTIONS.get(issue_type, 0)
                deduction_details[issue_type] = {
                    "count": count,
                    "deduction_per_issue": deduction_per,
                    "total_deduction": count * deduction_per
                }

        return {
            "score": final_score,
            "risk_level": risk_level.value,
            "risk_level_emoji": {
                RiskLevel.GREEN: "🟢",
                RiskLevel.YELLOW: "🟡",
                RiskLevel.RED: "🔴"
            }.get(risk_level),
            "recommendation": recommendation,
            "score_breakdown": {
                "base_score": score_details["base_score"],
                "total_deduction": score_details["total_deduction"],
                "brand_extra_penalty": score_details["brand_extra_penalty"],
                "final_score": final_score
            },
            "issue_summary": {
                "total_issues": len(issues),
                **score_details["issue_counts"]
            },
            "deduction_details": deduction_details,
            "critical_issues": {
                "factual_errors": score_details["factual_error_count"],
                "brand_violations": score_details["brand_violation_count"],
                "has_blocking_issues": score_details["factual_error_count"] >= 3 or score_details["brand_violation_count"] >= 2
            }
        }


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Score Calculator V3")
    parser.add_argument("--issues", "-i", required=True, help="Issues JSON file")
    parser.add_argument("-o", "--output", help="Output JSON file")

    args = parser.parse_args()

    # Load issues
    issues_data = json.loads(Path(args.issues).read_text(encoding="utf-8"))

    # Calculate
    calculator = ScoreCalculator()
    result = calculator.calculate_final_result(issues_data)

    output = json.dumps(result, ensure_ascii=False, indent=2)

    if args.output:
        Path(args.output).write_text(output, encoding="utf-8")
        print(f"Output written to: {args.output}")
    else:
        print(output)

    # Print summary
    print(f"\nScore: {result['score']}")
    print(f"Risk Level: {result['risk_level_emoji']} {result['risk_level']}")
    print(f"Recommendation: {result['recommendation']}")


if __name__ == "__main__":
    main()
