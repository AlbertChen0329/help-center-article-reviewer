#!/usr/bin/env python3
"""
Help Center Reviewer V3 - Main Entry Point
Unified workflow for article quality review
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any

# Import modules
from schema_extractor import SchemaExtractor
from diff_engine import DiffEngine
from issue_classifier import IssueClassifier
from score_calculator import ScoreCalculator


class HelpCenterReviewer:
    """Main reviewer class orchestrating the review workflow"""

    def __init__(self):
        self.extractor = SchemaExtractor()
        self.diff_engine = DiffEngine()
        self.classifier = IssueClassifier()
        self.score_calculator = ScoreCalculator()

    def review(
        self,
        candidate_text: str,
        ground_truth_text: str
    ) -> Dict[str, Any]:
        """
        Run complete review workflow

        Returns:
            Complete review result with schema, diffs, issues, and score
        """
        # Step 1: Extract schemas
        print("Extracting schemas...")
        candidate_schema = self.extractor.extract(candidate_text)
        ground_truth_schema = self.extractor.extract(ground_truth_text)

        # Step 2: Compare schemas
        print("Comparing schemas...")
        diffs = self.diff_engine.compare_schemas(candidate_schema, ground_truth_schema)

        # Step 3: Classify issues
        print("Classifying issues...")
        diff_dicts = [
            {
                "field_name": d.field_name,
                "match_level": d.match_level.value,
                "match_type": d.match_type,
                "candidate_value": d.candidate_value,
                "ground_truth_value": d.ground_truth_value,
                "confidence": d.confidence
            }
            for d in diffs
        ]
        issues = self.classifier.classify_all(diff_dicts)

        # Step 4: Calculate score
        print("Calculating score...")
        issues_data = {
            "issues": [
                {
                    "field_name": i.field_name,
                    "issue_type": i.issue_type.value,
                    "severity": i.severity,
                    "candidate_value": i.candidate_value,
                    "ground_truth_value": i.ground_truth_value,
                    "description": i.description,
                    "deduction": i.deduction,
                    "rule_id": i.rule_id
                }
                for i in issues
            ]
        }
        score_result = self.score_calculator.calculate_final_result(issues_data)

        # Build complete result
        return {
            "candidate_schema": candidate_schema,
            "ground_truth_schema": ground_truth_schema,
            "diff_summary": self.diff_engine.get_summary(),
            "issue_summary": self.classifier.get_summary(),
            "score": score_result,
            "issues": issues_data["issues"]
        }

    def generate_report(self, result: Dict) -> Dict:
        """Generate user-friendly report"""
        score = result["score"]

        return {
            "summary": {
                "score": score["score"],
                "risk_level": score["risk_level"],
                "risk_level_emoji": score["risk_level_emoji"],
                "recommendation": score["recommendation"],
                "total_issues": result["issue_summary"]["total"]
            },
            "issue_breakdown": score["issue_summary"],
            "score_breakdown": score["score_breakdown"],
            "critical_issues": score["critical_issues"],
            "issues": result["issues"]
        }


def main():
    parser = argparse.ArgumentParser(
        description="Help Center Reviewer V3",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full review
  python reviewer.py --candidate article.md --ground-truth sop.md -o report.json

  # Extract only
  python reviewer.py --candidate article.md --extract-only -o schema.json

  # Compare schemas
  python reviewer.py --candidate-schema cand.json --ground-truth-schema gt.json -o diffs.json
        """
    )

    # Input options
    parser.add_argument("--candidate", "-c", help="Candidate article path")
    parser.add_argument("--ground-truth", "-g", help="Ground truth SOP path")
    parser.add_argument("--candidate-schema", help="Candidate schema JSON (for compare mode)")
    parser.add_argument("--ground-truth-schema", help="Ground truth schema JSON (for compare mode)")

    # Mode options
    parser.add_argument("--extract-only", action="store_true", help="Extract schema only")
    parser.add_argument("--compare-only", action="store_true", help="Compare schemas only")

    # Output options
    parser.add_argument("-o", "--output", help="Output JSON file")
    parser.add_argument("--output-schema", help="Output schema to separate file")
    parser.add_argument("--pretty", action="store_true", default=True, help="Pretty print JSON")

    args = parser.parse_args()

    reviewer = HelpCenterReviewer()

    # Extract only mode
    if args.extract_only:
        if not args.candidate:
            print("Error: --candidate required for extract-only mode", file=sys.stderr)
            sys.exit(1)

        text = Path(args.candidate).read_text(encoding="utf-8")
        schema = reviewer.extractor.extract(text)

        result = {"schema": schema, "mode": "extract_only"}

        indent = 2 if args.pretty else None
        output = json.dumps(result, ensure_ascii=False, indent=indent)

        if args.output:
            Path(args.output).write_text(output, encoding="utf-8")
            print(f"Schema saved to: {args.output}")
        else:
            print(output)
        return

    # Compare only mode
    if args.compare_only:
        if not args.candidate_schema or not args.ground_truth_schema:
            print("Error: --candidate-schema and --ground-truth-schema required", file=sys.stderr)
            sys.exit(1)

        candidate = json.loads(Path(args.candidate_schema).read_text(encoding="utf-8"))
        ground_truth = json.loads(Path(args.ground_truth_schema).read_text(encoding="utf-8"))

        diffs = reviewer.diff_engine.compare_schemas(candidate, ground_truth)

        result = {
            "summary": reviewer.diff_engine.get_summary(),
            "differences": [
                {
                    "field_name": d.field_name,
                    "match_level": d.match_level.value,
                    "match_type": d.match_type,
                    "candidate_value": d.candidate_value,
                    "ground_truth_value": d.ground_truth_value
                }
                for d in diffs
            ],
            "mode": "compare_only"
        }

        indent = 2 if args.pretty else None
        output = json.dumps(result, ensure_ascii=False, indent=indent)

        if args.output:
            Path(args.output).write_text(output, encoding="utf-8")
            print(f"Comparison saved to: {args.output}")
        else:
            print(output)
        return

    # Full review mode
    if not args.candidate or not args.ground_truth:
        print("Error: --candidate and --ground-truth required for full review", file=sys.stderr)
        sys.exit(1)

    candidate_text = Path(args.candidate).read_text(encoding="utf-8")
    ground_truth_text = Path(args.ground_truth).read_text(encoding="utf-8")

    result = reviewer.review(candidate_text, ground_truth_text)
    report = reviewer.generate_report(result)

    # Output report
    indent = 2 if args.pretty else None
    output = json.dumps(report, ensure_ascii=False, indent=indent)

    if args.output:
        Path(args.output).write_text(output, encoding="utf-8")
        print(f"Report saved to: {args.output}")
    else:
        print(output)

    # Optional: output schemas
    if args.output_schema:
        schema_output = {
            "candidate": result["candidate_schema"],
            "ground_truth": result["ground_truth_schema"]
        }
        Path(args.output_schema).write_text(
            json.dumps(schema_output, ensure_ascii=False, indent=indent),
            encoding="utf-8"
        )
        print(f"Schemas saved to: {args.output_schema}")

    # Print summary
    print("\n" + "="*50)
    print("REVIEW SUMMARY")
    print("="*50)
    print(f"Score: {report['summary']['score']}")
    print(f"Risk Level: {report['summary']['risk_level_emoji']} {report['summary']['risk_level']}")
    print(f"Recommendation: {report['summary']['recommendation']}")
    print(f"Total Issues: {report['summary']['total_issues']}")

    issue_breakdown = report.get("issue_breakdown", {}).get("by_type", {})
    if issue_breakdown:
        print("\nIssue Breakdown:")
        for issue_type, count in issue_breakdown.items():
            print(f"  - {issue_type}: {count}")


if __name__ == "__main__":
    main()
