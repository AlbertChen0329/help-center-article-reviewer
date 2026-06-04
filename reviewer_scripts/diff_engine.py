#!/usr/bin/env python3
"""
Diff Engine — Compare candidate and ground truth schemas.

For each field declared in `scoring_config.FIELD_META` we delegate to a
specialized comparator from `field_comparators`. This lets 'iOS' == 'iPhone',
'Settings > Privacy' == 'Go to Settings, then Privacy', numeric version
numbers be compared as versions, and so on.

Self-evaluated fields (brand_voice, brand_prohibited_words, navigation
clarity, step self-containment) are passed through unchanged — they are
scored from the candidate article alone.

Backward compat: `MatchLevel` is kept as a str-Enum so main.py's existing
`.value` access still works; but new code can pass match_level as a plain
string.
"""

from __future__ import annotations

from typing import Dict, List, Any
from dataclasses import dataclass
from enum import Enum

from reviewer_scripts.field_comparators import compare_field
from reviewer_scripts.scoring_config import (
    FIELD_META,
    is_self_evaluated,
    field_dimension,
)


class MatchLevel(str, Enum):
    MATCH = "match"
    PARTIAL = "partial"
    MISMATCH = "mismatch"


@dataclass
class FieldDiff:
    """Result of comparing one field between candidate and ground truth."""
    field_name: str
    match_level: str          # "match" | "partial" | "mismatch"
    match_type: str           # short label for the kind of match
    candidate_value: Any
    ground_truth_value: Any
    confidence: float
    explanation: str = ""
    cleaned_candidate: str = ""
    cleaned_ground_truth: str = ""
    dimension: str = ""       # "factual" | "completeness" | "usability" | "brand"


class DiffEngine:
    """Compare two extracted schemas and produce per-field FieldDiffs."""

    def __init__(self):
        self.diffs: List[FieldDiff] = []

    # ------------------------------------------------------------------
    # Generic fallback — kept for fields not yet registered in
    # FIELD_COMPARATORS (shouldn't happen for the 24-field set).
    # ------------------------------------------------------------------
    def _generic_compare(self, candidate: Any, ground_truth: Any):
        """Return (match_level_str, match_type)."""
        if not candidate and not ground_truth:
            return "match", "both_empty"
        if candidate and not ground_truth:
            return "match", "candidate_extra"
        if not candidate and ground_truth:
            return "mismatch", "candidate_missing"

        # Lists → Jaccard on string items
        if isinstance(candidate, list) and isinstance(ground_truth, list):
            c_set = {str(x).strip().lower() for x in candidate if str(x).strip()}
            g_set = {str(x).strip().lower() for x in ground_truth if str(x).strip()}
            if not c_set and not g_set:
                return "match", "both_empty"
            if not c_set:
                return "mismatch", "candidate_empty"
            if not g_set:
                return "match", "ground_truth_empty"
            overlap = len(c_set & g_set) / max(1, len(c_set | g_set))
            if overlap >= 0.7:   return "match",   "high_overlap"
            if overlap >= 0.3:   return "partial", "medium_overlap"
            if overlap > 0:      return "partial", "low_overlap"
            return "mismatch", "no_overlap"

        # Dicts → key overlap + recursive
        if isinstance(candidate, dict) and isinstance(ground_truth, dict):
            c_keys, g_keys = set(candidate), set(ground_truth)
            key_score = len(c_keys & g_keys) / max(1, len(c_keys | g_keys))
            val = 0
            common = c_keys & g_keys
            for k in common:
                lvl, _ = self._generic_compare(candidate[k], ground_truth[k])
                if lvl == "match":
                    val += 1
            if common:
                val /= len(common)
            combined = (key_score + val) / 2
            if combined >= 0.7:   return "match",   "high_similarity"
            if combined >= 0.3:   return "partial", "medium_similarity"
            return "mismatch", "low_similarity"

        # String / plain
        if isinstance(candidate, str) and isinstance(ground_truth, str):
            c, g = candidate.lower().strip(), ground_truth.lower().strip()
            if c == g:
                return "match", "exact_match"
            if c and g and (c in g or g in c):
                return "partial", "substring_match"
            c_w, g_w = set(c.split()), set(g.split())
            if not c_w and not g_w:
                return "match", "both_empty"
            overlap = len(c_w & g_w) / max(1, len(c_w | g_w))
            if overlap >= 0.6:   return "partial", "high_word_overlap"
            if overlap >= 0.3:   return "partial", "medium_word_overlap"
            return "mismatch", "low_word_overlap"

        if candidate == ground_truth:
            return "match", "exact_match"
        return "mismatch", "value_mismatch"

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def compare_schemas(
        self,
        candidate_schema: Dict[str, Dict],
        ground_truth_schema: Dict[str, Dict],
    ) -> List[FieldDiff]:
        """Walk every canonical field and produce a FieldDiff."""
        self.diffs = []

        for field_name in FIELD_META.keys():
            candidate_entry = candidate_schema.get(field_name) or {}
            ground_truth_entry = ground_truth_schema.get(field_name) or {}
            candidate_value = candidate_entry.get("value")
            ground_truth_value = ground_truth_entry.get("value")

            # evidence_snippet may come from the schema extractor (surfaced
            # via candidate_entry["evidence_snippet"])
            evidence_snippet = (
                candidate_entry.get("evidence_snippet", "")
                or candidate_entry.get("evidence", "")
                or ""
            )

            # --- self-evaluated fields: pass through ---
            if is_self_evaluated(field_name):
                confidence = float(candidate_entry.get("confidence", 0.7) or 0.7)
                self.diffs.append(FieldDiff(
                    field_name=field_name,
                    match_level="match",
                    match_type="self_evaluated",
                    candidate_value=candidate_value,
                    ground_truth_value=None,
                    confidence=confidence,
                    explanation=f"Self-evaluated {field_dimension(field_name)} field — not compared against SOP",
                    cleaned_candidate=str(candidate_value)[:300] if candidate_value else "",
                    cleaned_ground_truth="",
                    dimension=field_dimension(field_name),
                ))
                continue

            if (
                not candidate_value
                and not ground_truth_value
            ):
                # Both sides are empty → nothing to report
                continue

            # --- Field-aware comparison ---
            try:
                match_level, explanation, cleaned_cand, cleaned_gt = compare_field(
                    field_name, candidate_value, ground_truth_value,
                )
                match_type = (explanation or match_level).split(":")[0][:40]
            except Exception as e:  # noqa: BLE001 — never let one field kill the review
                match_level, match_type = self._generic_compare(
                    candidate_value, ground_truth_value,
                )
                explanation = f"Generic fallback ({e})"
                cleaned_cand = str(candidate_value)[:200] if candidate_value else ""
                cleaned_gt = str(ground_truth_value)[:200] if ground_truth_value else ""

            confidence = float(candidate_entry.get("confidence", 1.0) or 1.0)

            if evidence_snippet:
                evidence_str = str(evidence_snippet)[:200]
                if explanation:
                    explanation = f"{explanation} — evidence: {evidence_str}"
                else:
                    explanation = f"evidence: {evidence_str}"

            self.diffs.append(FieldDiff(
                field_name=field_name,
                match_level=match_level,
                match_type=match_type,
                candidate_value=candidate_value,
                ground_truth_value=ground_truth_value,
                confidence=confidence,
                explanation=explanation,
                cleaned_candidate=cleaned_cand,
                cleaned_ground_truth=cleaned_gt,
                dimension=field_dimension(field_name),
            ))

        return self.diffs

    def get_summary(self) -> Dict:
        if not self.diffs:
            return {"total_fields": 0, "matches": 0, "partials": 0, "mismatches": 0}
        return {
            "total_fields": len(self.diffs),
            "matches":    sum(1 for d in self.diffs if d.match_level == "match"),
            "partials":   sum(1 for d in self.diffs if d.match_level == "partial"),
            "mismatches": sum(1 for d in self.diffs if d.match_level == "mismatch"),
        }


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Diff Engine V4")
    parser.add_argument("--candidate", "-c", required=True,
                        help="Candidate schema JSON")
    parser.add_argument("--ground-truth", "-g", required=True,
                        help="Ground truth schema JSON")
    parser.add_argument("-o", "--output", help="Output JSON file")

    args = parser.parse_args()

    candidate = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    ground_truth = json.loads(Path(args.ground_truth).read_text(encoding="utf-8"))

    engine = DiffEngine()
    diffs = engine.compare_schemas(candidate, ground_truth)

    result = {
        "summary": engine.get_summary(),
        "differences": [
            {
                "field_name": d.field_name,
                "match_level": d.match_level,
                "match_type": d.match_type,
                "candidate_value": d.candidate_value,
                "ground_truth_value": d.ground_truth_value,
                "confidence": d.confidence,
                "explanation": d.explanation,
                "cleaned_candidate": d.cleaned_candidate,
                "cleaned_ground_truth": d.cleaned_ground_truth,
                "dimension": d.dimension,
            }
            for d in diffs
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
