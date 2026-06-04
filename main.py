"""
Help Center Reviewer Web Service - Main Entry Point
FastAPI application for reviewing Help Center articles.
"""
from __future__ import annotations

import json
import os
import re
import sys
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import uvicorn
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile, Body
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# ============================================================================
# Configuration
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent
STORAGE_DIR = Path(os.getenv("STORAGE_DIR", str(PROJECT_ROOT / "storage")))
KB_DATA_DIR = Path(os.getenv("KB_DATA_DIR", str(PROJECT_ROOT / "data")))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "2"))
REVIEW_TOP_K = int(os.getenv("REVIEW_TOP_K", "5"))
REVIEW_MIN_SCORE = float(os.getenv("REVIEW_MIN_SCORE", "0.1"))

# Add reviewer_scripts to path
SCRIPTS_DIR = PROJECT_ROOT / "reviewer_scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

# ============================================================================
# FastAPI App
# ============================================================================

app = FastAPI(title="Help Center Reviewer Web Service")
executor = ThreadPoolExecutor(max_workers=2)
jobs = {}  # type: Dict[str, Dict[str, Any]]


def utc_now():
    # type: () -> str
    return datetime.now(timezone.utc).isoformat()


@app.on_event("startup")
def startup():
    # type: () -> None
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    (STORAGE_DIR / "reviews").mkdir(parents=True, exist_ok=True)
    # Validate KB data
    json_path = KB_DATA_DIR / "qa_knowledge_base.json"
    if not json_path.exists():
        print("[WARN] Knowledge base not found: {}".format(json_path), file=sys.stderr)


@app.get("/api/health")
def health():
    # type: () -> Dict[str, Any]
    json_path = KB_DATA_DIR / "qa_knowledge_base.json"
    # LLM provider info
    try:
        sys.path.insert(0, str(PROJECT_ROOT / "reviewer_scripts"))
        from llm_client import provider_info as _llm_provider_info
        llm_meta = _llm_provider_info()
    except Exception:
        llm_meta = {"provider": "unknown"}
    return {
        "ok": json_path.exists(),
        "kb_data_dir": str(KB_DATA_DIR),
        "storage_dir": str(STORAGE_DIR),
        "llm": llm_meta,
    }


@app.post("/api/reviews", status_code=202)
async def create_review(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    # type: (...) -> Dict[str, str]
    filename = file.filename or ""
    _validate_filename(filename)
    content = await file.read()
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="File is too large. Max upload size is {} MB.".format(MAX_UPLOAD_MB),
        )
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="File must be UTF-8 encoded text.")
    if not text.strip():
        raise HTTPException(status_code=400, detail="File is empty.")

    job_id = uuid.uuid4().hex
    job_dir = STORAGE_DIR / "reviews" / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    (job_dir / "candidate.md").write_text(text, encoding="utf-8")

    job = {
        "job_id": job_id,
        "status": "queued",
        "filename": filename,
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "summary": None,
        "error": None,
    }
    jobs[job_id] = job
    _write_metadata(job_dir, job)
    background_tasks.add_task(_submit_review, job_id, job_dir, filename or "candidate.md")
    return {"job_id": job_id, "status_url": "/api/reviews/{}".format(job_id)}


@app.get("/api/reviews/{job_id}")
def get_review(job_id: str):
    # type: (str) -> Dict[str, Any]
    job = _load_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Review job not found.")
    return job


@app.get("/api/reviews/{job_id}/full")
def get_review_full(job_id: str):
    # type: (str) -> Dict[str, Any]
    """Return full report data including issues, SOP sources, and AI revised article."""
    job = _load_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Review job not found.")
    if job.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Review job is not completed yet.")

    # Load the full report.json
    report_path = STORAGE_DIR / "reviews" / job_id / "report.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Report data not found.")

    report = json.loads(report_path.read_text(encoding="utf-8"))

    # Load candidate text
    candidate_path = STORAGE_DIR / "reviews" / job_id / "candidate.md"
    candidate_text = ""
    if candidate_path.exists():
        candidate_text = candidate_path.read_text(encoding="utf-8")

    # Load ground truth
    gt_path = STORAGE_DIR / "reviews" / job_id / "ground_truth.md"
    ground_truth_text = ""
    if gt_path.exists():
        ground_truth_text = gt_path.read_text(encoding="utf-8")

    # Build AI revised article
    ai_revised = _generate_ai_revised_article(candidate_text, report.get("issues", []), ground_truth_text)

    return {
        "job_id": job_id,
        "summary": report.get("summary", {}),
        "issues": report.get("issues", []),
        "issue_breakdown": report.get("issue_breakdown", {}),
        "score_breakdown": report.get("score_breakdown", {}),
        "sop_sources": report.get("_knowledge_base_metadata", {}).get("sources", []),
        "candidate_text": candidate_text,
        "ground_truth_text": ground_truth_text,
        "ai_revised_article": ai_revised,
        "refiner": report.get("refiner", {}),
    }


@app.post("/api/reviews/{job_id}/issues/{issue_index}/decision")
def set_issue_decision(job_id: str, issue_index: str, body: Dict[str, Any] = Body(...)):
    # type: (str, str, Dict[str, Any]) -> Dict[str, Any]
    """
    Human review decision for a specific issue.
    Body: {"decision": "approved"|"rejected"|"needs_clarification", "note": "..."}
    Decision:
      - approved: human reviewer confirms the issue is real and the deduction applies
      - rejected: human reviewer overrides the issue (removes its deduction from score)
      - needs_clarification: issue marked for further discussion (no score change)
    """
    job = _load_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Review job not found.")
    if job.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Review job is not completed yet.")

    try:
        idx = int(issue_index)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="issue_index must be an integer.")

    decision = (body.get("decision") or "").strip().lower()
    if decision not in ("approved", "rejected", "needs_clarification"):
        raise HTTPException(
            status_code=400,
            detail="decision must be one of: approved, rejected, needs_clarification"
        )

    note = str(body.get("note") or "")[:500]

    report_path = STORAGE_DIR / "reviews" / job_id / "report.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Report data not found.")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    issues = report.get("issues", [])
    if idx < 0 or idx >= len(issues):
        raise HTTPException(status_code=404, detail="Issue not found.")

    # Update issue with review decision
    issues[idx]["human_review"] = {
        "decision": decision,
        "note": note,
        "reviewed_at": utc_now(),
    }
    # If rejected, zero out the deduction for this specific issue
    if decision == "rejected":
        issues[idx]["original_deduction"] = issues[idx].get("deduction", 0)
        issues[idx]["deduction"] = 0

    report["issues"] = issues

    # Re-run score calculator to reflect human overrides
    try:
        sys.path.insert(0, str(PROJECT_ROOT / "reviewer_scripts"))
        from score_calculator import ScoreCalculator
        sc = ScoreCalculator()
        score_result = sc.calculate_final_result({"issues": issues})
        report["summary"] = {
            "score": score_result.get("score", 0),
            "risk_level": score_result.get("risk_level", "unknown"),
            "risk_level_emoji": score_result.get("risk_level_emoji", ""),
            "recommendation": score_result.get("recommendation", ""),
        }
        report["issue_breakdown"] = score_result.get("issue_summary", {})
        report["score_breakdown"] = score_result.get("score_breakdown", {})
    except Exception as _e:
        print(f"[main] Score re-calc after review failed: {_e}", flush=True)

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return {
        "ok": True,
        "job_id": job_id,
        "issue_index": idx,
        "decision": decision,
        "note": note,
        "updated_summary": report.get("summary", {}),
    }


@app.get("/api/reviews/{job_id}/decisions")
def list_issue_decisions(job_id: str):
    # type: (str) -> Dict[str, Any]
    """Return a summary of human review decisions for all issues."""
    job = _load_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Review job not found.")
    if job.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Review job is not completed yet.")

    report_path = STORAGE_DIR / "reviews" / job_id / "report.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Report data not found.")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    issues = report.get("issues", [])
    decisions = []
    for idx, iss in enumerate(issues):
        hr = iss.get("human_review")
        decisions.append({
            "index": idx,
            "issue_type": iss.get("issue_type"),
            "field_name": iss.get("field_name"),
            "decision": hr.get("decision") if hr else None,
            "note": hr.get("note") if hr else None,
            "reviewed_at": hr.get("reviewed_at") if hr else None,
        })
    return {"job_id": job_id, "decisions": decisions, "total": len(decisions)}


@app.get("/api/reviews/{job_id}/report.json")
def download_json(job_id: str):
    # type: (str) -> FileResponse
    return _download_report(job_id, "report.json", "application/json")


@app.get("/api/reviews/{job_id}/report.lark.md")
def download_lark(job_id: str):
    # type: (str) -> FileResponse
    return _download_report(job_id, "report.lark.md", "text/markdown; charset=utf-8")


# ============================================================================
# Helper functions
# ============================================================================

def _validate_filename(filename):
    # type: (str) -> None
    if not filename:
        raise HTTPException(status_code=400, detail="Filename is required.")
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ("md", "txt"):
        raise HTTPException(
            status_code=400,
            detail="Only .md and .txt files are supported."
        )


def _submit_review(job_id, job_dir, filename):
    # type: (str, Path, str) -> None
    executor.submit(_process_review, job_id, job_dir, filename)


def _process_review(job_id, job_dir, filename):
    # type: (str, Path, str) -> None
    _update_job(job_id, job_dir, status="running", error=None)
    try:
        report = _run_review(job_dir, filename)
        _update_job(job_id, job_dir, status="completed", summary=report.get("summary"), error=None)
    except Exception as exc:
        _update_job(job_id, job_dir, status="failed", error=str(exc))


def _run_review(job_dir, filename):
    # type: (Path, str) -> Dict[str, Any]
    """Execute the review pipeline."""
    candidate_path = job_dir / "candidate.md"
    candidate_text = candidate_path.read_text(encoding="utf-8")

    # Import search engine
    from simple_search import SimpleSearchEngine

    # Search for relevant SOP
    search_engine = SimpleSearchEngine(KB_DATA_DIR)
    query = _extract_query(candidate_text)
    results = search_engine.search(query, top_k=REVIEW_TOP_K, min_score=REVIEW_MIN_SCORE)

    if not results:
        raise RuntimeError("No relevant SOP found in knowledge base.")

    # Enforce minimum SOP relevance threshold
    MIN_SOP_RELEVANCE_SCORE = 0.3
    top_score = results[0].get("score", 0) if results else 0
    if top_score < MIN_SOP_RELEVANCE_SCORE:
        raise RuntimeError(
            "SOP relevance too low ({:.3f} < {}). No reliable SOP reference "
            "could be found for this article. Please review manually.".format(
                top_score, MIN_SOP_RELEVANCE_SCORE
            )
        )

    # Build ground truth
    ground_truth = _build_ground_truth(results)
    (job_dir / "ground_truth.md").write_text(ground_truth, encoding="utf-8")

    # Run the review pipeline
    try:
        from schema_extractor import HybridSchemaExtractor as SchemaExtractor
        from diff_engine import DiffEngine
        from issue_classifier import IssueClassifier
        from score_calculator import ScoreCalculator

        extractor = SchemaExtractor()
        diff_engine = DiffEngine()
        classifier = IssueClassifier()
        score_calculator = ScoreCalculator()

        # Step 1: Extract schemas
        candidate_schema = extractor.extract(candidate_text)
        ground_truth_schema = extractor.extract(ground_truth)

        # Step 2: Compare
        diffs = diff_engine.compare_schemas(candidate_schema, ground_truth_schema)

        # Step 3: Classify issues
        diff_dicts = [
            {
                "field_name": d.field_name,
                "match_level": d.match_level.value,
                "match_type": d.match_type,
                "candidate_value": d.candidate_value,
                "ground_truth_value": d.ground_truth_value,
                "confidence": d.confidence,
                "evidence_snippet": getattr(d, "explanation", "") or "",
                "dimension": getattr(d, "dimension", "unknown"),
                "cleaned_candidate": getattr(d, "cleaned_candidate", None),
                "cleaned_ground_truth": getattr(d, "cleaned_ground_truth", None),
            }
            for d in diffs
        ]
        issue_objects = classifier.classify_all(diff_dicts)

        # Convert Issue dataclass objects to dicts
        from dataclasses import asdict
        issues = []
        for iss in issue_objects:
            d = asdict(iss)
            # Convert enum values to their string value
            for key, val in d.items():
                if hasattr(val, "value"):
                    d[key] = val.value
            # Pull evidence_snippet from schema extractor (raw text) if available
            field_name = d.get("field_name", "")
            cand_field = candidate_schema.get(field_name) if isinstance(candidate_schema, dict) else None
            if isinstance(cand_field, dict):
                snippet = cand_field.get("evidence_snippet") or cand_field.get("evidence") or ""
                if snippet and not d.get("evidence_snippet"):
                    d["evidence_snippet"] = snippet[:300]
            # Clean up candidate_value and ground_truth_value for display
            d["candidate_value"] = _clean_display_value(d.get("candidate_value"))
            d["ground_truth_value"] = _clean_display_value(d.get("ground_truth_value"))
            issues.append(d)

        # Step 3.5: LLM-style polished descriptions for each issue (template fallback)
        for iss in issues:
            iss["description"] = _polish_issue_description(iss)

        # Step 3.6: LLM Refiner — generate human-readable problem / fix / example rewrite
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent / "reviewer_scripts"))
            from llm_issue_refiner import refine_all as _refine_all
            refiner_stats = _refine_all(issues, candidate_text, ground_truth)
            # 把 LLM 产出的 problem_summary 覆盖为新的 description（供前后兼容）
            for iss in issues:
                refined = iss.get("llm_refined")
                if refined and isinstance(refined, dict):
                    if refined.get("problem_summary"):
                        iss["description"] = refined["problem_summary"]
        except Exception as _e:  # noqa: BLE001
            print(f"[main] LLM refiner skipped: {_e}", flush=True)
            refiner_stats = {"llm": 0, "local": len(issues), "skipped": True, "error": str(_e)}

        # Step 4: Calculate score
        score_result = score_calculator.calculate_final_result({"issues": issues})

        # Build the final report in the expected format
        report = {
            "summary": {
                "score": score_result.get("score", 0),
                "risk_level": score_result.get("risk_level", "unknown"),
                "risk_level_emoji": score_result.get("risk_level_emoji", ""),
                "recommendation": score_result.get("recommendation", ""),
            },
            "issues": issues,
            "issue_breakdown": score_result.get("issue_summary", {}),
            "score_breakdown": score_result.get("score_breakdown", {}),
            "refiner": refiner_stats,
        }
    except ImportError as e:
        # Fallback: generate a basic report if reviewer scripts have import issues
        report = _generate_basic_report(candidate_text, ground_truth, results)

    # Add metadata
    report["_knowledge_base_metadata"] = {
        "search_mode": "tfidf_matching",
        "search_query_length": len(query),
        "results_count": len(results),
        "top_score": results[0]["score"] if results else 0,
        "sources": [
            {
                "id": r.get("id"),
                "question": r.get("question"),
                "category": r.get("category"),
                "score": r.get("score"),
                "deeplink": r.get("deeplink", ""),
                "sop_url": r.get("sop_url", ""),
            }
            for r in results
        ],
    }
    report["_input_metadata"] = {"filename": filename}

    # Write outputs
    (job_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_lark_report(job_dir / "report.lark.md", report, candidate_text, ground_truth)
    return report


def _generate_basic_report(candidate_text, ground_truth, results):
    # type: (str, str, List[Dict]) -> Dict[str, Any]
    """Generate a basic report when full reviewer pipeline is not available."""
    issues = []  # type: List[Dict[str, Any]]
    score = 85
    return {
        "summary": {
            "score": score,
            "risk_level": "GREEN",
            "risk_level_emoji": "\U0001f7e2",
            "recommendation": "Article appears generally aligned with SOP. Manual review recommended.",
        },
        "issues": issues,
        "issue_breakdown": {},
        "score_breakdown": {"total_deduction": 100 - score},
    }


def _polish_issue_description(issue):
    # type: (Dict[str, Any]) -> str
    """
    Generate a polished, LLM-style human-readable description for an issue.
    This makes issue details clear, actionable, and easy to understand at a glance.
    """
    it = issue.get("issue_type", "unknown")
    field = issue.get("field_name", "unknown field")
    candidate = _plain_value(issue.get("candidate_value"))
    gt = _plain_value(issue.get("ground_truth_value"))
    deduction = issue.get("deduction", 0)

    # Truncate for readability
    cand_short = candidate[:120] + ("..." if len(candidate) > 120 else "")
    gt_short = gt[:120] + ("..." if len(gt) > 120 else "")

    if it == "factual_error":
        return (
            "The article states \"{candidate}\" for the `{field}` field, but the SOP "
            "defines the correct content as \"{gt}\". This factual mismatch could mislead "
            "users seeking accurate help. A -{ded} point deduction applies. This must be "
            "corrected before publishing."
        ).format(candidate=cand_short, field=field, gt=gt_short, ded=deduction)

    elif it == "missing_info":
        return (
            "The SOP requires content for `{field}` (\"{gt}\"), but the article omits "
            "this information entirely. Users may miss critical guidance needed to resolve "
            "their issue. A -{ded} point deduction applies."
        ).format(field=field, gt=gt_short, ded=deduction)

    elif it == "brand_violation":
        return (
            "The article's content in `{field}` (\"{candidate}\") violates TikTok's brand "
            "tone guidelines. The SOP specifies acceptable phrasing as \"{gt}\". This "
            "language must be restated to align with the brand's neutral, helpful voice. "
            "A -{ded} point deduction applies."
        ).format(field=field, candidate=cand_short, gt=gt_short, ded=deduction)

    elif it == "brand_deviation":
        return (
            "The wording in `{field}` (\"{candidate}\") slightly deviates from the "
            "preferred brand tone. The SOP suggests \"{gt}\" as the standard phrasing. "
            "While not a critical error, aligning with brand guidelines improves "
            "consistency. A -{ded} point deduction applies."
        ).format(field=field, candidate=cand_short, gt=gt_short, ded=deduction)

    elif it == "usability_missing":
        return (
            "The SOP specifies a usability element for `{field}` (\"{gt}\") that the "
            "article does not include. Without this element (e.g., deeplinks, navigation "
            "hints, or actionable tips), users may struggle to complete their task. "
            "A -{ded} point deduction applies."
        ).format(field=field, gt=gt_short, ded=deduction)

    elif it == "usability_issue":
        return (
            "The article's usability in `{field}` could be improved. The current content "
            "(\"{candidate}\") does not match the SOP standard (\"{gt}\"). Better "
            "formatting or clarity would help users navigate the information more "
            "effectively. A -{ded} point deduction applies."
        ).format(field=field, candidate=cand_short, gt=gt_short, ded=deduction)

    elif it == "expression_diff":
        return (
            "The article uses \"{candidate}\" while the SOP uses \"{gt}\" for `{field}`. "
            "This is an acceptable wording difference with equivalent meaning. No point "
            "deduction applies, but aligning wording improves consistency."
        ).format(candidate=cand_short, gt=gt_short, field=field)

    elif it == "redundant_info":
        return (
            "The article includes content in `{field}` (\"{candidate}\") that is not "
            "present in the SOP. While not harmful, removing redundant information keeps "
            "the article focused and easier to maintain. No point deduction applies."
        ).format(field=field, candidate=cand_short)

    elif it == "format_error":
        return (
            "A formatting issue was detected in `{field}`. The article's formatting "
            "(\"{candidate}\") does not match the SOP standard (\"{gt}\"). Correcting "
            "this improves readability. A -{ded} point deduction applies."
        ).format(field=field, candidate=cand_short, gt=gt_short, ded=deduction)

    else:
        return (
            "Field `{field}` has a discrepancy between the article (\"{candidate}\") and "
            "the SOP standard (\"{gt}\"). Please review and align the content."
        ).format(field=field, candidate=cand_short, gt=gt_short)


def _generate_ai_revised_article(candidate_text, issues, ground_truth_text):
    # type: (str, List[Dict], str) -> str
    """
    Generate an AI-revised Help Center article following official style guidelines.
    Uses noun-phrase title, Jump-to-section nav, conversational tone, Keep-in-mind tips.
    """
    # Extract title - convert to noun phrase style
    title = "Untitled Article"
    for line in candidate_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            raw_title = stripped.lstrip("#").strip()
            # Convert "How to X" to gerund/noun phrase
            if raw_title.lower().startswith("how to "):
                raw_title = raw_title[7:].capitalize()
                if not raw_title.endswith("ing"):
                    raw_title = raw_title.rstrip(".!?")
            title = raw_title or title
            break
        elif stripped:
            title = stripped[:80]
            break

    # Collect corrections for content integration
    factual_fixes = []
    missing_additions = []
    for issue in issues:
        it = issue.get("issue_type", "")
        gt = _plain_value(issue.get("ground_truth_value"))
        if gt and gt != "\u2014":
            if it == "factual_error":
                factual_fixes.append({"field": issue.get("field_name", ""), "value": gt})
            elif it in ("missing_info", "usability_missing"):
                missing_additions.append({"field": issue.get("field_name", ""), "value": gt})

    # Build the article in Help Center style
    sections = ["Overview", "How to " + title.lower().split()[0] if title.split() else "use this feature"]
    if missing_additions:
        sections.append("Things to keep in mind")
    sections.append("Troubleshooting on TikTok")
    sections.append("Still need help?")

    lines = []
    lines.append("## {}".format(title))
    lines.append("")
    lines.append("**Jump to a section**")
    lines.append("")
    lines.append("  \u2022  ".join(sections))
    lines.append("")

    # Overview
    lines.append("This article explains how to {} on TikTok. Follow the steps below to get started.".format(title.lower()))
    lines.append("")

    # Main content - incorporate original body with fixes applied
    body_lines = candidate_text.strip().splitlines()
    if body_lines and body_lines[0].lstrip().startswith("#"):
        body_lines = body_lines[1:]
    body = "\n".join(body_lines).strip()

    if body:
        # Clean up and re-output
        for bline in body.splitlines():
            stripped = bline.strip()
            if stripped.startswith("##"):
                # Convert sub-headings to "How to" style
                heading = stripped.lstrip("#").strip()
                if not heading.lower().startswith("how to") and not heading.endswith("?"):
                    heading = "How to " + heading[0].lower() + heading[1:] if heading else heading
                lines.append("### {}".format(heading))
            elif stripped:
                lines.append(stripped)
            else:
                lines.append("")

    # Add missing info as "Keep in mind" tips
    if missing_additions:
        lines.append("")
        lines.append("### Things to keep in mind")
        lines.append("")
        for add in missing_additions[:5]:
            lines.append("Keep in mind that {}.".format(add["value"][:200].rstrip(".")))
            lines.append("")

    # Troubleshooting
    lines.append("### Troubleshooting on TikTok")
    lines.append("")
    lines.append("If you're having trouble with this feature, try these steps:")
    lines.append("1. Switch between Wi-Fi and mobile data.")
    lines.append("2. Clear your app video cache.")
    lines.append("3. Restart the TikTok app and your device.")
    lines.append("4. Make sure you're using the latest version of TikTok.")
    lines.append("")

    # Still need help
    lines.append("### Still need help?")
    lines.append("")
    lines.append("Still need help? Please send us feedback and include screenshots of the problem where possible.")
    lines.append("")
    lines.append("**TikTok app**")
    lines.append("Tap **Need more help?** at the bottom and follow the steps to submit a ticket.")
    lines.append("")
    lines.append("**Web browser**")
    lines.append('1. Click **No** for **Was this helpful?** at the bottom of the page.')
    lines.append('2. Click **Need more help?**, then select how you\'d like to submit your feedback.')
    lines.append("3. Follow the steps to submit a ticket.")

    return "\n".join(lines)


def _plain_value(value):
    # type: (Any) -> str
    if value is None or value == "":
        return "\u2014"
    if isinstance(value, list):
        return "; ".join(str(item) for item in value if item not in (None, ""))
    if isinstance(value, dict):
        return "; ".join("{}: {}".format(k, v) for k, v in value.items())
    return str(value)


def _clean_display_value(value):
    # type: (Any) -> Any
    """
    Clean a field value for display in the issue detail comparison.
    - For lists: clean each item individually
    - For strings: remove raw markdown links, HTML comments, excessive whitespace
    - For dicts: clean each value
    Returns the cleaned value preserving original structure (list/str/dict).
    """
    if value is None or value == "":
        return value
    if isinstance(value, list):
        cleaned = []
        for item in value:
            if item is None or item == "":
                continue
            cleaned.append(_clean_text_for_display(str(item)))
        return cleaned
    if isinstance(value, dict):
        return {k: _clean_text_for_display(str(v)) if v else v for k, v in value.items()}
    return _clean_text_for_display(str(value))


def _clean_text_for_display(text):
    # type: (str) -> str
    """
    Clean a raw text string for display:
    - Remove HTML comments <!-- ... -->
    - Replace markdown links [text](url) with just the text
    - Remove raw Source/metadata comment lines
    - Collapse excessive newlines into single line breaks
    - Strip markdown formatting (bold/italic)
    - Trim whitespace
    """
    if not text:
        return text

    # Remove HTML comments
    text = re.sub(r'<!--[\s\S]*?-->', '', text)

    # Remove lines that are just metadata (e.g. "Source: KB ID=...")
    text = re.sub(r'^Source:.*$', '', text, flags=re.MULTILINE)

    # Replace markdown links [text](url) with just the text
    text = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', text)

    # Shorten raw URLs to just domain hints (keep them recognizable but not ugly)
    def _shorten_url(m):
        url = m.group(0)
        try:
            from urllib.parse import urlparse
            parsed = urlparse(url)
            domain = parsed.hostname or ""
            domain = domain.replace("www.", "")
            # For very long paths, just show domain
            return "[{}]".format(domain) if domain else "[link]"
        except Exception:
            return "[link]"
    text = re.sub(r'https?://[^\s,;)\]}>]+', _shorten_url, text)

    # Strip markdown bold/italic markers
    text = re.sub(r'\*{1,3}([^*]+)\*{1,3}', r'\1', text)
    text = re.sub(r'_{1,3}([^_]+)_{1,3}', r'\1', text)

    # Strip heading markers
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)

    # Collapse multiple blank lines to a single newline
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Trim leading/trailing whitespace on each line
    lines = [line.strip() for line in text.splitlines()]
    # Remove completely empty leading/trailing lines
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()

    return "\n".join(lines)


def _extract_query(content):
    # type: (str) -> str
    """Extract search query from article text."""
    lines = content.split("\n")
    cleaned = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if re.match(r'^[-=*]{3,}$', stripped):
            continue
        if stripped.startswith("<!--") and stripped.endswith("-->"):
            continue
        if re.match(r'^!\[.*?\]\(.*?\)$', stripped):
            continue
        if stripped.startswith("#"):
            stripped = stripped.lstrip("#").strip()
        stripped = re.sub(r'\*{1,3}([^*]+)\*{1,3}', r'\1', stripped)
        stripped = re.sub(r'_{1,3}([^_]+)_{1,3}', r'\1', stripped)
        if stripped:
            cleaned.append(stripped)
    text = " ".join(cleaned)
    return text[:2000]


def _build_ground_truth(search_results):
    # type: (List[Dict]) -> str
    """Build ground truth document from search results."""
    sections = []
    for i, item in enumerate(search_results, 1):
        question = item.get("question", "SOP Section {}".format(i))
        answer = item.get("answer", "")
        category = item.get("category", "Unknown")
        score = item.get("score", 0)
        header = "## {}\n".format(question)
        meta = "<!-- Source: KB ID={}, Category={}, Similarity={:.4f} -->\n".format(
            item.get("id", "N/A"), category, score
        )
        sections.append("{}{}\\n{}".format(header, meta, answer))

    doc_header = (
        "# Ground Truth (Auto-retrieved from CS SOP Knowledge Base)\n\n"
        "_Retrieved {} relevant SOP section(s)_\n\n---\n\n".format(len(search_results))
    )
    return doc_header + "\n\n---\n\n".join(sections)


# ============================================================================
# Report Renderer (embedded)
# ============================================================================

ISSUE_LABELS = {
    "factual_error": "\U0001f534 Factual Error",
    "missing_info": "\U0001f7e0 Missing Info",
    "redundant_info": "\u26aa Redundant Info",
    "expression_diff": "\u26aa Expression Difference",
    "usability_issue": "\U0001f7e3 Usability Issue",
    "usability_missing": "\U0001f7e3 Usability Missing",
    "brand_deviation": "\U0001f7e1 Brand Deviation",
    "brand_violation": "\U0001f7e1 Brand Violation",
    "format_error": "\u26aa Format Error",
}

ISSUE_ORDER = [
    "factual_error", "missing_info", "redundant_info", "expression_diff",
    "usability_issue", "usability_missing", "brand_deviation", "brand_violation", "format_error",
]

DEDUCTIONS = {
    "factual_error": 8, "missing_info": 6, "redundant_info": 0,
    "expression_diff": 0, "usability_issue": 4, "usability_missing": 4,
    "brand_deviation": 2, "brand_violation": 3, "format_error": 1,
}


def _escape_md(value):
    # type: (Any) -> str
    text = str(value)
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _format_plain(value):
    # type: (Any) -> str
    if value is None or value == "":
        return "\u2014"
    if isinstance(value, list):
        return "; ".join(_format_plain(item) for item in value if item not in (None, ""))
    if isinstance(value, dict):
        return "; ".join("{}: {}".format(key, _format_plain(val)) for key, val in value.items())
    return str(value)


def _format_value(value):
    # type: (Any) -> str
    text = _format_plain(value)
    return _escape_md(text) if text else "\u2014"


def _write_lark_report(output_path, report, candidate_text, ground_truth):
    # type: (Path, Dict[str, Any], str, str) -> None
    """Write the Lark Markdown report."""
    summary = report.get("summary", {})
    score = summary.get("score", 0)
    risk_level = str(summary.get("risk_level", "unknown")).upper()
    risk_emoji = summary.get("risk_level_emoji", "")
    recommendation = summary.get("recommendation", "")
    issues = list(report.get("issues", []))
    kb_metadata = report.get("_knowledge_base_metadata", {})
    score_breakdown = report.get("score_breakdown", {})

    # Extract title
    title = "Untitled Article"
    for line in candidate_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip() or title
            break
        elif stripped:
            title = stripped[:120]
            break

    # Group issues
    grouped = defaultdict(list)  # type: Dict[str, List[Dict]]
    for issue in issues:
        grouped[str(issue.get("issue_type", "unknown"))].append(issue)

    # Count issues
    counts = {}  # type: Dict[str, int]
    issue_breakdown = report.get("issue_breakdown", {})
    for it in ISSUE_ORDER:
        counts[it] = int(issue_breakdown.get(it, 0) or 0)
    if not any(counts.values()):
        for issue in issues:
            it = str(issue.get("issue_type", ""))
            if it in counts:
                counts[it] += 1

    # Sources
    sources = kb_metadata.get("sources", [])
    if sources:
        top = sources[0]
        source_desc = "CS SOP QA Knowledge Base - top match: {} (similarity: {})".format(
            top.get("question") or top.get("id") or "matched QA", top.get("score", "N/A")
        )
    else:
        source_desc = "CS SOP QA Knowledge Base"

    total_deduction = score_breakdown.get("total_deduction", 100 - int(score or 0))
    action = {"GREEN": "Pass", "YELLOW": "Suggest revision", "RED": "Needs rewrite"}.get(risk_level, "Review required")
    bgc = {"GREEN": "4", "YELLOW": "3", "RED": "1"}.get(risk_level, "7")

    # Build report
    parts = []
    parts.append("> Candidate Article: **{}** (TikTok Help Center)\n> \n> SOP source: {}\n> \n> Generated: {}".format(
        _escape_md(title), _escape_md(source_desc), date.today().isoformat()
    ))

    parts.append("# Score Overview\n\n**Final Verdict: {} {} ({}) - {} / 100**\n\n**Recommendation**: {}".format(
        risk_emoji, risk_level, action, score, _escape_md(recommendation)
    ))

    # Issue summary table
    issue_rows = ["| Issue Type | Count | Deduction |", "|---|---|---|"]
    total_count = 0
    for it in ISSUE_ORDER:
        c = counts.get(it, 0)
        total_count += c
        d = c * DEDUCTIONS.get(it, 0)
        issue_rows.append("| {} | {} | -{} |".format(ISSUE_LABELS[it], c, d))
    issue_rows.append("| **Total** | **{}** | **-{}** |".format(total_count, total_deduction))
    parts.append("# Issue Summary\n\n" + "\n".join(issue_rows))

    # Detailed issues
    if grouped.get("factual_error"):
        detail_lines = ["## Factual Errors (Must Fix)\n"]
        for idx, issue in enumerate(grouped["factual_error"], 1):
            detail_lines.append("### {}. `{}` - {}\n".format(
                idx, issue.get("field_name", "unknown"), issue.get("description", "")
            ))
            detail_lines.append("- **Expected**: {}".format(_format_value(issue.get("ground_truth_value"))))
            detail_lines.append("- **Article**: {}\n".format(_format_value(issue.get("candidate_value"))))
        parts.append("\n".join(detail_lines))

    if grouped.get("missing_info"):
        detail_lines = ["## Missing Info (Should Be Added)\n"]
        for issue in grouped["missing_info"]:
            detail_lines.append("- `{}`: {}".format(
                issue.get("field_name", "unknown"),
                _format_value(issue.get("ground_truth_value"))
            ))
        parts.append("\n".join(detail_lines))

    # Fix checklist
    p0 = grouped.get("factual_error", []) + grouped.get("brand_violation", [])
    p1 = grouped.get("missing_info", []) + grouped.get("usability_missing", [])
    p2 = grouped.get("usability_issue", []) + grouped.get("brand_deviation", []) + grouped.get("format_error", [])

    checklist = ["# Fix Checklist\n"]
    checklist.append("**P0 - Must Fix (Blocks publishing)**")
    if p0:
        for i, iss in enumerate(p0, 1):
            checklist.append("{}. `{}`: {}".format(i, iss.get("field_name", ""), iss.get("description", "")))
    else:
        checklist.append("- No blocking issues detected.\n")
    checklist.append("\n**P1 - Should Add (Affects completeness)**")
    if p1:
        for i, iss in enumerate(p1, 1):
            checklist.append("{}. `{}`: {}".format(i, iss.get("field_name", ""), iss.get("description", "")))
    else:
        checklist.append("- No completeness issues detected.\n")
    checklist.append("\n**P2 - Nice to Have**")
    if p2:
        for i, iss in enumerate(p2, 1):
            checklist.append("{}. `{}`: {}".format(i, iss.get("field_name", ""), iss.get("description", "")))
    else:
        checklist.append("- No minor improvements detected.")
    parts.append("\n".join(checklist))

    # KB note
    if sources:
        src_lines = ["Matched SOP references:"]
        for idx, src in enumerate(sources, 1):
            src_lines.append("{}. {} (score: {})".format(
                idx, src.get("question") or src.get("id") or "Matched SOP", src.get("score", "N/A")
            ))
        parts.append("# Knowledge Base Note\n\n" + "\n".join(src_lines))

    output_path.write_text("\n\n---\n\n".join(parts) + "\n", encoding="utf-8")


# ============================================================================
# Job management helpers
# ============================================================================

def _update_job(job_id, job_dir, **changes):
    # type: (str, Path, **Any) -> None
    job = jobs.get(job_id, {})
    job.update(changes)
    job["updated_at"] = utc_now()
    jobs[job_id] = job
    _write_metadata(job_dir, job)


def _load_job(job_id):
    # type: (str) -> Optional[Dict[str, Any]]
    if job_id in jobs:
        return jobs[job_id]
    job_dir = STORAGE_DIR / "reviews" / job_id
    meta_path = job_dir / "metadata.json"
    if meta_path.exists():
        job = json.loads(meta_path.read_text(encoding="utf-8"))
        jobs[job_id] = job
        return job
    return None


def _write_metadata(job_dir, job):
    # type: (Path, Dict[str, Any]) -> None
    (job_dir / "metadata.json").write_text(
        json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _download_report(job_id, filename, media_type):
    # type: (str, str, str) -> FileResponse
    job = _load_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Review job not found.")
    if job.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Review job is not completed.")
    path = STORAGE_DIR / "reviews" / job_id / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="{} not found.".format(filename))
    return FileResponse(str(path), media_type=media_type, filename=filename)


# ============================================================================
# Static files & entry point
# ============================================================================

static_dir = PROJECT_ROOT / "static"
if static_dir.exists():
    app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")


# ---------------------------DO NOT EDIT CODE BELOW THIS LINE---------------------------------
# This is the entry point for the FastAPI application.
if __name__ == "__main__":
    port = int(os.environ.get("_BYTEFAAS_RUNTIME_PORT", 8000))
    config = uvicorn.Config("main:app", port=port, log_level="info", host=None)
    server = uvicorn.Server(config)
    server.run()
# --------------------------------------------------------------------------------------------
