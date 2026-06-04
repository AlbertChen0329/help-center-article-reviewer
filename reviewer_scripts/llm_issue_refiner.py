#!/usr/bin/env python3
"""
LLM Issue Refiner — 为 reviewer 产出的每个 issue 做二次"润色"。

核心工作：
1. 把自动抽取出来的 candidate_value / ground_truth_value（包含 markdown / URL /
   HTML 注释 / 原始 SOP 文档片段等噪声）清洗为用户可读的文本；
2. 向 LLM 请求生成：
   - problem_summary        一句话英文摘要
   - why_it_matters         为什么重要（英文）
   - cleaned_candidate      清洗后的 candidate（英文）
   - cleaned_ground_truth   清洗后的 ground truth（英文）
   - suggested_fix          建议怎么改（英文）
   - example_rewrite        示例改写（英文，可直接复制）
   - evidence_sources       原文证据（1-3 条短句子）
3. 产出的 JSON 直接挂回到 issue 对象上，前端据此渲染。

对高优先级 issue（factual_error / brand_violation / missing_info /
usability_missing）会调用 LLM；低优先级 issue（format_error / redundant /
expression_diff）走本地模板 + 文本清洗，避免浪费 token。

对外 API：
    refine_issue(issue, candidate_text, ground_truth_text) -> 原地修改 issue
    refine_all(issues, candidate_text, ground_truth_text) -> 返回处理统计
"""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional


# --- 文本清洗 ---

def _collapse_ws(s: str) -> str:
    return re.sub(r"[ \t]+", " ", s.replace("\r", "")).strip()


def _clean_noise(raw: Any, field_name: str = "") -> str:
    """把一个值（str/list/dict/None）清洗为可读的单行 / 多行文本。"""
    if raw is None:
        return ""
    # 对 brand_prohibited_words 特殊化 —— 显示为 "word (category)"
    if (
        isinstance(raw, list)
        and field_name == "brand_prohibited_words"
        and raw
        and isinstance(raw[0], dict)
    ):
        parts = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            word = str(item.get("word") or item.get("phrase") or "").strip()
            cat = str(item.get("category") or "").strip()
            if word:
                parts.append(f"{word}{' (' + cat + ')' if cat else ''}")
        return "; ".join(parts) if parts else ""
    # 对 usability 评分对象特殊化 —— 提取 score + reason
    if isinstance(raw, dict) and field_name.startswith("brand"):
        scores = raw.get("scores") if isinstance(raw.get("scores"), dict) else {}
        deductions = raw.get("deductions") if isinstance(raw.get("deductions"), list) else []
        if scores or deductions:
            lines = []
            for dim, s in scores.items():
                lines.append(f"{dim}: {s}/5")
            for d in deductions:
                if isinstance(d, dict):
                    reason = str(d.get("reason") or "")
                    orig = str(d.get("original_text") or "")
                    if reason or orig:
                        lines.append(f"- {orig} -> {reason}".strip())
            return "\n".join(lines)
    # 默认处理
    if isinstance(raw, list):
        items = [_clean_noise(x, field_name) for x in raw if x is not None and x != ""]
        items = [x for x in items if x]
        if not items:
            return ""
        # 简短 list → 分号连接；长 list → 换行
        joined = "; ".join(items) if sum(len(x) for x in items) < 240 else "\n".join(f"- {x}" for x in items)
        return joined
    if isinstance(raw, dict):
        parts = [f"{k}: {_clean_noise(v, field_name)}" for k, v in raw.items() if v is not None and v != ""]
        return "\n".join(parts)
    text = str(raw)
    # 去掉 HTML 注释
    text = re.sub(r"<!--[\s\S]*?-->", "", text)
    # 去掉 Source / KB 元信息行
    text = re.sub(r"^\s*Source:.*$", "", text, flags=re.M)
    # markdown 链接 → 只保留 text
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", lambda m: m.group(1), text)
    # URL → [link]
    text = re.sub(r"https?://[^\s,;)}>]+", "[link]", text)
    # 粗斜标记
    text = re.sub(r"\*{1,3}([^*]+)\*{1,3}", lambda m: m.group(1), text)
    text = re.sub(r"_{1,3}([^_]+)_{1,3}", lambda m: m.group(1), text)
    # 去掉行首 markdown 标题符
    text = re.sub(r"^#{1,6}\s+", " ", text, flags=re.M)
    # 折叠空白行
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [ln.strip() for ln in text.splitlines()]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines).strip()


def _truncate(s: str, limit: int = 600) -> str:
    if not s:
        return s
    s = s.strip()
    if len(s) <= limit:
        return s
    return s[: limit - 3].rstrip() + "..."


# --- 本地 fallback（不调用 LLM） ---

def _field_readable(field: str) -> str:
    return field.replace("_", " ").strip()


def _local_refine(issue: Dict[str, Any]) -> Dict[str, Any]:
    """没有 LLM 或低优先级 issue 时，走本地模板 + 文本清洗。"""
    it = issue.get("issue_type", "unknown")
    field = issue.get("field_name", "unknown")
    field_h = _field_readable(field)

    cand = _clean_noise(issue.get("candidate_value"), field) or "(not provided)"
    gt = _clean_noise(issue.get("ground_truth_value"), field) or "(not provided)"

    # 各类型的总结 / 建议
    if it == "factual_error":
        summary = (
            f"The article's statement for **{field_h}** does not match the SOP reference. "
            f"This is a factual mismatch that should be corrected before publishing."
        )
        why = "Incorrect information may confuse users who rely on this article to complete a task. Accuracy is a core requirement for Help Center content."
        fix = (
            f"Replace the article's current content for `{field}` with a concise statement "
            f"that matches the SOP reference below. Keep the tone friendly and clear."
        )
    elif it == "missing_info":
        summary = (
            f"The article is missing information for **{field_h}** that the SOP expects. "
            f"Without it, users may lack critical guidance."
        )
        why = "Missing procedural or conceptual information increases the chance that users give up, open a support ticket, or perform the wrong steps."
        fix = f"Add a short, scannable section to the article that covers the `{field}` described in the SOP reference."
    elif it == "brand_violation":
        summary = (
            f"The phrasing used for **{field_h}** violates the brand-voice guidelines "
            f"(e.g., absolute claim / commanding language / competitor negativity)."
        )
        why = "Inconsistent brand voice erodes trust and may contradict TikTok's neutral, helpful tone."
        fix = "Restate the flagged sentence in a neutral, helpful tone. Remove absolute words, commands, or subjective judgment."
    elif it == "brand_deviation":
        summary = f"The phrasing for **{field_h}** is a minor deviation from the expected brand voice."
        why = "Consistent voice makes Help Center content feel familiar and safe to rely on."
        fix = "Simplify to a short, neutral, active-voice sentence."
    elif it == "usability_missing":
        summary = f"The article is missing a usability element (**{field_h}**) that the SOP requires."
        why = "Missing navigation hints, links, or step-level tips force users to guess, increasing drop-off."
        fix = f"Add the missing `{field}` element — for example, a deep link, a navigation hint, or a scannable tip."
    elif it == "usability_issue":
        summary = f"The usability of **{field_h}** can be improved to match the SOP standard."
        why = "Hard-to-follow instructions are a top reason users abandon help articles."
        fix = "Reorder the paragraph into short numbered steps; introduce a navigation hint so users know where to click."
    elif it == "expression_diff":
        summary = f"Wording differs for **{field_h}** but the meaning appears equivalent (expression difference)."
        why = "Minor wording differences are acceptable, but alignment improves consistency across Help Center content."
        fix = "Optional: align with the SOP wording for consistency. No content change required."
    elif it == "redundant_info":
        summary = f"The article includes content for **{field_h}** that is not present in the SOP."
        why = "Extra information distracts from the main answer and makes articles harder to maintain."
        fix = "Consider removing the redundant sentences. Keep only what the SOP references."
    elif it == "format_error":
        summary = f"A formatting issue exists for **{field_h}**."
        why = "Inconsistent formatting (headings, lists, emphasis) hurts scannability."
        fix = "Apply the same heading/list/emphasis style used in the SOP reference."
    else:
        summary = f"There is a discrepancy for **{field_h}** between the article and the SOP."
        why = "Please verify the content before publishing."
        fix = "Review and align the content with the SOP reference."

    # 示例改写：按 issue_type 做针对性处理
    if it == "brand_violation" or it == "brand_deviation":
        # 把"best ever"/"you must"这类绝对化/命令式用词替换为中性/建议式表达
        example = (
            "Restate with neutral, helpful tone. "
            "Replace absolute claims ('best', 'guaranteed') with objective phrasing; "
            "replace commands ('you must', 'do it') with suggestions ('consider', 'you can')."
        )
    elif it == "missing_info" or it == "usability_missing":
        # 缺失信息：用 SOP 参考内容做一个简洁段落
        if gt and gt != "(not provided)" and len(gt) < 400:
            example = f"Add to the article:\n\n{gt}"
        else:
            example = f"Consider adding a short paragraph covering `{field}` — see SOP reference."
    elif it == "factual_error":
        # 事实错误：给出 SOP 内容供替换
        if gt and gt != "(not provided)":
            example = gt
        else:
            example = f"Verify `{field}` against the SOP and replace the article text with the correct statement."
    elif it == "redundant_info":
        example = "Remove the redundant sentences. Keep only content that is referenced in the SOP."
    elif it == "format_error":
        example = (
            "Apply consistent formatting: use numbered or bulleted lists for procedural steps, "
            "and a clear heading hierarchy."
        )
    elif it == "expression_diff":
        example = "Optional — align wording with the SOP phrasing for consistency (no functional change)."
    else:
        example = gt if gt and gt != "(not provided)" else cand

    return {
        "problem_summary": summary,
        "why_it_matters": why,
        "cleaned_candidate": cand,
        "cleaned_ground_truth": gt,
        "suggested_fix": fix,
        "example_rewrite": example,
        "evidence_sources": [
            "Ground truth was composed from the best-matching SOP sections in the knowledge base."
        ],
        "refiner_source": "local_template",
    }


# --- LLM 提示词 ---

_SYSTEM_PROMPT = (
    "You are a senior Help Center content editor. "
    "You review article drafts against internal SOP references and produce concise, "
    "actionable feedback in plain English. "
    "Rules:\n"
    "- Always output a single JSON object; never include prose before or after it.\n"
    "- Keep each field short (under 2 sentences unless noted).\n"
    "- Use neutral, friendly, prescriptive language.\n"
    "- Do not invent facts that are not in the provided context.\n"
    "- Strip raw URLs, markdown link syntax, HTML comments, and SOP metadata from all text fields.\n"
)


def _build_user_prompt(
    issue: Dict[str, Any],
    candidate_text: str,
    ground_truth_text: str,
) -> str:
    issue_type = issue.get("issue_type", "unknown")
    field = issue.get("field_name", "unknown")
    cand_raw = _clean_noise(issue.get("candidate_value"))
    gt_raw = _clean_noise(issue.get("ground_truth_value"))

    # 裁全文，避免太长
    cand_ctx = _truncate(candidate_text, 600)
    gt_ctx = _truncate(ground_truth_text, 900)

    payload = {
        "issue_type": issue_type,
        "field_name": field,
        "deduction": issue.get("deduction", 0),
        "existing_description": issue.get("description", ""),
        "candidate": cand_raw,
        "ground_truth": gt_raw,
        "evidence_snippet": issue.get("evidence_snippet") or "",
        "candidate_article_context": cand_ctx,
        "ground_truth_article_context": gt_ctx,
    }

    instruction = (
        "Given the issue above (extracted from a candidate article vs. SOP ground truth), "
        "output a JSON object with exactly these keys:\n"
        "- problem_summary (string, 1-2 sentences): a short, readable summary of the problem "
        "for a content editor.\n"
        "- why_it_matters (string, 1 sentence): why this issue matters for Help Center readers.\n"
        "- cleaned_candidate (string): a cleaned, readable version of the candidate snippet "
        "(remove markdown link syntax, raw URLs, HTML comments, SOP metadata).\n"
        "- cleaned_ground_truth (string): a cleaned, readable version of the ground truth snippet.\n"
        "- suggested_fix (string, 1-2 sentences): concrete, actionable guidance.\n"
        "- example_rewrite (string): a concrete example rewrite the editor can copy-paste; "
        "for factual errors, use the ground truth content; for missing info, synthesize a short "
        "addition; for brand issues, provide a neutral rephrasing; for format issues, show the "
        "expected formatting.\n"
        "- evidence_sources (array of strings, 1-3 items): short sentences quoting or paraphrasing "
        "the most relevant ground-truth sentences that justify the suggested fix.\n"
        "\nReturn ONLY the JSON object."
    )

    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n\n" + instruction


# --- 单个 issue 的 LLM 调用 ---

MAX_LLM_ISSUES = int(os.getenv("LLM_REFINE_MAX", "12"))
LLM_PRIORITY_TYPES = {
    "factual_error", "missing_info", "brand_violation",
    "usability_missing", "usability_issue", "brand_deviation",
}


def _rank_issue(issue: Dict[str, Any]) -> int:
    """越小越优先。"""
    it = issue.get("issue_type", "")
    ded = int(issue.get("deduction") or 0)
    order = {
        "factual_error": 0,
        "brand_violation": 1,
        "missing_info": 2,
        "usability_missing": 3,
        "usability_issue": 4,
        "brand_deviation": 5,
        "expression_diff": 6,
        "redundant_info": 7,
        "format_error": 8,
    }.get(it, 99)
    return order * 100 - ded


def refine_issue(
    issue: Dict[str, Any],
    candidate_text: str = "",
    ground_truth_text: str = "",
    force_llm: bool = False,
) -> Dict[str, Any]:
    """
    为单个 issue 生成精炼信息；原地挂 `llm_refined` 字段。
    返回：写入到 issue 的字典（方便测试）。
    """
    it = issue.get("issue_type", "")
    use_llm = force_llm or (it in LLM_PRIORITY_TYPES)

    if use_llm:
        try:
            from llm_client import chat_json, resolve_provider as _resolve_provider
            provider = _resolve_provider()
            # 先本地清洗，用于候选/基准文本的稳定展示
            field = issue.get("field_name", "")
            local_cand = _clean_noise(issue.get("candidate_value"), field) or "(not provided)"
            local_gt = _clean_noise(issue.get("ground_truth_value"), field) or "(not provided)"

            result = chat_json(
                system=_SYSTEM_PROMPT,
                user="",
                user_prompt=_build_user_prompt(issue, candidate_text, ground_truth_text),
            )
            # 无论调用成功与否，cleaned_candidate / cleaned_ground_truth 都用本地清洗
            # 其他字段优先用 LLM 结果，回退到本地模板
            source_label = "llm" if (result and provider and provider != "mock") else "local"
            llm_data = result if isinstance(result, dict) else {}
            local = _local_refine(issue)

            def pick(key: str) -> Any:
                v = llm_data.get(key)
                if isinstance(v, list):
                    return v if [x for x in v if x] else local.get(key)
                if isinstance(v, str) and v.strip():
                    return v.strip()
                return local.get(key)

            # 当走 mock 时，LLM 层没有真实语义理解能力——对需要"改写建议"的字段走本地模板
            has_real_llm = source_label == "llm"

            refined = {
                "problem_summary": pick("problem_summary"),
                "why_it_matters": pick("why_it_matters"),
                "cleaned_candidate": local_cand,   # 永远用本地清洗
                "cleaned_ground_truth": local_gt,   # 永远用本地清洗
                "suggested_fix": pick("suggested_fix"),
                "example_rewrite": (
                    pick("example_rewrite") if has_real_llm else local.get("example_rewrite")
                ),
                "evidence_sources": (
                    [str(x).strip() for x in (llm_data.get("evidence_sources") or []) if x]
                    if has_real_llm and isinstance(llm_data.get("evidence_sources"), list)
                    and llm_data.get("evidence_sources")
                    else local.get("evidence_sources", [])
                ),
                "refiner_source": source_label,
            }
            issue["llm_refined"] = refined
            return refined
        except Exception as e:  # noqa: BLE001
            print(f"[llm_refiner] LLM call failed for issue {it}/{issue.get('field_name')}: {e}", flush=True)

    # 回退到本地模板
    refined = _local_refine(issue)
    issue["llm_refined"] = refined
    return refined


def refine_all(
    issues: List[Dict[str, Any]],
    candidate_text: str = "",
    ground_truth_text: str = "",
    parallel: int = 3,
) -> Dict[str, int]:
    """
    处理整个 issues 列表。返回 {'llm': N, 'local': M}。
    """
    if not issues:
        return {"llm": 0, "local": 0}

    # 排序：优先处理高影响的
    indexed = sorted(enumerate(issues), key=lambda p: _rank_issue(p[1]))
    # 前 N 个走 LLM（并行），其余走 local，串行
    llm_items = indexed[:MAX_LLM_ISSUES]
    local_items = indexed[MAX_LLM_ISSUES:]

    llm_count = 0
    local_count = 0

    # LLM 并行
    if llm_items:
        with ThreadPoolExecutor(max_workers=max(1, parallel)) as ex:
            future_map = {
                ex.submit(
                    refine_issue,
                    issue,
                    candidate_text,
                    ground_truth_text,
                    True,
                ): idx
                for idx, issue in llm_items
            }
            for fut in as_completed(future_map):
                try:
                    res = fut.result() or {}
                    if res.get("refiner_source") == "llm":
                        llm_count += 1
                    else:
                        local_count += 1
                except Exception as e:  # noqa: BLE001
                    idx = future_map[fut]
                    print(f"[llm_refiner] parallel task failed idx={idx}: {e}", flush=True)
                    # 失败则对这个 issue 走 local 兜底
                    refine_issue(issues[idx], candidate_text, ground_truth_text, force_llm=False)
                    local_count += 1

    # 剩余本地处理
    for _, issue in local_items:
        refine_issue(issue, candidate_text, ground_truth_text, force_llm=False)
        local_count += 1

    return {"llm": llm_count, "local": local_count, "total": len(issues)}
