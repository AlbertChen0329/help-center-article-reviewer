#!/usr/bin/env python3
"""
LLM Client — thin wrapper around OpenAI-compatible chat completion API.

设计目标：
- 可以在没有 API key 或网络时优雅降级为 mock；
- 将原始 JSON 输出规范化为纯文本 + 结构化的 JSON 抽取（重试最多 2 次）。

环境变量：
- LLM_PROVIDER   可选值：
    - "mock"  使用内置的启发式（无网络）
    - "openai" 使用 OpenAI 兼容协议（默认）
    - ""        空值或未设置：若 LLM_API_KEY 也空→ mock，否则 openai
- LLM_API_KEY   API key
- LLM_BASE_URL  基础 URL（默认 https://api.openai.com/v1）
- LLM_MODEL    模型名（默认 gpt-4o-mini）
- LLM_TEMPERATURE  采样温度（默认 0.2）
- LLM_TIMEOUT  单次请求超时秒数（默认 45）
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional
from urllib import request as _urllib_request
from urllib.error import URLError


# ---- config ----

_PROVIDER = os.getenv("LLM_PROVIDER", "").strip().lower()
_API_KEY = os.getenv("LLM_API_KEY", "").strip()
_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "45"))


def resolve_provider() -> str:
    """Decide which provider to use based on env."""
    if _PROVIDER in ("mock", "none", "offline"):
        return "mock"
    if _PROVIDER:
        return _PROVIDER
    # 没有 key → mock
    if not _API_KEY:
        return "mock"
    return "openai"


# ---- helpers ----

def _strip_code_fences(text: str) -> str:
    """Remove ```json ... ``` or ``` ... ``` 外层标记。"""
    if not text:
        return text
    # 去掉首个 ``` 前和最后 ``` 后内容
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        return m.group(1).strip()
    return text.strip()


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    """从模型有时会在文本中找到最外层的 {} 大括号 JSON。"""
    if not text:
        return None
    # 尝试直接解析
    try:
        return json.loads(text)
    except Exception:
        pass
    # 去掉 code fence
    inner = _strip_code_fences(text)
    try:
        return json.loads(inner)
    except Exception:
        pass
    # 找到第一个 { 和最后一个 }
    first = inner.find("{")
    last = inner.rfind("}")
    if first >= 0 and last > first:
        candidate = inner[first:last + 1]
        try:
            return json.loads(candidate)
        except Exception:
            pass
    return None


# ---- mock provider ----

def _strip_noise(text: str) -> str:
    """去掉 HTML 注释 / markdown 链接 / URL / markdown 粗斜体 / 标题号。"""
    if not text:
        return text
    # 用 lambda 而非 \1 替换，避免当 text 中含反斜杠或数字时的 "invalid group reference"
    text = re.sub(r"<!--[\s\S]*?-->", " ", text)
    text = re.sub(r"^Source:.*$", " ", text, flags=re.M)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", lambda m: m.group(1), text)
    text = re.sub(r"https?://[^\s,;)}>]+", "[link]", text)
    text = re.sub(r"\*{1,3}([^*]+)\*{1,3}", lambda m: m.group(1), text)
    text = re.sub(r"_{1,3}([^_]+)_{1,3}", lambda m: m.group(1), text)
    text = re.sub(r"^#{1,6}\s+", " ", text, flags=re.M)
    text = re.sub(r"\n{2,}", "  ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _mock_complete(system: str, user: str, user_prompt: str, json_mode: bool) -> str:
    """
    本地启发式：尝试从 user_prompt 的 JSON 中读取字段名 / issue_type / candidate / ground_truth，
    做噪声清洗后，返回结构化的 JSON 回答（让 refiner 的上层逻辑对 mock/llm 一视同仁）。
    """
    # 从 user_prompt 中抓取关键信息（宽松匹配）
    def grab(pattern: str) -> str:
        m = re.search(pattern, user_prompt)
        if not m:
            return ""
        return m.group(1).strip()

    field = grab(r'"field_name"\s*:\s*"([^"]+)"') or "unknown"
    issue_type = grab(r'"issue_type"\s*:\s*"([^"]+)"') or "unknown"
    # candidate / ground_truth 可能是字符串、数组或对象 —— 这里不做严格解析，只取显示片段
    cand_raw = grab(r'"candidate"\s*:\s*"((?:[^"\\]|\\.)*)"')
    gt_raw = grab(r'"ground_truth"\s*:\s*"((?:[^"\\]|\\.)*)"')

    cand_clean = _strip_noise(cand_raw)[:200] or "(not provided)"
    gt_clean = _strip_noise(gt_raw)[:240] or "(not provided)"
    field_h = field.replace("_", " ")

    # 类型差异化总结
    if issue_type == "factual_error":
        summary = (
            f"The article's statement for **{field_h}** does not match the SOP reference. "
            "This is a factual mismatch that should be corrected before publishing."
        )
        why = "Readers rely on this article to perform a task; incorrect information may confuse them."
        fix = (
            f"Replace the article's current content for `{field}` with a concise statement "
            "that matches the SOP reference below. Keep the tone friendly and clear."
        )
    elif issue_type == "missing_info":
        summary = f"The article is missing information for **{field_h}** that the SOP expects."
        why = "Missing procedural or conceptual information increases the chance that users give up or perform the wrong steps."
        fix = f"Add a short, scannable section to the article that covers the `{field}` described in the SOP reference."
    elif issue_type in ("brand_violation", "brand_deviation"):
        summary = f"The phrasing used for **{field_h}** deviates from the expected brand-voice guidelines."
        why = "Inconsistent brand voice erodes trust and may contradict TikTok's neutral, helpful tone."
        fix = "Restate the flagged sentence in a neutral, helpful tone. Remove absolute words, commands, or subjective judgment."
    elif issue_type in ("usability_issue", "usability_missing"):
        summary = f"The usability of **{field_h}** can be improved to match the SOP standard."
        why = "Missing navigation hints, links, or step-level tips force users to guess, increasing drop-off."
        fix = f"Add the missing `{field}` element — for example, a deep link, a navigation hint, or a scannable tip."
    elif issue_type == "redundant_info":
        summary = f"The article includes content for **{field_h}** that is not present in the SOP."
        why = "Extra information distracts from the main answer and makes articles harder to maintain."
        fix = "Consider removing the redundant sentences. Keep only what the SOP references."
    elif issue_type == "expression_diff":
        summary = f"Wording differs for **{field_h}** but the meaning appears equivalent."
        why = "Minor wording differences are acceptable, but alignment improves consistency across Help Center content."
        fix = "Optional: align with the SOP wording for consistency. No content change required."
    elif issue_type == "format_error":
        summary = f"A formatting issue exists for **{field_h}**."
        why = "Inconsistent formatting (headings, lists, emphasis) hurts scannability."
        fix = "Apply the same heading/list/emphasis style used in the SOP reference."
    else:
        summary = f"There is a discrepancy for **{field_h}** between the article and the SOP."
        why = "Please verify the content before publishing."
        fix = "Review and align the content with the SOP reference."

    out = {
        "problem_summary": summary,
        "why_it_matters": why,
        "cleaned_candidate": cand_clean,
        "cleaned_ground_truth": gt_clean,
        "suggested_fix": fix,
        "example_rewrite": gt_clean if gt_clean and gt_clean != "(not provided)" else cand_clean,
        "evidence_sources": [
            "Ground truth composed from the best-matching SOP sections in the knowledge base."
        ],
    }
    if json_mode:
        return json.dumps(out, ensure_ascii=False, indent=2)
    # fallback: 返回拼接的纯文本
    return "\n".join(f"{k}: {v}" for k, v in out.items())


# ---- openai provider ----

def _openai_complete(system: str, user: str, user_prompt: str, json_mode: bool) -> Optional[str]:
    """调用 OpenAI 兼容的 /chat/completions 接口。失败时返回 None，让上层走 mock。"""
    url = f"{_BASE_URL}/chat/completions"
    messages = [
        {"role": "system", "content": system or "You are a helpful, precise technical writer."},
        {"role": "user", "content": user_prompt},
    ]
    body: Dict[str, Any] = {
        "model": _MODEL,
        "messages": messages,
        "temperature": _TEMPERATURE,
    }
    if json_mode:
        # 使用 response_format = json_object （OpenAI 1106 起支持）
        body["response_format"] = {"type": "json_object"}

    data = json.dumps(body).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {_API_KEY}",
        "Content-Type": "application/json",
    }

    req = _urllib_request.Request(url, data=data, headers=headers, method="POST")
    last_err: Optional[Exception] = None
    for attempt in range(2):
        try:
            with _urllib_request.urlopen(req, timeout=_TIMEOUT) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            choice = payload.get("choices", [])[0]
            content = choice.get("message", {}).get("content", "")
            if content:
                return content
            return None
        except (URLError, TimeoutError, ConnectionError) as e:
            last_err = e
            time.sleep(1.0 + attempt)
        except Exception as e:  # noqa: BLE001
            last_err = e
            break
    # 所有尝试失败
    print(f"[llm] openai call failed: {last_err}", flush=True)
    return None


# ---- public API ----

def chat(system: str, user: str, user_prompt: str, json_mode: bool = True) -> str:
    """
    返回模型返回字符串内容；失败 / 无 key 时走 mock。
    json_mode=True 时，建议系统提示词要明确要求输出 JSON。
    """
    provider = resolve_provider()
    if provider == "mock":
        return _mock_complete(system, user, user_prompt, json_mode=json_mode)

    # 先尝试真实 API，失败降级到 mock
    raw = _openai_complete(system, user, user_prompt, json_mode=json_mode)
    if raw:
        return raw
    return _mock_complete(system, user, user_prompt, json_mode=json_mode)


def chat_json(system: str, user: str, user_prompt: str) -> Optional[Dict[str, Any]]:
    """
    调用模型并解析为 JSON 对象。失败返回 None。
    """
    raw = chat(system, user, user_prompt, json_mode=True)
    return _extract_json(raw)


def provider_info() -> Dict[str, str]:
    """调试用的信息摘要。"""
    provider = resolve_provider()
    return {
        "provider": provider,
        "model": _MODEL if provider != "mock" else "mock-heuristic",
        "base_url": _BASE_URL if provider != "mock" else "",
    }
