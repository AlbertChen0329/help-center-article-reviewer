"""
Field-specific comparators — 24 fields.

Each comparator returns a 4-tuple:
    (match_level: str, explanation: str, cleaned_candidate: str, cleaned_ground_truth: str)

match_level is one of:  "match" | "partial" | "mismatch"
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


# ============================================================================
# Helpers — used by many comparators
# ============================================================================

def _to_list(v: Any) -> List[str]:
    if v is None:
        return []
    if isinstance(v, list):
        return [str(x).strip() for x in v if x is not None and str(x).strip()]
    if isinstance(v, str):
        # Common separators in help-center text
        for sep in ("\n", ";", " / ", " /", "/ ", ", ", "、", "|"):
            if sep in v:
                return [part.strip() for part in v.split(sep) if part.strip()]
        return [v.strip()] if v.strip() else []
    if isinstance(v, dict):
        return [str(v)]
    return [str(v).strip()] if str(v).strip() else []


def _normalize(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(r"[\s\-_/\\.()\[\]{}]+", " ", s)
    s = re.sub(r"[^a-z0-9 ]+", "", s)
    return re.sub(r" +", " ", s).strip()


def _jaccard(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _list_match(
    cand: List[str],
    gt: List[str],
    match_threshold: float = 0.75,
    partial_threshold: float = 0.3,
) -> str:
    """One of three levels, based on Jaccard of normalized items."""
    c = [_normalize(x) for x in cand]
    g = [_normalize(x) for x in gt]
    c = [x for x in c if x]
    g = [x for x in g if x]
    if not c and not g:
        return "match"
    if not c:
        return "mismatch"
    if not g:
        return "partial"
    j = _jaccard(c, g)
    if j >= match_threshold:
        return "match"
    if j >= partial_threshold:
        return "partial"
    # also allow "subset" / "superset" cases as partial
    if set(c).issubset(set(g)) or set(g).issubset(set(c)):
        return "partial"
    return "mismatch"


# ============================================================================
# String (free-text) field comparator — the most common case
# ============================================================================

_SYNONYMS: Dict[str, List[str]] = {
    "tap": ["click", "tap", "press", "select", "hit"],
    "setting": ["setting", "settings", "option", "options", "preference", "preferences"],
    "account": ["account", "profile", "user", "acct"],
    "app": ["app", "application", "program", "software"],
    "menu": ["menu", "list", "panel"],
    "delete": ["delete", "remove", "erase", "trash", "discard"],
    "save": ["save", "keep", "store", "confirm"],
}

def _expand_synonyms(token: str) -> str:
    for canonical, alts in _SYNONYMS.items():
        if token in alts:
            return canonical
    return token


def compare_string_fields(candidate: str, ground_truth: str) -> Tuple[str, str, str, str]:
    """Smart string comparison — word overlap + synonym normalization."""
    if not candidate and not ground_truth:
        return "match", "both empty", "", ""
    if not candidate:
        return "mismatch", "candidate empty", "", ground_truth
    if not ground_truth:
        return "match", "ground truth empty (field not required by SOP)", candidate, ""

    cand_clean = candidate.strip()
    gt_clean = ground_truth.strip()

    # Exact match after lower/trim
    if cand_clean.lower().strip() == gt_clean.lower().strip():
        return "match", "exact string match", cand_clean, gt_clean

    # Token-level comparison with synonym expansion
    def tokens(s: str) -> List[str]:
        toks = re.findall(r"[a-z0-9]+", s.lower())
        return [_expand_synonyms(t) for t in toks]

    ct = tokens(cand_clean)
    gt = tokens(gt_clean)
    if not ct and not gt:
        return "match", "no content", cand_clean, gt_clean
    j = _jaccard(ct, gt)
    if j >= 0.8:
        return "match", "high token overlap ({:.0%})".format(j), cand_clean, gt_clean
    if j >= 0.4:
        return "partial", "moderate token overlap ({:.0%})".format(j), cand_clean, gt_clean
    return "mismatch", "low token overlap ({:.0%})".format(j), cand_clean, gt_clean


# ============================================================================
# Platform comparator — normalizes iOS/Android/macOS variants
# ============================================================================

PLATFORM_NORMALIZATION = {
    "ios": "ios", "iphone": "ios", "ipad": "ios", "iphone os": "ios",
    "android": "android", "google android": "android",
    "mac": "mac", "macos": "mac", "os x": "mac", "osx": "mac",
    "windows": "windows", "win": "windows", "pc": "windows", "desktop": "windows",
    "linux": "linux", "ubuntu": "linux", "debian": "linux",
    "web": "web", "website": "web", "browser": "web", "chrome": "web",
    "mobile": "mobile", "mobile app": "mobile",
}

def compare_platforms(candidate: Any, ground_truth: Any) -> Tuple[str, str, str, str]:
    c = _to_list(candidate)
    g = _to_list(ground_truth)
    c_norm = [PLATFORM_NORMALIZATION.get(_normalize(x), _normalize(x)) for x in c]
    g_norm = [PLATFORM_NORMALIZATION.get(_normalize(x), _normalize(x)) for x in g]
    # de-dup but preserve order
    c_set = list(dict.fromkeys(x for x in c_norm if x))
    g_set = list(dict.fromkeys(x for x in g_norm if x))
    level = _list_match(c_set, g_set)
    cand_clean = ", ".join(c)
    gt_clean = ", ".join(g)
    if level == "match":
        expl = "supported platforms match"
    elif level == "partial":
        expl = "some platforms match, others differ"
    else:
        expl = "supported platforms differ"
    return level, expl, cand_clean, gt_clean


# ============================================================================
# Region / locale — normalizes country codes and continent names
# ============================================================================

_REGION_WORDS = {
    "us": "us", "usa": "us", "united states": "us", "america": "us", "u s": "us",
    "cn": "cn", "china": "cn", "mainland china": "cn", "prc": "cn",
    "eu": "eu", "europe": "eu", "european": "eu", "european union": "eu",
    "uk": "uk", "united kingdom": "uk", "britain": "uk", "england": "uk",
    "jp": "jp", "japan": "jp",
    "kr": "kr", "korea": "kr", "south korea": "kr",
    "sg": "sg", "singapore": "sg",
    "in": "in", "india": "in",
    "global": "global", "worldwide": "global", "international": "global", "all": "global",
    "asia": "asia", "apac": "asia",
    "latam": "latam", "latin america": "latam",
    "mena": "mena", "middle east": "mena",
    "africa": "africa",
}

def compare_regions(candidate: Any, ground_truth: Any) -> Tuple[str, str, str, str]:
    c = _to_list(candidate)
    g = _to_list(ground_truth)
    def norm(x: str) -> str:
        key = _normalize(x)
        return _REGION_WORDS.get(key, key)
    c_set = list(dict.fromkeys(norm(x) for x in c if norm(x)))
    g_set = list(dict.fromkeys(norm(x) for x in g if norm(x)))
    level = _list_match(c_set, g_set)
    return level, "regions " + level, "; ".join(c), "; ".join(g)


# ============================================================================
# User role — normalizes creator/viewer/editor/admin roles
# ============================================================================

_ROLE_MAP = {
    "admin": "admin", "administrator": "admin", "system admin": "admin",
    "creator": "creator", "author": "creator", "content creator": "creator", "publisher": "creator",
    "user": "user", "regular user": "user", "member": "user",
    "viewer": "viewer", "reader": "viewer",
    "editor": "editor", "contributor": "editor",
    "moderator": "moderator", "mod": "moderator",
    "verified": "verified",
    "guest": "guest", "anonymous": "guest",
    "developer": "developer", "dev": "developer",
    "business": "business", "pro": "business", "business account": "business",
}

def compare_user_roles(candidate: Any, ground_truth: Any) -> Tuple[str, str, str, str]:
    c = [_ROLE_MAP.get(_normalize(x), _normalize(x)) for x in _to_list(candidate)]
    g = [_ROLE_MAP.get(_normalize(x), _normalize(x)) for x in _to_list(ground_truth)]
    c_set = list(dict.fromkeys(x for x in c if x))
    g_set = list(dict.fromkeys(x for x in g if x))
    level = _list_match(c_set, g_set)
    return level, "user roles " + level, "; ".join(_to_list(candidate)), "; ".join(_to_list(ground_truth))


# ============================================================================
# Version numbers — normalizes "v1.2" / "Version 1.2" / "iOS 16"
# ============================================================================

_VERSION_RE = re.compile(r"(\d+(?:\.\d+){0,2})")

def compare_versions(candidate: Any, ground_truth: Any) -> Tuple[str, str, str, str]:
    def extract(v: Any) -> List[str]:
        items = _to_list(v)
        out: List[str] = []
        for item in items:
            m = _VERSION_RE.search(item)
            if m:
                out.append(m.group(1))
            else:
                out.append(_normalize(item))
        return out

    c = extract(candidate)
    g = extract(ground_truth)
    level = _list_match(c, g)
    cand_clean = "; ".join(_to_list(candidate))
    gt_clean = "; ".join(_to_list(ground_truth))
    return level, "versions " + level + " (normalized)", cand_clean, gt_clean


# ============================================================================
# Entry path — "X > Y > Z" vs "Go to X, then Y, then Z"
# ============================================================================

_PATH_SEP_RE = re.compile(r"\s*(?:>\s*>|→|->|→|\|)\s*|\s+in\s+|\s+to\s+|\s+then\s+|\s*,\s*|\s*\|\s*")

def _path_tokens(v: Any) -> List[str]:
    items = _to_list(v)
    tokens: List[str] = []
    for item in items:
        segments = _PATH_SEP_RE.split(item)
        segments = [re.sub(r"\b(go to|navigate to|open|select|choose|tap|click)\b", "", s, flags=re.I).strip()
                    for s in segments]
        segments = [_normalize(s) for s in segments if s and s.strip()]
        tokens.extend(segments)
    return [t for t in tokens if t]


def compare_paths(candidate: Any, ground_truth: Any) -> Tuple[str, str, str, str]:
    c = _path_tokens(candidate)
    g = _path_tokens(ground_truth)
    level = _list_match(c, g, match_threshold=0.7, partial_threshold=0.25)
    return level, "navigation paths " + level, "; ".join(_to_list(candidate)), "; ".join(_to_list(ground_truth))


# ============================================================================
# Button labels — "Save"/"保存"/"Confirm" equivalence classes
# ============================================================================

_BUTTON_MAP = {
    "save": ["save", "保存", "save changes", "confirm save"],
    "cancel": ["cancel", "取消", "dismiss", "close", "关闭"],
    "confirm": ["confirm", "确认", "ok", "确定", "agree"],
    "delete": ["delete", "删除", "remove", "discard", "trash"],
    "submit": ["submit", "提交", "send", "发送"],
    "edit": ["edit", "编辑", "modify", "修改"],
}

def _button_key(label: str) -> str:
    n = _normalize(label)
    for key, variants in _BUTTON_MAP.items():
        if n in variants:
            return key
    return n


def compare_button_labels(candidate: Any, ground_truth: Any) -> Tuple[str, str, str, str]:
    c = [_button_key(x) for x in _to_list(candidate)]
    g = [_button_key(x) for x in _to_list(ground_truth)]
    level = _list_match(c, g)
    return level, "button labels " + level, "; ".join(_to_list(candidate)), "; ".join(_to_list(ground_truth))


# ============================================================================
# Aliases / feature names — relaxed string comparison
# ============================================================================

def compare_feature_name(candidate: Any, ground_truth: Any) -> Tuple[str, str, str, str]:
    return compare_string_fields(str(candidate or ""), str(ground_truth or ""))


def compare_product_name(candidate: Any, ground_truth: Any) -> Tuple[str, str, str, str]:
    return compare_string_fields(str(candidate or ""), str(ground_truth or ""))


def compare_aliases(candidate: Any, ground_truth: Any) -> Tuple[str, str, str, str]:
    level = _list_match(_to_list(candidate), _to_list(ground_truth))
    return level, "aliases " + level, "; ".join(_to_list(candidate)), "; ".join(_to_list(ground_truth))


# ============================================================================
# Completeness fields — list of short phrases (prerequisites, warnings, ...)
# ============================================================================

def compare_completeness_field(candidate: Any, ground_truth: Any, field_label: str) -> Tuple[str, str, str, str]:
    """Used for prerequisites / main_flow_steps / branch_flows / limitations /
       unsupported_scenarios / risk_warnings / error_handling / expected_result /
       next_actions."""
    if not ground_truth:
        return "match", "SOP specifies no " + field_label, "; ".join(_to_list(candidate)), ""
    if not candidate:
        return "mismatch", "article missing " + field_label, "", "; ".join(_to_list(ground_truth))
    level = _list_match(_to_list(candidate), _to_list(ground_truth), match_threshold=0.6, partial_threshold=0.2)
    if level == "match":
        expl = field_label + " sufficiently covered"
    elif level == "partial":
        expl = field_label + " partially covered — some items from SOP are missing"
    else:
        expl = field_label + " content does not match SOP"
    return level, expl, "; ".join(_to_list(candidate)), "; ".join(_to_list(ground_truth))


# ============================================================================
# Deep-link comparator — extracts URL-like strings, ignores surrounding prose
# ============================================================================

_URL_RE = re.compile(r"https?://[^\s,;)}>\]]+|/[a-z0-9][a-z0-9/\-]{2,}", re.I)

def _extract_urls(v: Any) -> List[str]:
    items = _to_list(v)
    urls: List[str] = []
    for item in items:
        found = _URL_RE.findall(str(item))
        if found:
            urls.extend([u.rstrip("/").rstrip(".") for u in found])
        else:
            urls.append(_normalize(item))
    return list(dict.fromkeys(urls))


def compare_deeplinks(candidate: Any, ground_truth: Any) -> Tuple[str, str, str, str]:
    if not ground_truth:
        return "match", "no deeplinks specified in SOP", "", ""
    if not candidate:
        return "mismatch", "deeplinks specified in SOP but absent from article", "", "; ".join(_to_list(ground_truth))
    c = _extract_urls(candidate)
    g = _extract_urls(ground_truth)
    level = _list_match(c, g, match_threshold=0.7, partial_threshold=0.3)
    return level, "deeplinks " + level, "; ".join(c), "; ".join(g)


# ============================================================================
# Navigation clarity — object { entry_path_complete: bool, depth_level: int }
# ============================================================================

def compare_navigation_clarity(candidate: Any, ground_truth: Any) -> Tuple[str, str, str, str]:
    def _score(o: Any) -> str:
        if isinstance(o, dict):
            complete = bool(o.get("entry_path_complete"))
            depth = int(o.get("depth_level") or 0)
            return "incomplete" if not complete else ("deep" if depth > 5 else "clear")
        return str(o)[:60] if o else ""
    c = _score(candidate)
    g = _score(ground_truth)
    if not g:
        return "match", "no navigation clarity requirement in SOP", c, ""
    if not c:
        return "mismatch", "article missing navigation clarity signal", c, g
    if c == g:
        return "match", "navigation clarity matches SOP", c, g
    return "partial", "navigation clarity differs from SOP", c, g


def compare_step_self_containment(candidate: Any, ground_truth: Any) -> Tuple[str, str, str, str]:
    def _score(o: Any) -> str:
        if isinstance(o, dict):
            ratio = float(o.get("self_containment_ratio") or 1.0)
            if ratio >= 0.85:
                return "good"
            if ratio >= 0.65:
                return "partial"
            return "low"
        return str(o)[:60] if o else ""
    c = _score(candidate)
    g = _score(ground_truth)
    if not g:
        return "match", "no self-containment requirement in SOP", c, ""
    if c == g:
        return "match", "self-containment matches SOP", c, g
    if c == "partial" and g == "good":
        return "partial", "article less self-contained than SOP recommends", c, g
    return "mismatch", "self-containment below SOP standard", c, g


def compare_user_tips(candidate: Any, ground_truth: Any) -> Tuple[str, str, str, str]:
    # Similar structure to completeness fields
    return compare_completeness_field(candidate, ground_truth, "user tips")


# ============================================================================
# Brand voice — handled by LLM self-evaluation (no GT comparison),
# but we provide a comparator for consistency.
# ============================================================================

def compare_brand_voice(candidate: Any, ground_truth: Any) -> Tuple[str, str, str, str]:
    """Brand voice is self-evaluated; ground-truth comparison is not meaningful.
       We return 'match' so diff_engine does NOT mark it as a problem — the real
       scoring happens inside issue_classifier.classify_brand_field()."""
    if not candidate:
        return "match", "brand voice evaluation not available", "", ""
    if isinstance(candidate, dict):
        scores = candidate.get("scores", {}) or {}
        dims = [f"{k}={v}" for k, v in scores.items()]
        summary = "LLM brand voice: " + ", ".join(dims)
    else:
        summary = str(candidate)[:120]
    return "match", "self-evaluated (not compared against SOP)", summary, ""


def compare_brand_prohibited_words(candidate: Any, ground_truth: Any) -> Tuple[str, str, str, str]:
    """Brand prohibited words is self-evaluated; never compared to SOP."""
    if not candidate:
        return "match", "no prohibited words detected", "", ""
    items = _to_list(candidate)
    summary = "; ".join(items)[:200]
    return "match", "self-evaluated (not compared against SOP)", summary, ""


# ============================================================================
# Registry — the canonical dispatcher used by diff_engine
# ============================================================================

FIELD_COMPARATORS = {
    # factual
    "feature_name":                 compare_feature_name,
    "product_name":                 compare_product_name,
    "feature_aliases":              compare_aliases,
    "supported_platform":           compare_platforms,
    "supported_region":             compare_regions,
    "supported_user_role":          compare_user_roles,
    "minimum_version":              compare_versions,
    "entry_path":                   compare_paths,
    "button_labels":                compare_button_labels,

    # completeness
    "prerequisites":                lambda c, g: compare_completeness_field(c, g, "prerequisites"),
    "main_flow_steps":              lambda c, g: compare_completeness_field(c, g, "main flow steps"),
    "branch_flows":                 lambda c, g: compare_completeness_field(c, g, "branch flows"),
    "limitations":                  lambda c, g: compare_completeness_field(c, g, "limitations"),
    "unsupported_scenarios":        lambda c, g: compare_completeness_field(c, g, "unsupported scenarios"),
    "risk_warnings":                lambda c, g: compare_completeness_field(c, g, "risk warnings"),
    "error_handling":               lambda c, g: compare_completeness_field(c, g, "error handling"),
    "expected_result":              lambda c, g: compare_completeness_field(c, g, "expected result"),
    "next_actions":                 lambda c, g: compare_completeness_field(c, g, "next actions"),

    # usability
    "usability_deeplinks":          compare_deeplinks,
    "usability_navigation_clarity": compare_navigation_clarity,
    "usability_step_self_containment": compare_step_self_containment,
    "usability_user_tips":          compare_user_tips,

    # brand (self-evaluated — always "match")
    "brand_voice":                  compare_brand_voice,
    "brand_prohibited_words":       compare_brand_prohibited_words,
}


def compare_field(
    field_name: str,
    candidate: Any,
    ground_truth: Any,
) -> Tuple[str, str, str, str]:
    """Public entry point — returns (match_level, explanation, cleaned_cand, cleaned_gt)."""
    fn = FIELD_COMPARATORS.get(field_name)
    if fn is None:
        # Fallback — generic string comparison
        return compare_string_fields(str(candidate or ""), str(ground_truth or ""))
    try:
        return fn(candidate, ground_truth)
    except Exception as e:
        # Never let a comparator crash the review — fall back to generic comparison
        return "partial", f"comparator error: {e}", str(candidate)[:200], str(ground_truth)[:200]


# ============================================================================
# Semantic equivalence check (used by issue_classifier for expression_diff)
# ============================================================================

def quick_heuristic_equivalence(field_name: str, candidate: Any, ground_truth: Any) -> Optional[bool]:
    """
    Heuristic-only semantic equivalence — returns True/False when confident,
    or None when the caller should fall back to LLM judgment.

    This catches the obvious "semantically identical, different words" cases
    (same platforms written differently, same navigation path in different order,
    etc.) without making a call to the LLM.
    """
    level, _explanation, _cc, _gt = compare_field(field_name, candidate, ground_truth)
    if level == "match":
        return True
    if level == "partial":
        # For partial matches of factual fields we are less certain — defer to LLM
        return None
    return False
