#!/usr/bin/env python3
"""
Hybrid Schema Extractor - Help Center Reviewer V4
Three-layer extraction: Rule Engine → NLP Enhancement → LLM Semantic Extraction
With multi-source result fusion and confidence calibration.
"""

import re
import json
import sys
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field, asdict
from collections import defaultdict
from abc import ABC, abstractmethod

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("hybrid_extractor")


# ============================================================================
#  Data Structures
# ============================================================================

@dataclass
class ExtractedValue:
    """Represents an extracted value with metadata."""
    value: Any = None
    evidence: str = ""
    confidence: float = 0.0
    source_type: str = "none"

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class ExtractionResult:
    """Single extraction result from one source."""
    value: Any
    evidence: str
    confidence: float
    source: str  # "rule", "nlp", "llm"

    def to_dict(self) -> Dict:
        return asdict(self)


# ============================================================================
#  Field Definitions (compatible with V3)
# ============================================================================

BASE_FIELDS = {
    # Accuracy dimension
    "feature_name": "string",
    "product_name": "string",
    "feature_aliases": "list",
    "supported_platform": "list",
    "supported_region": "list",
    "supported_user_role": "list",
    "minimum_version": "list",
    "entry_path": "list",
    "button_labels": "list",
    # Completeness dimension
    "prerequisites": "list",
    "main_flow_steps": "list",
    "branch_flows": "list",
    "limitations": "list",
    "unsupported_scenarios": "list",
    "risk_warnings": "list",
    "error_handling": "list",
    "expected_result": "list",
    "next_actions": "list",
}

EXTENDED_FIELDS = {
    "usability_deeplinks": "list",
    "usability_navigation_clarity": "object",
    "usability_step_self_containment": "object",
    "usability_user_tips": "list",
    "brand_voice": "object",
    "brand_prohibited_words": "list",
}

ALL_FIELDS = {**BASE_FIELDS, **EXTENDED_FIELDS}

BASE_LABEL_MAP = {
    "feature_name": ["feature name", "feature", "function name"],
    "product_name": ["product name", "product", "app name"],
    "feature_aliases": ["aliases", "also known as", "aka"],
    "supported_platform": ["platform", "supported platform", "available on"],
    "supported_region": ["region", "supported region", "available in"],
    "supported_user_role": ["user role", "role", "who can use"],
    "minimum_version": ["version", "minimum version", "requires"],
    "entry_path": ["entry", "how to access", "where to find", "navigation"],
    "button_labels": ["button", "button text", "click"],
    "prerequisites": ["prerequisite", "before you start", "requirements"],
    "main_flow_steps": ["steps", "how to", "procedure", "instructions"],
    "branch_flows": ["alternative", "other options", "if"],
    "limitations": ["limitation", "restrictions", "constraints"],
    "unsupported_scenarios": ["not supported", "does not work", "limitations"],
    "risk_warnings": ["warning", "caution", "risk", "important"],
    "error_handling": ["error", "troubleshooting", "if something goes wrong"],
    "expected_result": ["result", "what happens", "outcome"],
    "next_actions": ["next", "what to do next", "afterwards"],
}

EXTENDED_LABEL_MAP = {
    "usability_deeplinks": ["deeplink", "deep link", "direct link"],
    "usability_navigation_clarity": ["navigation", "path", "how to find"],
    "usability_step_self_containment": ["step completeness", "self-contained"],
    "usability_user_tips": ["tip", "hint", "note", "pro tip"],
    "brand_voice": ["tone", "voice", "style"],
    "brand_prohibited_words": ["prohibited", "restricted", "banned words"],
}

ALL_LABEL_MAP = {**BASE_LABEL_MAP, **EXTENDED_LABEL_MAP}

PROHIBITED_WORDS = {
    # 绝对化用语 - 帮助中心文章不应使用绝对化表述
    "absolute": [
        "100% guarantee", "absolutely", "always", "never", "must",
        "guaranteed", "definitely", "certainly", "impossible",
        "without exception", "under no circumstances", "in all cases",
        "every single", "no one can", "nothing will", "forever",
        "permanently", "unconditionally", "zero chance",
    ],
    # 夸大宣传 - 避免营销化表述
    "exaggerated": [
        "best ever", "world's best", "number one", "unmatched",
        "ultimate", "revolutionary", "groundbreaking", "unprecedented",
        "game-changing", "industry-leading", "world-class", "cutting-edge",
        "state-of-the-art", "unrivaled", "unparalleled", "flawless",
        "perfect", "amazing", "incredible", "phenomenal",
        "extraordinary", "miraculous", "life-changing",
    ],
    # 竞品贬低 - 不应贬低其他产品或平台
    "competitive": [
        "unlike others", "better than", "superior to", "outperform",
        "competitors can't", "other platforms fail", "only we can",
        "no other app", "leaves others behind", "beats the competition",
        "other apps don't", "unlike other platforms",
    ],
    # 威胁恐吓 - 不应使用威胁性语言制造恐慌
    "threatening": [
        "will be permanently banned", "will be terminated",
        "will lose all", "will be deleted forever",
        "no way to recover", "cannot be undone",
        "you will be punished", "face consequences",
        "immediately suspended", "without warning",
        "failure to comply", "violation will result",
        "we will take action against", "legal action",
    ],
    # 命令式语气 - 不应使用强硬命令
    "commanding": [
        "you are required to", "you are obligated",
        "do it now", "do this immediately",
        "you have no choice", "this is mandatory",
        "non-negotiable", "comply immediately",
        "you shall", "it is imperative that",
    ],
    # 歧视排斥 - 不应使用排斥性或假设性语言
    "exclusionary": [
        "obviously", "of course", "as everyone knows",
        "as you should know", "clearly", "it goes without saying",
        "any idiot can", "simple enough", "even a child",
        "normal users", "real users", "proper users",
    ],
    # 非正式/不当用语 - 帮助中心不应使用过于随意的表达
    "informal": [
        "lol", "omg", "tbh", "imo", "btw", "fyi",
        "gonna", "wanna", "gotta", "kinda", "sorta",
        "crap", "sucks", "damn", "hell", "wtf",
        "dude", "bro", "bruh", "yo",
    ],
}

# Brand Voice LLM evaluation prompt templates
BRAND_VOICE_SYSTEM_PROMPT = """你是一位专业的品牌语调审核专家。你的任务是评估帮助中心文章的品牌语调是否符合以下标准：

【评估维度】
1. 包容亲和（inclusivity）：语言是否尊重多元、避免偏见、让用户感到被接纳
2. 口语自然（naturalness）：是否像真人对话，避免机器感或过度正式
3. 清晰易懂（clarity）：信息是否清晰传达，避免歧义或复杂表达
4. 语气友善中立（tone）：是否友善但不失专业，中立但不冷漠

【评分标准】
每个维度 1-5 分：
- 5分：优秀，完全符合标准
- 4分：良好，基本符合，有小瑕疵
- 3分：及格，有明显改进空间
- 2分：不及格，问题较多
- 1分：很差，严重不符合

【边界案例处理】
1. 技术文档允许适度正式，但不应冷漠
2. 安全警告可以严肃，但不应威胁
3. 步骤说明应简洁，但不应生硬
4. 避免过度口语化（如网络用语）

【输出要求】
必须返回 JSON 格式，包含：
- scores: 四个维度的分数
- total_score: 总分（0-100）
- deductions: 扣分项列表（每个包含维度、扣分原因、原文引用、修改建议）
- summary: 总体评价（50字以内）"""

BRAND_VOICE_USER_PROMPT = """请评估以下帮助中心文章的品牌语调：

【文章内容】
{article_text}

【输出格式】
{{
  "scores": {{
    "inclusivity": 0,
    "naturalness": 0,
    "clarity": 0,
    "tone": 0
  }},
  "total_score": 0,
  "deductions": [
    {{
      "dimension": "",
      "reason": "",
      "original_text": "",
      "suggestion": ""
    }}
  ],
  "summary": ""
}}

注意：
1. 只返回 JSON，不要其他解释
2. original_text 必须引用原文 exact 片段
3. suggestion 要具体可操作
4. 如果所有维度都是满分（5分），deductions 可以为空数组"""

# Field descriptions for LLM prompting
FIELD_DESCRIPTIONS = {
    "feature_name": "The name of the feature/function being documented",
    "product_name": "The product or app name this feature belongs to",
    "feature_aliases": "Alternative names or aliases for this feature",
    "supported_platform": "Platforms where this feature is available (e.g. iOS, Android, Web, Desktop)",
    "supported_region": "Geographic regions where this feature is available",
    "supported_user_role": "User roles that can access this feature",
    "minimum_version": "Minimum app or system version required",
    "entry_path": "Navigation path to access this feature (e.g. Settings > Account > Privacy)",
    "button_labels": "UI button labels mentioned in the article",
    "prerequisites": "Requirements or conditions before using this feature",
    "main_flow_steps": "The main step-by-step procedure to use this feature",
    "branch_flows": "Alternative paths or conditional steps",
    "limitations": "Restrictions or limitations of this feature",
    "unsupported_scenarios": "Scenarios where this feature does not work",
    "risk_warnings": "Warnings, cautions, or risk notices",
    "error_handling": "Error messages and troubleshooting steps",
    "expected_result": "Expected outcome after completing the steps",
    "next_actions": "Suggested next steps after completing the main flow",
    "usability_deeplinks": "Deep links or direct URLs mentioned in the article",
    "usability_navigation_clarity": "How clear the navigation instructions are",
    "usability_step_self_containment": "Whether each step is self-contained without external references",
    "usability_user_tips": "Tips, hints, or helpful notes for users",
    "brand_voice": "Brand voice evaluation: inclusivity, naturalness, clarity, and tone (LLM-evaluated, object with scores and deductions)",
    "brand_prohibited_words": "Words that violate brand guidelines (absolute, exaggerated, competitive)",
}


# ============================================================================
#  Layer 1: Enhanced Rule Engine
# ============================================================================

class RuleExtractor:
    """
    Enhanced rule-based extractor with improved label matching,
    multi-format list parsing, and section-aware extraction.
    """

    def __init__(self):
        self.raw_text: str = ""
        self.lines: List[str] = []
        self.schema: Dict[str, ExtractedValue] = {}

    def init_schema(self) -> None:
        for field_name, field_type in ALL_FIELDS.items():
            default: Any = [] if field_type == "list" else ({} if field_type == "object" else None)
            self.schema[field_name] = ExtractedValue(value=default)

    # ---- Label Matching (improved) ----

    def find_field_by_label(self, label: str) -> Optional[Tuple[str, float]]:
        """
        Find field name by label text with scoring.
        Returns (field_name, match_score) or None.
        """
        label_lower = label.lower().strip()
        best_field = None
        best_score = 0.0

        for field_name, labels in ALL_LABEL_MAP.items():
            for lbl in labels:
                # Exact match → highest score
                if label_lower == lbl:
                    score = 1.0
                # Label is a complete word in the input
                elif re.search(r'\b' + re.escape(lbl) + r'\b', label_lower):
                    score = 0.85
                # Substring match → lowest score
                elif lbl in label_lower:
                    score = 0.5
                else:
                    continue

                # Prefer shorter labels (more specific)
                length_factor = 1.0 - (len(lbl) / 100.0)
                adjusted_score = score * length_factor

                if adjusted_score > best_score:
                    best_score = adjusted_score
                    best_field = field_name

        if best_field and best_score >= 0.4:
            return best_field, best_score
        return None

    # ---- List Extraction (improved) ----

    def extract_list_items(self, text: str) -> List[str]:
        """Extract list items from text with improved patterns."""
        items: List[str] = []

        # Numbered lists: "1.", "1)", "(1)"
        numbered = re.findall(r'^(?:\d+|[a-zA-Z])[.\)]\s+(.+)$', text, re.MULTILINE)
        items.extend(numbered)

        # Bullet lists: -, *, •, ○, ▪
        bullets = re.findall(r'^[-*•○▪▸►]\s+(.+)$', text, re.MULTILINE)
        items.extend(bullets)

        # Checkbox lists: [ ], [x]
        checkboxes = re.findall(r'^\[[ x]\]\s*(.+)$', text, re.MULTILINE)
        items.extend(checkboxes)

        # Table rows (simple): | col1 | col2 |
        table_rows = re.findall(r'^\|?\s*(.+?)\s*\|', text, re.MULTILINE)
        table_rows = [r.strip() for r in table_rows if r.strip() and not r.strip().startswith('-')]
        if len(table_rows) > 1:
            items.extend(table_rows[1:])  # Skip header

        # Split by common delimiters if no list format found
        if not items and text.strip():
            parts = re.split(r'[,;]\s+|\n', text)
            items = [p.strip() for p in parts if p.strip() and len(p.strip()) > 2]

        return items

    # ---- Section Parsing ----

    def parse_sections(self) -> List[Dict]:
        """Parse document into sections based on Markdown headers."""
        sections: List[Dict] = []
        current: Dict = {"title": None, "content": [], "level": 0}

        for line in self.lines:
            header_match = re.match(r'^(#{1,6})\s+(.+)$', line.strip())
            if header_match:
                if current["content"] or current["title"]:
                    sections.append({
                        "title": current["title"],
                        "content": "\n".join(current["content"]).strip(),
                        "level": current["level"],
                    })
                current = {
                    "title": header_match.group(2).strip(),
                    "content": [],
                    "level": len(header_match.group(1)),
                }
            else:
                current["content"].append(line)

        if current["content"] or current["title"]:
            sections.append({
                "title": current["title"],
                "content": "\n".join(current["content"]).strip(),
                "level": current["level"],
            })

        return sections

    # ---- Base Field Extraction ----

    def extract_from_key_value(self) -> None:
        """Extract fields from key-value pairs (improved)."""
        for i, line in enumerate(self.lines):
            stripped = line.strip()
            if not stripped or stripped.startswith('#'):
                continue

            # Match "Key: Value" or "Key：Value" or "Key - Value"
            match = re.match(r'^([^:：\-]{2,60})[:：]\s*(.+)$', stripped)
            if not match:
                match = re.match(r'^([^:：\-]{2,60})\s*[-–—]\s+(.+)$', stripped)

            if match:
                key, value = match.group(1).strip(), match.group(2).strip()
                result = self.find_field_by_label(key)

                if result:
                    field_name, match_score = result
                    if field_name not in ALL_FIELDS:
                        continue

                    field_type = ALL_FIELDS[field_name]
                    confidence = min(0.9 * match_score, 0.95)

                    if field_type == "string":
                        self.schema[field_name] = ExtractedValue(
                            value=value[:500],
                            evidence=f"Line {i+1}: {stripped[:80]}",
                            confidence=round(confidence, 2),
                            source_type="key_value",
                        )
                    elif field_type == "list":
                        items = self.extract_list_items(value)
                        if items:
                            existing = self.schema[field_name].value or []
                            merged = list(dict.fromkeys(existing + items))
                            self.schema[field_name] = ExtractedValue(
                                value=merged,
                                evidence=f"Line {i+1}: extracted {len(items)} items",
                                confidence=round(confidence * 0.95, 2),
                                source_type="key_value",
                            )

    def extract_from_sections(self) -> None:
        """Extract fields from section content (improved with merge)."""
        sections = self.parse_sections()

        for section in sections:
            if not section["title"]:
                continue

            result = self.find_field_by_label(section["title"])
            if not result:
                continue

            field_name, match_score = result
            if field_name not in ALL_FIELDS:
                continue

            field_type = ALL_FIELDS[field_name]
            content = section["content"]
            if not content:
                continue

            confidence = round(0.8 * match_score, 2)

            if field_type == "list":
                items = self.extract_list_items(content)
                if items:
                    existing = self.schema[field_name].value or []
                    # Merge: new items appended, deduplicated, preserving order
                    merged = list(dict.fromkeys(existing + items))
                    # Boost confidence if both sources agree
                    new_confidence = confidence
                    if existing:
                        overlap = len(set(existing) & set(items))
                        new_confidence = min(confidence + 0.1 * (overlap / len(items)), 0.95)

                    self.schema[field_name] = ExtractedValue(
                        value=merged,
                        evidence=f"Section '{section['title']}' ({len(items)} items)",
                        confidence=round(new_confidence, 2),
                        source_type="section",
                    )
            elif field_type == "string":
                current = self.schema[field_name]
                if current.value is None or current.confidence < confidence:
                    self.schema[field_name] = ExtractedValue(
                        value=content[:500],
                        evidence=f"Section '{section['title']}'",
                        confidence=confidence,
                        source_type="section",
                    )

    # ---- Extended Field Extraction ----

    def extract_usability_deeplinks(self) -> None:
        """Extract deeplinks and URLs."""
        deeplinks: List[str] = []
        urls: List[str] = []

        # App deeplinks (non-http schemes)
        for match in re.finditer(r'\b([a-zA-Z][a-zA-Z0-9+.-]*://[^\s\]\)}>\'"]+)', self.raw_text):
            link = match.group(1)
            if not link.startswith(('http://', 'https://', 'ftp://')):
                deeplinks.append(link)

        # Web URLs
        for match in re.finditer(r'https?://[^\s\]\)}>\'"]+', self.raw_text, re.IGNORECASE):
            urls.append(match.group(0))

        all_links = list(dict.fromkeys(deeplinks + urls))
        if all_links:
            self.schema["usability_deeplinks"] = ExtractedValue(
                value=all_links,
                evidence=f"Found {len(deeplinks)} deeplinks, {len(urls)} URLs",
                confidence=0.95,
                source_type="pattern",
            )

    def extract_navigation_clarity(self) -> None:
        """Extract navigation clarity information."""
        result = {
            "entry_path_complete": False,
            "entry_steps": [],
            "depth_level": 0,
        }

        patterns = [
            r'(?:entry|access|path|navigation)[.:]\s*([^\n]+)',
            r'(?:go to|navigate to|open)[.:]\s*([^\n]+)',
            r'(?:step\s*one|first step)[.:]\s*([^\n]+)',
        ]

        for pattern in patterns:
            for match in re.finditer(pattern, self.raw_text, re.IGNORECASE):
                steps = re.split(r'\s*[>→/]\s*', match.group(1))
                if len(steps) >= 2:
                    path = " > ".join(s.strip() for s in steps if s.strip())
                    if path not in result["entry_steps"]:
                        result["entry_steps"].append(path)

        if result["entry_steps"]:
            result["entry_path_complete"] = True
            result["depth_level"] = max(len(s.split(">")) for s in result["entry_steps"])
            self.schema["usability_navigation_clarity"] = ExtractedValue(
                value=result,
                evidence=f"Found {len(result['entry_steps'])} entry paths",
                confidence=0.75,
                source_type="pattern",
            )

    def extract_step_self_containment(self) -> None:
        """Extract step self-containment metrics."""
        result = {
            "total_steps": 0,
            "self_contained_steps": 0,
            "external_references": [],
            "self_containment_ratio": 1.0,
        }

        all_steps: List[str] = []
        for pattern in [
            r'(?:step\s*\d+|first|second|third)[.:]\s*(.+?)(?=\n|$)',
            r'^\d+[.\)]\s+(.+)$',
        ]:
            all_steps.extend(re.findall(pattern, self.raw_text, re.MULTILINE | re.IGNORECASE))

        result["total_steps"] = len(all_steps)

        ref_patterns = [
            r'(?:see|refer to|check)\s+["\u00ab]([^"\u00bb]+)',
            r'(?:for more|details).{0,30}see\s+([^\n,.]+)',
        ]

        for idx, step in enumerate(all_steps, 1):
            has_ref = any(re.search(p, step, re.IGNORECASE) for p in ref_patterns)
            if has_ref:
                result["external_references"].append({"step": idx, "context": step[:100]})
            else:
                result["self_contained_steps"] += 1

        if result["total_steps"] > 0:
            result["self_containment_ratio"] = round(
                result["self_contained_steps"] / result["total_steps"], 2
            )
            self.schema["usability_step_self_containment"] = ExtractedValue(
                value=result,
                evidence=f"{result['total_steps']} steps, {result['self_containment_ratio']} self-contained",
                confidence=0.6,
                source_type="inference",
            )

    def extract_user_tips(self) -> None:
        """Extract user tips and warnings."""
        tips: List[str] = []

        for pattern in [
            r'(?:tip|hint|pro tip)[.:]\s*([^\n]+)',
            r'(?:note|important)[.:]\s*([^\n]+)',
            r'(?:warning|caution)[.:]\s*([^\n]+)',
        ]:
            for m in re.finditer(pattern, self.raw_text, re.IGNORECASE):
                tip = m.group(1).strip()
                if len(tip) > 3:
                    tips.append(tip)

        # Blockquotes
        for q in re.findall(r'>\s*([^\n]+)', self.raw_text):
            q = q.strip()
            if len(q) > 3 and not q.startswith('http'):
                tips.append(q)

        unique_tips = list(dict.fromkeys(tips))
        if unique_tips:
            self.schema["usability_user_tips"] = ExtractedValue(
                value=unique_tips,
                evidence=f"Found {len(unique_tips)} tips",
                confidence=0.8,
                source_type="pattern",
            )

    def extract_brand_voice(self) -> None:
        """
        Brand voice fallback extraction (rule-based).
        Used when LLM is not available. Provides basic scoring based on patterns.
        The full LLM-based evaluation is handled by BrandVoiceLLMExtractor.
        """
        text_lower = self.raw_text.lower()
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', self.raw_text) if s.strip()]
        total_sentences = max(len(sentences), 1)

        # Basic heuristic scoring for fallback
        # Dimension 1: inclusivity (包容亲和)
        inclusivity_pos = len(re.findall(r'\b(you can|feel free|you\'re able|whether you)\b', text_lower))
        inclusivity_neg = len(re.findall(r'\b(obviously|of course|as you know|clearly)\b', text_lower))
        inclusivity_score = min(5, max(1, 4 + inclusivity_pos - inclusivity_neg * 2))

        # Dimension 2: naturalness (口语自然)
        formal_patterns = len(re.findall(r'\b(it is imperative|users are advised|the aforementioned|henceforth)\b', text_lower))
        natural_patterns = len(re.findall(r'\b(don\'t|you\'ll|we\'re|can\'t|it\'s|here\'s)\b', text_lower))
        naturalness_score = min(5, max(1, 4 + natural_patterns - formal_patterns * 2))

        # Dimension 3: clarity (清晰易懂)
        avg_words = sum(len(s.split()) for s in sentences) / total_sentences
        clarity_score = 5 if avg_words <= 20 else (4 if avg_words <= 25 else (3 if avg_words <= 35 else 2))

        # Dimension 4: tone (语气友善中立)
        threatening = len(re.findall(r'\b(you must|failure to|will result in|warning|immediately)\b', text_lower))
        friendly = len(re.findall(r'\b(keep in mind|if you need help|no worries|glad to)\b', text_lower))
        tone_score = min(5, max(1, 4 + friendly - threatening * 2))

        scores = {
            "inclusivity": inclusivity_score,
            "naturalness": naturalness_score,
            "clarity": clarity_score,
            "tone": tone_score,
        }
        total_score = int((sum(scores.values()) / 20) * 100)

        # Generate deductions for scores < 4
        deductions = []
        if inclusivity_score < 4:
            deductions.append({
                "dimension": "inclusivity",
                "reason": "Contains condescending or assumption-heavy language",
                "original_text": "(rule-based detection)",
                "suggestion": "Avoid words like 'obviously', 'clearly' that assume user knowledge"
            })
        if naturalness_score < 4:
            deductions.append({
                "dimension": "naturalness",
                "reason": "Overly formal or stiff phrasing detected",
                "original_text": "(rule-based detection)",
                "suggestion": "Use contractions and everyday vocabulary for natural tone"
            })
        if clarity_score < 4:
            deductions.append({
                "dimension": "clarity",
                "reason": f"Average sentence length ({avg_words:.0f} words) may be too long",
                "original_text": "(rule-based detection)",
                "suggestion": "Keep sentences concise (under 25 words) for better readability"
            })
        if tone_score < 4:
            deductions.append({
                "dimension": "tone",
                "reason": "Contains pressuring or threatening language",
                "original_text": "(rule-based detection)",
                "suggestion": "Replace 'must/failure/warning' with softer alternatives like 'keep in mind'"
            })

        result = {
            "scores": scores,
            "total_score": total_score,
            "deductions": deductions,
            "summary": "Rule-based fallback evaluation (LLM unavailable)",
            "overall_pass": all(s >= 4 for s in scores.values()),
        }

        self.schema["brand_voice"] = ExtractedValue(
            value=result,
            evidence=f"Fallback scores: inclusivity={inclusivity_score}, naturalness={naturalness_score}, clarity={clarity_score}, tone={tone_score}",
            confidence=0.4,
            source_type="rule_fallback",
        )

    def extract_prohibited_words(self) -> None:
        """Check for prohibited words."""
        found: List[Dict] = []

        for category, words in PROHIBITED_WORDS.items():
            for word in words:
                for match in re.finditer(r'\b' + re.escape(word) + r'\b', self.raw_text, re.IGNORECASE):
                    ctx_start = max(0, match.start() - 20)
                    ctx_end = min(len(self.raw_text), match.end() + 20)
                    found.append({
                        "word": word,
                        "category": category,
                        "position": match.start(),
                        "context": self.raw_text[ctx_start:ctx_end],
                    })

        # Competitive negativity patterns
        for pattern in [
            r'(?:unlike|not like)\s+\w+',
            r'(?:better|superior)\s+than\s+\w+',
        ]:
            for match in re.finditer(pattern, self.raw_text, re.IGNORECASE):
                ctx_start = max(0, match.start() - 20)
                ctx_end = min(len(self.raw_text), match.end() + 20)
                found.append({
                    "word": match.group(0),
                    "category": "competitive",
                    "position": match.start(),
                    "context": self.raw_text[ctx_start:ctx_end],
                })

        if found:
            self.schema["brand_prohibited_words"] = ExtractedValue(
                value=found,
                evidence=f"Found {len(found)} prohibited words",
                confidence=0.9,
                source_type="pattern",
            )

    # ---- Main Extraction ----

    def extract(self, text: str) -> Dict[str, ExtractedValue]:
        """Run all rule-based extractions."""
        self.raw_text = text
        self.lines = text.splitlines()
        self.init_schema()

        # Base
        self.extract_from_key_value()
        self.extract_from_sections()

        # Extended
        self.extract_usability_deeplinks()
        self.extract_navigation_clarity()
        self.extract_step_self_containment()
        self.extract_user_tips()
        self.extract_brand_voice()
        self.extract_prohibited_words()

        return self.schema


# ============================================================================
#  Layer 2: NLP Enhancement (spaCy-based)
# ============================================================================

class NLPExtractor:
    """
    NLP-enhanced extraction using spaCy.
    Falls back gracefully if spaCy is not installed.
    """

    def __init__(self, model_name: str = "en_core_web_sm"):
        self.nlp = None
        self.model_name = model_name
        try:
            import spacy
            self.nlp = spacy.load(model_name)
            logger.info(f"NLP engine loaded: {model_name}")
        except ImportError:
            logger.warning("spaCy not installed. NLP layer disabled. Install with: pip install spacy")
        except OSError:
            logger.warning(f"spaCy model '{model_name}' not found. NLP layer disabled. Download with: python -m spacy download {model_name}")

    @property
    def available(self) -> bool:
        return self.nlp is not None

    def extract(self, text: str, target_fields: List[str]) -> Dict[str, ExtractionResult]:
        """
        Extract fields using NLP techniques.
        Only processes fields that are in target_fields.
        """
        if not self.available:
            return {}

        results: Dict[str, ExtractionResult] = {}
        doc = self.nlp(text[:50000])  # Limit for performance

        # Entity extraction
        entities = self._extract_entities(doc)
        actions = self._extract_action_verbs(doc)

        # Map entities to fields
        entity_field_map = {
            "product_name": ("products", 0.75),
            "supported_platform": ("platforms", 0.7),
            "supported_region": ("locations", 0.7),
        }

        for field_name in target_fields:
            if field_name in entity_field_map:
                entity_key, conf = entity_field_map[field_name]
                values = entities.get(entity_key, [])
                if values:
                    results[field_name] = ExtractionResult(
                        value=values,
                        evidence=f"NLP entities ({entity_key}): {values[:5]}",
                        confidence=conf,
                        source="nlp",
                    )

            if field_name == "main_flow_steps" and actions:
                results[field_name] = ExtractionResult(
                    value=actions,
                    evidence=f"NLP action verbs: {actions[:5]}",
                    confidence=0.65,
                    source="nlp",
                )

            if field_name == "supported_user_role":
                roles = self._extract_user_roles(doc)
                if roles:
                    results[field_name] = ExtractionResult(
                        value=roles,
                        evidence=f"NLP user roles: {roles[:5]}",
                        confidence=0.6,
                        source="nlp",
                    )

            if field_name == "minimum_version":
                versions = self._extract_versions(text)
                if versions:
                    results[field_name] = ExtractionResult(
                        value=versions,
                        evidence=f"NLP versions: {versions[:5]}",
                        confidence=0.7,
                        source="nlp",
                    )

        return results

    def _extract_entities(self, doc) -> Dict[str, List[str]]:
        """Extract named entities grouped by type."""
        entities: Dict[str, List[str]] = {
            "products": [],
            "platforms": [],
            "locations": [],
        }

        platform_keywords = {"ios", "android", "web", "desktop", "macos", "windows", "linux", "ipad", "iphone"}

        for ent in doc.ents:
            text = ent.text.strip()
            if not text:
                continue

            if ent.label_ in ("PRODUCT", "ORG", "WORK_OF_ART"):
                if text.lower() not in platform_keywords:
                    entities["products"].append(text)
            elif ent.label_ in ("GPE", "LOC"):
                entities["locations"].append(text)

        # Also scan for platform keywords in text
        text_lower = doc.text.lower()
        for kw in platform_keywords:
            if re.search(r'\b' + re.escape(kw) + r'\b', text_lower):
                if kw.capitalize() not in entities["platforms"]:
                    entities["platforms"].append(kw.capitalize())

        # Deduplicate
        for key in entities:
            entities[key] = list(dict.fromkeys(entities[key]))

        return entities

    def _extract_action_verbs(self, doc) -> List[str]:
        """Extract action verbs from root tokens."""
        actions: List[str] = []

        for sent in doc.sents:
            for token in sent:
                if token.pos_ == "VERB" and token.dep_ in ("ROOT", "xcomp"):
                    # Build verb phrase
                    phrase_parts = [token.text]
                    for child in token.children:
                        if child.dep_ in ("dobj", "prep", "pobj", "advmod", "det"):
                            phrase_parts.append(child.text)
                    actions.append(" ".join(phrase_parts))

        return list(dict.fromkeys(actions))

    def _extract_user_roles(self, doc) -> List[str]:
        """Extract user roles from text."""
        roles: List[str] = []
        role_patterns = [
            r'\b(admin|administrator|editor|viewer|owner|member|guest|user|manager|moderator)s?\b',
        ]

        text_lower = doc.text.lower()
        for pattern in role_patterns:
            for match in re.finditer(pattern, text_lower):
                role = match.group(1).strip()
                if role not in roles:
                    roles.append(role.capitalize())

        return roles

    def _extract_versions(self, text: str) -> List[str]:
        """Extract version numbers from text."""
        versions: List[str] = []
        # Match patterns like "v1.2.3", "version 3.0", "iOS 14+"
        patterns = [
            r'\bv?(\d+\.\d+(?:\.\d+)?)\s*(?:or later|\+|and above)?\b',
            r'(?:version|ver|v)\s*(\d+\.\d+(?:\.\d+)?)',
        ]

        for pattern in patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                v = match.group(0).strip()
                if v not in versions:
                    versions.append(v)

        return versions


# ============================================================================
#  Layer 3: LLM Semantic Extraction
# ============================================================================

class LLMExtractor:
    """
    LLM-based semantic extraction.
    Supports any LLM client that implements the LLMClient interface.
    """

    EXTRACTION_PROMPT = """You are a precise schema extractor for help center articles.

## Task
Extract the following fields from the article text below.

## Fields to Extract
{field_descriptions}

## Rules
1. Only extract information that is EXPLICITLY stated in the text.
2. If a field value is not mentioned, set its value to null and confidence to 0.
3. For list fields, extract ALL mentioned items as a JSON array of strings.
4. For object fields, provide the appropriate JSON structure.
5. For each field, provide:
   - "value": the extracted value (string, list, object, or null)
   - "evidence": the exact text snippet supporting this extraction (max 200 chars)
   - "confidence": a float from 0.0 to 1.0 indicating extraction certainty

## Article Text
---
{article_text}
---

## Output Format
Return ONLY a valid JSON object with field names as keys. No explanation, no markdown fencing.
Example structure:
{{"feature_name": {{"value": "...", "evidence": "...", "confidence": 0.9}}, ...}}
"""

    def __init__(self, client: Optional[Any] = None):
        """
        Initialize with an LLM client.

        The client must implement a `generate(prompt: str) -> str` method.
        If client is None, attempts to use OpenAI-compatible API.
        """
        self.client = client
        self._available = client is not None

        if client is None:
            self._try_init_default_client()

    def _try_init_default_client(self) -> None:
        """Try to initialize via shared reviewer_scripts.llm_client.

        Uses env vars LLM_PROVIDER / LLM_API_KEY / LLM_BASE_URL / LLM_MODEL.
        Gracefully falls back to mock provider when no key is present, so
        LLM extraction is always "available" (with locally synthesized output).
        """
        try:
            from reviewer_scripts.llm_client import (
                chat_json,
                resolve_provider,
                provider_info,
            )
            # We store the provider-info on the instance so the caller can
            # log which provider is active. The actual chat_json() call is
            # made via the shared module — no "client" object needed here.
            self._provider = resolve_provider()
            self._provider_meta = provider_info()
            self.client = None  # signals: use llm_client.chat_json directly
            self._available = True
            logger.info(
                f"LLM client initialized via shared llm_client module: "
                f"provider={self._provider_meta.get('provider', 'mock')}, "
                f"model={self._provider_meta.get('model', 'mock-heuristic')}"
            )
        except Exception as e:
            logger.warning(f"LLM client init failed ({e}). LLM layer disabled.")

    @property
    def available(self) -> bool:
        return self._available

    def _generate(self, prompt: str) -> str:
        """Call the shared llm_client.chat_json() and return the raw JSON
        string.  Falls back gracefully to mock heuristic output."""
        try:
            from reviewer_scripts.llm_client import chat_json
            result = chat_json(
                system="You are a precise schema extractor for help center articles. Output valid JSON.",
                user="Field extraction request",
                user_prompt=prompt,
            )
            import json as _json
            if result:
                return _json.dumps(result, ensure_ascii=False)
            return "{}"
        except Exception as e:
            logger.warning(f"LLM extraction fallback to empty: {e}")
            return "{}"

    def extract(self, text: str, target_fields: List[str]) -> Dict[str, ExtractionResult]:
        """Extract fields using LLM."""
        if not self.available:
            return {}

        # Build field descriptions for target fields only
        field_descs = "\n".join(
            f"- **{f}**: {FIELD_DESCRIPTIONS.get(f, 'No description')}"
            for f in target_fields
            if f in FIELD_DESCRIPTIONS
        )

        prompt = self.EXTRACTION_PROMPT.format(
            field_descriptions=field_descs,
            article_text=text[:10000],  # Limit context length
        )

        try:
            response = self._generate(prompt)
            return self._parse_response(response)
        except Exception as e:
            logger.error(f"LLM extraction failed: {e}")
            return {}

    def _parse_response(self, response: str) -> Dict[str, ExtractionResult]:
        """Parse LLM JSON response into ExtractionResults."""
        # Strip markdown fencing if present
        cleaned = re.sub(r'^```(?:json)?\s*', '', response.strip())
        cleaned = re.sub(r'\s*```$', '', cleaned)

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM response as JSON: {e}")
            # Attempt to extract JSON from response
            json_match = re.search(r'\{[^{}]+\}', response, re.DOTALL)
            if json_match:
                try:
                    data = json.loads(json_match.group(0))
                except json.JSONDecodeError:
                    return {}
            else:
                return {}

        results: Dict[str, ExtractionResult] = {}
        for field_name, field_data in data.items():
            if not isinstance(field_data, dict):
                continue

            value = field_data.get("value")
            evidence = str(field_data.get("evidence", ""))
            confidence = float(field_data.get("confidence", 0.5))

            # Clamp confidence
            confidence = max(0.0, min(1.0, confidence))

            results[field_name] = ExtractionResult(
                value=value,
                evidence=evidence[:200],
                confidence=round(confidence, 2),
                source="llm",
            )

        return results


# ============================================================================
#  Brand Voice LLM Evaluator
# ============================================================================

class BrandVoiceLLMExtractor:
    """
    LLM-based brand voice evaluator.
    Evaluates article tone across 4 dimensions:
    - inclusivity (包容亲和)
    - naturalness (口语自然)
    - clarity (清晰易懂)
    - tone (语气友善中立)

    Directly outputs scores, deduction reasons, and suggestions.
    Does NOT require Ground Truth comparison.
    """

    DIMENSIONS = {
        "inclusivity": {"name": "包容亲和", "weight": 0.25},
        "naturalness": {"name": "口语自然", "weight": 0.25},
        "clarity": {"name": "清晰易懂", "weight": 0.25},
        "tone": {"name": "语气友善中立", "weight": 0.25},
    }

    def __init__(self, client: Optional[Any] = None):
        """
        Initialize the brand voice evaluator.

        If `client` is provided, it will be used directly (must support the
        shared llm_client API or be an OpenAI-compatible client). Otherwise,
        the shared `reviewer_scripts.llm_client` module is used, which
        auto-detects LLM_PROVIDER / LLM_API_KEY and gracefully falls back
        to local heuristics (mock provider) when no key is set.
        """
        self.client = client
        self._model = "gpt-4o-mini"
        if client is not None:
            self._available = True
        else:
            self._try_init_default_client()

    def _try_init_default_client(self) -> None:
        """Delegate to the shared llm_client module (mock-safe)."""
        try:
            from reviewer_scripts.llm_client import (
                resolve_provider,
                provider_info,
            )
            self._provider = resolve_provider()
            self._provider_meta = provider_info()
            self._available = True
            self.client = None  # signals: use llm_client.chat_json()
            logger.info(
                f"BrandVoiceLLM via shared llm_client: "
                f"provider={self._provider_meta.get('provider', 'mock')}, "
                f"model={self._provider_meta.get('model', 'mock-heuristic')}"
            )
        except Exception as e:
            logger.warning(f"BrandVoiceLLM init failed ({e}). Will use rule fallback.")

    @property
    def available(self) -> bool:
        return self._available

    def _generate(self, system_prompt: str, user_prompt: str) -> str:
        """Call the shared llm_client.chat_json()."""
        try:
            from reviewer_scripts.llm_client import chat_json
            result = chat_json(
                system=system_prompt,
                user="Please evaluate the article brand voice.",
                user_prompt=user_prompt,
            )
            import json as _json
            if result:
                return _json.dumps(result, ensure_ascii=False)
            return ""
        except Exception as e:
            logger.warning(f"BrandVoiceLLM generation failed ({e}). Using rule fallback.")
            return ""

    def evaluate(self, article_text: str) -> Dict[str, Any]:
        """
        Evaluate article brand voice using LLM.

        Returns:
            Dict with scores, total_score, deductions, summary, overall_pass
        """
        if not self.available:
            logger.warning("BrandVoiceLLM not available, returning None")
            return None

        # Truncate text to avoid token limit
        clean_text = self._clean_text(article_text)
        if len(clean_text) < 50:
            logger.warning("Article too short for brand voice evaluation")
            return None

        user_prompt = BRAND_VOICE_USER_PROMPT.format(article_text=clean_text[:8000])

        try:
            response = self._generate(BRAND_VOICE_SYSTEM_PROMPT, user_prompt)
            result = self._parse_response(response)
            if result:
                # Add overall_pass flag
                scores = result.get("scores", {})
                result["overall_pass"] = all(
                    scores.get(dim, 0) >= 4 for dim in self.DIMENSIONS
                )
                return result
        except Exception as e:
            logger.error(f"BrandVoiceLLM evaluation failed: {e}")

        # Retry once on failure
        try:
            logger.info("Retrying BrandVoiceLLM evaluation...")
            response = self._generate(BRAND_VOICE_SYSTEM_PROMPT, user_prompt)
            result = self._parse_response(response)
            if result:
                scores = result.get("scores", {})
                result["overall_pass"] = all(
                    scores.get(dim, 0) >= 4 for dim in self.DIMENSIONS
                )
                return result
        except Exception as e:
            logger.error(f"BrandVoiceLLM retry also failed: {e}")

        return None

    def _clean_text(self, text: str) -> str:
        """Clean article text for evaluation (remove code blocks, URLs, etc.)."""
        # Remove code blocks
        cleaned = re.sub(r'```[\s\S]*?```', '[code block]', text)
        # Remove URLs
        cleaned = re.sub(r'https?://[^\s]+', '[URL]', cleaned)
        # Remove markdown image syntax
        cleaned = re.sub(r'!\[.*?\]\(.*?\)', '[image]', cleaned)
        # Remove excessive whitespace
        cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
        return cleaned.strip()

    def _parse_response(self, response: str) -> Optional[Dict[str, Any]]:
        """Parse LLM JSON response."""
        # Strip markdown fencing if present
        cleaned = re.sub(r'^```(?:json)?\s*', '', response.strip())
        cleaned = re.sub(r'\s*```$', '', cleaned)

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            # Attempt to extract JSON from response
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                try:
                    data = json.loads(json_match.group(0))
                except json.JSONDecodeError:
                    logger.error("Failed to parse BrandVoiceLLM response as JSON")
                    return None
            else:
                logger.error("No JSON found in BrandVoiceLLM response")
                return None

        # Validate required fields
        if "scores" not in data:
            logger.error("BrandVoiceLLM response missing 'scores' field")
            return None

        scores = data["scores"]
        required_dims = {"inclusivity", "naturalness", "clarity", "tone"}
        if not all(dim in scores for dim in required_dims):
            logger.error(f"BrandVoiceLLM response missing dimension scores")
            return None

        # Clamp scores to 1-5
        for dim in required_dims:
            scores[dim] = max(1, min(5, int(scores[dim])))

        # Recalculate total_score for consistency
        data["total_score"] = int((sum(scores.values()) / 20) * 100)

        # Ensure deductions is a list
        if "deductions" not in data or not isinstance(data["deductions"], list):
            data["deductions"] = []

        # Ensure summary exists
        if "summary" not in data or not isinstance(data["summary"], str):
            data["summary"] = ""

        return data


# ============================================================================
#  Result Fusion Engine
# ============================================================================

class ResultFusion:
    """
    Multi-source result fusion with confidence calibration.
    Combines results from rule, NLP, and LLM sources.
    """

    def __init__(self, source_weights: Optional[Dict[str, float]] = None):
        self.source_weights = source_weights or {
            "llm": 0.50,
            "nlp": 0.30,
            "rule": 0.20,
        }

    def fuse(
        self,
        rule_results: Dict[str, ExtractedValue],
        nlp_results: Optional[Dict[str, ExtractionResult]] = None,
        llm_results: Optional[Dict[str, ExtractionResult]] = None,
    ) -> Dict[str, Dict]:
        """
        Fuse extraction results from multiple sources.

        Strategy:
        - If only one source has a value, use it directly.
        - If multiple sources have values, use weighted voting.
        - For list fields, merge all items with deduplication.
        - For string/object fields, prefer higher-weighted source.
        """
        nlp_results = nlp_results or {}
        llm_results = llm_results or {}

        fused: Dict[str, Dict] = {}

        for field_name, field_type in ALL_FIELDS.items():
            candidates: List[ExtractionResult] = []

            # Collect from rule engine
            rule_val = rule_results.get(field_name)
            if rule_val and rule_val.value is not None:
                candidates.append(ExtractionResult(
                    value=rule_val.value,
                    evidence=rule_val.evidence,
                    confidence=rule_val.confidence,
                    source="rule",
                ))

            # Collect from NLP
            if field_name in nlp_results:
                candidates.append(nlp_results[field_name])

            # Collect from LLM
            if field_name in llm_results:
                candidates.append(llm_results[field_name])

            if not candidates:
                # No source found a value
                fused[field_name] = {
                    "value": [] if field_type == "list" else ({} if field_type == "object" else None),
                    "evidence": "",
                    "evidence_snippet": "",
                    "confidence": 0.0,
                    "source_type": "none",
                    "sources": [],
                }
                continue

            if len(candidates) == 1:
                # Single source
                c = candidates[0]
                ev = str(c.evidence or "")[:200]
                fused[field_name] = {
                    "value": c.value,
                    "evidence": c.evidence,
                    "evidence_snippet": ev,
                    "confidence": c.confidence,
                    "source_type": c.source,
                    "sources": [c.source],
                }
                continue

            # Multiple sources → fusion
            merged = self._merge_candidates(field_name, field_type, candidates)
            # Add evidence_snippet = highest-confidence candidate's evidence
            best = max(candidates, key=lambda x: getattr(x, "confidence", 0))
            merged["evidence_snippet"] = str(getattr(best, "evidence", "") or "")[:200]
            fused[field_name] = merged

        return fused

    def _merge_candidates(
        self,
        field_name: str,
        field_type: str,
        candidates: List[ExtractionResult],
    ) -> Dict:
        """Merge multiple extraction candidates for the same field."""

        if field_type == "list":
            return self._merge_list_field(candidates)
        elif field_type == "object":
            return self._merge_object_field(candidates)
        else:
            return self._merge_string_field(candidates)

    def _merge_list_field(self, candidates: List[ExtractionResult]) -> Dict:
        """Merge list fields by collecting all items with deduplication."""
        all_items: List[str] = []
        source_contributions: Dict[str, int] = defaultdict(int)
        all_evidence: List[str] = []

        # Sort by source weight (highest first) for priority
        sorted_candidates = sorted(
            candidates,
            key=lambda c: self.source_weights.get(c.source, 0.1),
            reverse=True,
        )

        for c in sorted_candidates:
            if isinstance(c.value, list):
                new_items = [str(item).strip() for item in c.value if item is not None]
                for item in new_items:
                    if item.lower() not in [i.lower() for i in all_items]:
                        all_items.append(item)
                        source_contributions[c.source] += 1
                if c.evidence:
                    all_evidence.append(f"[{c.source}] {c.evidence}")

        # Calculate fused confidence
        num_sources = len(set(c.source for c in candidates))
        avg_confidence = sum(c.confidence for c in candidates) / len(candidates)
        source_bonus = min(num_sources * 0.05, 0.15)  # Multi-source agreement bonus
        fused_confidence = min(avg_confidence + source_bonus, 0.98)

        return {
            "value": all_items,
            "evidence": "; ".join(all_evidence[:3]),
            "confidence": round(fused_confidence, 2),
            "source_type": "fused",
            "sources": list(dict.fromkeys(c.source for c in candidates)),
        }

    def _merge_string_field(self, candidates: List[ExtractionResult]) -> Dict:
        """Merge string fields by selecting the best candidate."""
        # Score each candidate: weight * confidence
        best = max(
            candidates,
            key=lambda c: self.source_weights.get(c.source, 0.1) * c.confidence,
        )

        # Check for agreement between sources
        values = [str(c.value).lower().strip() for c in candidates if c.value]
        agreement = len(set(values)) == 1

        confidence = best.confidence
        if agreement and len(candidates) > 1:
            confidence = min(confidence + 0.1, 0.98)

        return {
            "value": best.value,
            "evidence": best.evidence,
            "confidence": round(confidence, 2),
            "source_type": "fused",
            "sources": list(dict.fromkeys(c.source for c in candidates)),
        }

    def _merge_object_field(self, candidates: List[ExtractionResult]) -> Dict:
        """Merge object fields by selecting the best candidate."""
        # Prefer the source with highest weight * confidence
        best = max(
            candidates,
            key=lambda c: self.source_weights.get(c.source, 0.1) * c.confidence,
        )

        return {
            "value": best.value,
            "evidence": best.evidence,
            "confidence": round(best.confidence, 2),
            "source_type": "fused",
            "sources": list(dict.fromkeys(c.source for c in candidates)),
        }


# ============================================================================
#  Semantic Label Matcher (optional enhancement)
# ============================================================================

class SemanticLabelMatcher:
    """
    Semantic similarity-based label matching using sentence embeddings.
    Falls back gracefully if sentence-transformers is not installed.
    """

    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        self.model = None
        self._label_embeddings: Dict[str, Any] = {}
        self._available = False

        try:
            from sentence_transformers import SentenceTransformer
            import numpy as np
            self.model = SentenceTransformer(model_name)
            self._np = np
            self._build_embeddings()
            self._available = True
            logger.info(f"Semantic matcher loaded: {model_name}")
        except ImportError:
            logger.warning("sentence-transformers not installed. Semantic matching disabled.")

    @property
    def available(self) -> bool:
        return self._available

    def _build_embeddings(self) -> None:
        """Pre-compute label embeddings for all fields."""
        for field_name, labels in ALL_LABEL_MAP.items():
            embeddings = self.model.encode(labels)
            self._label_embeddings[field_name] = self._np.mean(embeddings, axis=0)

    def find_field(self, text: str, threshold: float = 0.6) -> Optional[Tuple[str, float]]:
        """Find the best matching field using semantic similarity."""
        if not self._available:
            return None

        text_embedding = self.model.encode([text])[0]

        best_field = None
        best_score = 0.0

        for field_name, label_emb in self._label_embeddings.items():
            score = float(self._np.dot(text_embedding, label_emb) / (
                self._np.linalg.norm(text_embedding) * self._np.linalg.norm(label_emb)
            ))
            if score > best_score and score >= threshold:
                best_score = score
                best_field = field_name

        if best_field:
            return best_field, round(best_score, 3)
        return None


# ============================================================================
#  Hybrid Schema Extractor (Main Entry Point)
# ============================================================================

class HybridSchemaExtractor:
    """
    Three-layer hybrid schema extractor.

    Layer 1: Rule Engine (fast, deterministic)
    Layer 2: NLP Enhancement (medium cost, spaCy)
    Layer 3: LLM Semantic Extraction (high cost, high accuracy)

    Only escalates to higher layers for low-confidence fields.
    """

    def __init__(
        self,
        llm_client: Optional[Any] = None,
        nlp_model: str = "en_core_web_sm",
        semantic_model: str = "paraphrase-multilingual-MiniLM-L12-v2",
        confidence_thresholds: Optional[Dict[str, float]] = None,
        enable_nlp: bool = True,
        enable_llm: bool = True,
        enable_semantic: bool = True,
    ):
        # Thresholds for layer escalation
        self.thresholds = confidence_thresholds or {
            "high": 0.80,   # Above this → rule result is sufficient
            "medium": 0.50, # Above this → try NLP enhancement
            "low": 0.0,     # Below medium → escalate to LLM
        }

        # Layer 1: Rule Engine (always available)
        self.rule_extractor = RuleExtractor()
        logger.info("Layer 1 (Rule Engine): initialized")

        # Layer 2: NLP
        self.nlp_extractor = NLPExtractor(model_name=nlp_model) if enable_nlp else None
        if self.nlp_extractor and self.nlp_extractor.available:
            logger.info("Layer 2 (NLP Enhancement): initialized")
        else:
            logger.info("Layer 2 (NLP Enhancement): disabled")

        # Layer 3: LLM
        self.llm_extractor = LLMExtractor(client=llm_client) if enable_llm else None
        if self.llm_extractor and self.llm_extractor.available:
            logger.info("Layer 3 (LLM Extraction): initialized")
        else:
            logger.info("Layer 3 (LLM Extraction): disabled")

        # Semantic label matcher (optional enhancement for rule engine)
        self.semantic_matcher = None
        if enable_semantic:
            self.semantic_matcher = SemanticLabelMatcher(model_name=semantic_model)
            if self.semantic_matcher.available:
                logger.info("Semantic Label Matcher: initialized")

        # Result fusion
        self.fusion = ResultFusion()

        # Brand Voice LLM Evaluator (independent from general LLM extraction)
        self.brand_voice_evaluator = BrandVoiceLLMExtractor(client=llm_client) if enable_llm else None
        if self.brand_voice_evaluator and self.brand_voice_evaluator.available:
            logger.info("Brand Voice LLM Evaluator: initialized")
        else:
            logger.info("Brand Voice LLM Evaluator: disabled (will use rule fallback)")

    def extract(self, text: str) -> Dict[str, Dict]:
        """
        Run the full three-layer extraction pipeline.

        Returns a dict with all 24 fields, each containing:
        - value: extracted value
        - evidence: supporting text
        - confidence: 0.0-1.0
        - source_type: "rule" | "nlp" | "llm" | "fused" | "none"
        - sources: list of contributing sources
        """
        logger.info(f"Starting extraction on {len(text)} chars")

        # ---- Layer 1: Rule Engine ----
        rule_results = self.rule_extractor.extract(text)
        logger.info(f"Layer 1 complete: {sum(1 for v in rule_results.values() if v.value)}/{len(rule_results)} fields extracted")

        # Classify fields by confidence
        high_conf: List[str] = []
        medium_conf: List[str] = []
        low_conf: List[str] = []

        for field_name, result in rule_results.items():
            if result.confidence >= self.thresholds["high"]:
                high_conf.append(field_name)
            elif result.confidence >= self.thresholds["medium"]:
                medium_conf.append(field_name)
            else:
                low_conf.append(field_name)

        logger.info(f"  High confidence: {len(high_conf)}, Medium: {len(medium_conf)}, Low: {len(low_conf)}")

        # ---- Layer 2: NLP Enhancement ----
        nlp_results: Dict[str, ExtractionResult] = {}
        nlp_targets = medium_conf + low_conf

        if self.nlp_extractor and self.nlp_extractor.available and nlp_targets:
            logger.info(f"Layer 2: Processing {len(nlp_targets)} fields with NLP...")
            nlp_results = self.nlp_extractor.extract(text, nlp_targets)
            logger.info(f"Layer 2 complete: {len(nlp_results)} fields enhanced")

        # ---- Layer 3: LLM Extraction ----
        llm_results: Dict[str, ExtractionResult] = {}
        # Escalate to LLM: fields still low confidence after NLP
        llm_targets = []
        for field_name in low_conf:
            if field_name in nlp_results and nlp_results[field_name].confidence >= self.thresholds["high"]:
                continue  # NLP already boosted it
            # Skip brand_voice - handled separately by BrandVoiceLLMExtractor
            if field_name == "brand_voice":
                continue
            llm_targets.append(field_name)

        if self.llm_extractor and self.llm_extractor.available and llm_targets:
            logger.info(f"Layer 3: Processing {len(llm_targets)} fields with LLM...")
            llm_results = self.llm_extractor.extract(text, llm_targets)
            logger.info(f"Layer 3 complete: {len(llm_results)} fields extracted")

        # ---- Fusion ----
        logger.info("Fusing results from all layers...")
        fused = self.fusion.fuse(rule_results, nlp_results, llm_results)

        # ---- Brand Voice LLM Evaluation (independent step) ----
        logger.info("Running Brand Voice LLM evaluation...")
        if self.brand_voice_evaluator and self.brand_voice_evaluator.available:
            brand_result = self.brand_voice_evaluator.evaluate(text)
            if brand_result:
                # LLM evaluation successful - override rule fallback
                fused["brand_voice"] = {
                    "value": brand_result,
                    "evidence": f"LLM evaluation: total_score={brand_result.get('total_score', 0)}/100, "
                               f"deductions={len(brand_result.get('deductions', []))}",
                    "confidence": 0.85,
                    "source_type": "llm_brand_voice",
                    "sources": ["llm"],
                }
                logger.info(f"Brand Voice LLM: score={brand_result.get('total_score', 0)}/100, "
                           f"pass={brand_result.get('overall_pass', False)}")
            else:
                logger.warning("Brand Voice LLM evaluation returned None, using rule fallback")
        else:
            logger.info("Brand Voice LLM not available, using rule fallback result")

        # Log summary
        filled = sum(1 for v in fused.values() if v.get("value") not in (None, [], {}))
        logger.info(f"Extraction complete: {filled}/{len(fused)} fields have values")

        return fused


# ============================================================================
#  CLI Interface
# ============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Hybrid Schema Extractor V4 - Rule + NLP + LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Rule-only extraction (no external dependencies)
  python hybrid_schema_extractor.py -i article.md -o result.json

  # With NLP (requires: pip install spacy && python -m spacy download en_core_web_sm)
  python hybrid_schema_extractor.py -i article.md -o result.json --nlp

  # With LLM (requires: OPENAI_API_KEY env var)
  python hybrid_schema_extractor.py -i article.md -o result.json --llm

  # Full pipeline
  python hybrid_schema_extractor.py -i article.md -o result.json --nlp --llm

  # Read from stdin
  cat article.md | python hybrid_schema_extractor.py -i - -o result.json
        """,
    )

    parser.add_argument("-i", "--input", required=True, help="Input file path (use '-' for stdin)")
    parser.add_argument("-o", "--output", help="Output JSON file path")
    parser.add_argument("--pretty", action="store_true", default=True, help="Pretty print JSON")
    parser.add_argument("--nlp", action="store_true", default=False, help="Enable NLP layer (requires spaCy)")
    parser.add_argument("--llm", action="store_true", default=False, help="Enable LLM layer (requires API key)")
    parser.add_argument("--semantic", action="store_true", default=False, help="Enable semantic label matching")
    parser.add_argument("--verbose", "-v", action="store_true", default=False, help="Verbose logging")
    parser.add_argument("--fields", type=str, default=None, help="Comma-separated list of fields to extract (default: all)")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Load input text
    if args.input == "-":
        text = sys.stdin.read()
    else:
        text = Path(args.input).read_text(encoding="utf-8")

    # Initialize extractor
    extractor = HybridSchemaExtractor(
        enable_nlp=args.nlp,
        enable_llm=args.llm,
        enable_semantic=args.semantic,
    )

    # Extract
    result = extractor.extract(text)

    # Filter fields if specified
    if args.fields:
        target_fields = [f.strip() for f in args.fields.split(",")]
        result = {k: v for k, v in result.items() if k in target_fields}

    # Output
    indent = 2 if args.pretty else None
    output = json.dumps(result, ensure_ascii=False, indent=indent, default=str)

    if args.output:
        Path(args.output).write_text(output, encoding="utf-8")
        print(f"Output written to: {args.output}", file=sys.stderr)
    else:
        print(output)


if __name__ == "__main__":
    main()
