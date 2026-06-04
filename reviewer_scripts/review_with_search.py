#!/usr/bin/env python3
"""
review_with_search.py - Help Center Reviewer V3 集成入口

将 SOP 知识库检索与文章质量审查封装为一体化工作流：
1. 基于文章全文的语义向量检索，自动从 CS SOP 知识库中匹配最相关的 Ground Truth
2. 直接调用内部 reviewer 模块执行审查（无 subprocess 依赖）

依赖安装：
    pip install sentence-transformers chromadb --break-system-packages
"""

# ---- Environment sanitization (must run BEFORE importing httpx/hf_hub) ----
import os
for _k in ("CONSUL_HTTP_HOST", "CONSUL_HTTP_ADDR"):
    os.environ.pop(_k, None)


def _sanitize_no_proxy(val: str) -> str:
    """Drop IPv6 entries which break httpx URL parsing."""
    parts = [p.strip() for p in val.split(",") if p.strip()]
    return ",".join(p for p in parts if "::" not in p and not p.startswith("["))


for _k in ("NO_PROXY", "no_proxy"):
    if _k in os.environ:
        os.environ[_k] = _sanitize_no_proxy(os.environ[_k])
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
# ---------------------------------------------------------------------------

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional

# ============================================================================
# 路径配置
# ============================================================================

# 当前脚本所在目录 (Help_Center_Reviewer_V3/scripts/)
SCRIPT_DIR = Path(__file__).resolve().parent

# 知识库数据路径候选列表（按优先级）
_KB_CANDIDATES = [
    # 1. 部署路径
    Path("/data/user/skills/cs-sop-qa-knowledge-base/data"),
    # 2. Workspace 同级目录
    SCRIPT_DIR.parent.parent / "cs-sop-qa-knowledge-base" / "data",
]

# Embedding 模型配置
COLLECTION_NAME = "qa_knowledge_base"
DEFAULT_MODEL = "all-MiniLM-L6-v2"


def _resolve_kb_data_dir(custom_path: Optional[Path] = None) -> Path:
    """解析知识库数据目录，支持自定义路径和自动探测。"""
    if custom_path and custom_path.exists():
        return custom_path

    for candidate in _KB_CANDIDATES:
        chroma_dir = candidate / "chroma_db"
        if chroma_dir.exists():
            return candidate

    raise FileNotFoundError(
        "CS SOP Knowledge Base data not found. Searched paths:\n"
        + "\n".join(f"  - {c}" for c in _KB_CANDIDATES)
        + "\n\nPlease ensure cs-sop-qa-knowledge-base skill is installed, "
        "or use --kb-data-dir to specify the data directory."
    )


# ============================================================================
# 知识库检索模块（内嵌，无需外部 subprocess）
# ============================================================================

class SOPSearchEngine:
    """
    SOP 知识库语义检索引擎。
    直接封装 ChromaDB + SentenceTransformer，无外部依赖。
    """

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.db_dir = data_dir / "chroma_db"
        self.model_dir = data_dir / "embedding_model"
        self._collection = None
        self._model = None

    def _load_collection(self):
        """加载 ChromaDB collection（懒加载）。"""
        if self._collection is not None:
            return

        import chromadb

        if not self.db_dir.exists():
            raise FileNotFoundError(
                f"ChromaDB directory not found: {self.db_dir}. "
                "Run build_index.py first."
            )

        client = chromadb.PersistentClient(path=str(self.db_dir))
        existing = [c.name for c in client.list_collections()]

        if COLLECTION_NAME not in existing:
            raise ValueError(
                f"Collection '{COLLECTION_NAME}' not found in {self.db_dir}."
            )

        self._collection = client.get_collection(name=COLLECTION_NAME)

    def _load_model(self):
        """加载 embedding 模型（懒加载，优先本地缓存）。"""
        if self._model is not None:
            return

        from sentence_transformers import SentenceTransformer

        self._load_collection()
        model_name = (
            self._collection.metadata.get("model", DEFAULT_MODEL)
            if self._collection.metadata
            else DEFAULT_MODEL
        )

        print(f"[INFO] Loading embedding model: {model_name}", file=sys.stderr)

        if self.model_dir.exists() and (self.model_dir / "config.json").exists():
            print(f"[INFO] Using local model cache: {self.model_dir}", file=sys.stderr)
            self._model = SentenceTransformer(str(self.model_dir))
        else:
            print("[INFO] Downloading model from HF Hub...", file=sys.stderr)
            self._model = SentenceTransformer(model_name)
            try:
                self.model_dir.parent.mkdir(parents=True, exist_ok=True)
                self._model.save(str(self.model_dir))
                print(f"[INFO] Model cached to: {self.model_dir}", file=sys.stderr)
            except Exception as e:
                print(f"[WARN] Could not cache model: {e}", file=sys.stderr)

    def search(self, query: str, top_k: int = 5, min_score: float = 0.3) -> List[Dict]:
        """
        执行语义检索。

        Args:
            query: 检索文本（支持全文）
            top_k: 返回结果数
            min_score: 最低相似度阈值

        Returns:
            按相似度降序排列的结果列表
        """
        self._load_collection()
        self._load_model()

        # 使用与索引构建时相同的前缀
        query_text = f"Question: {query}"
        query_embedding = self._model.encode([query_text]).tolist()

        # 查询 ChromaDB
        n_results = min(top_k, self._collection.count())
        results = self._collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        # 格式化结果
        output: List[Dict] = []
        ids = results["ids"][0]
        metadatas = results["metadatas"][0]
        documents = results["documents"][0]
        distances = results["distances"][0]

        for qa_id, meta, doc, distance in zip(ids, metadatas, documents, distances):
            meta = meta or {}
            score = round(1.0 - distance, 4)  # cosine distance → similarity

            if score < min_score:
                continue

            output.append({
                "id": qa_id,
                "question": meta.get("question", ""),
                "answer": meta.get("answer") or doc or "",
                "category": meta.get("category", ""),
                "tags": meta.get("tags", ""),
                "deeplink": meta.get("deeplink", ""),
                "score": score,
            })

        # 如果全部低于阈值，至少返回 top-1
        if not output and ids:
            meta = metadatas[0] or {}
            output.append({
                "id": ids[0],
                "question": meta.get("question", ""),
                "answer": meta.get("answer") or documents[0] or "",
                "category": meta.get("category", ""),
                "tags": meta.get("tags", ""),
                "deeplink": meta.get("deeplink", ""),
                "score": round(1.0 - distances[0], 4),
            })
            print(
                f"[WARN] All results below threshold ({min_score}). "
                f"Returning top-1 with score {output[0]['score']:.4f}.",
                file=sys.stderr,
            )

        return output


# ============================================================================
# 文章预处理模块
# ============================================================================

def extract_query_from_article(candidate_path: Path) -> str:
    """
    从待审查文章中提取全文内容作为检索查询。

    预处理策略：
    - 去除纯格式标记（分隔线、HTML注释、图片引用）
    - 保留所有文本内容（标题、段落、列表项）
    - 截取前 2000 字符（适配 embedding 模型窗口）
    """
    try:
        content = candidate_path.read_text(encoding="utf-8")
    except Exception:
        return candidate_path.stem.replace("-", " ").replace("_", " ")

    if not content.strip():
        return candidate_path.stem.replace("-", " ").replace("_", " ")

    cleaned = _clean_article_for_search(content)

    MAX_QUERY_CHARS = 2000
    if len(cleaned) > MAX_QUERY_CHARS:
        cleaned = cleaned[:MAX_QUERY_CHARS]

    return cleaned


def _clean_article_for_search(content: str) -> str:
    """清理文章格式噪音，保留核心语义文本。"""
    lines = content.split("\n")
    cleaned_lines = []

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
            cleaned_lines.append(stripped)

    return " ".join(cleaned_lines)


# ============================================================================
# Ground Truth 构建
# ============================================================================

def build_ground_truth(search_results: List[Dict]) -> str:
    """将检索结果拼接为结构化 Ground Truth 文档。"""
    sections = []

    for i, item in enumerate(search_results, 1):
        question = item.get("question", f"SOP Section {i}")
        answer = item.get("answer", "")
        category = item.get("category", "Unknown")
        score = item.get("score", 0)

        header = f"## {question}\n"
        meta = f"<!-- Source: KB ID={item.get('id', 'N/A')}, Category={category}, Similarity={score:.4f} -->\n"
        section = f"{header}{meta}\n{answer}"
        sections.append(section)

    doc_header = (
        "# Ground Truth (Auto-retrieved from CS SOP Knowledge Base)\n\n"
        f"_Retrieved {len(search_results)} relevant SOP section(s)_\n\n---\n\n"
    )

    return doc_header + "\n\n---\n\n".join(sections)


# ============================================================================
# 集成审查流程
# ============================================================================

def run_integrated_review(
    candidate_text: str,
    ground_truth_text: str,
) -> Dict[str, Any]:
    """
    直接调用 reviewer 模块执行审查（无 subprocess）。

    通过动态 import 确保与 reviewer.py 相同的执行环境。
    """
    # 确保 scripts/ 在 Python path 中
    scripts_dir = str(SCRIPT_DIR)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    from schema_extractor import SchemaExtractor
    from diff_engine import DiffEngine
    from issue_classifier import IssueClassifier
    from score_calculator import ScoreCalculator

    # 执行审查流水线
    extractor = SchemaExtractor()
    diff_engine = DiffEngine()
    classifier = IssueClassifier()
    score_calculator = ScoreCalculator()

    # Step 1: Schema 抽取
    print("[REVIEW] Extracting schemas...", file=sys.stderr)
    candidate_schema = extractor.extract(candidate_text)
    ground_truth_schema = extractor.extract(ground_truth_text)

    # Step 2: 差异对比
    print("[REVIEW] Comparing schemas...", file=sys.stderr)
    diffs = diff_engine.compare_schemas(candidate_schema, ground_truth_schema)

    # Step 3: 问题分类
    print("[REVIEW] Classifying issues...", file=sys.stderr)
    diff_dicts = [
        {
            "field_name": d.field_name,
            "match_level": d.match_level.value,
            "match_type": d.match_type,
            "candidate_value": d.candidate_value,
            "ground_truth_value": d.ground_truth_value,
            "confidence": d.confidence,
        }
        for d in diffs
    ]
    issues = classifier.classify_all(diff_dicts)

    # Step 4: 评分
    print("[REVIEW] Calculating score...", file=sys.stderr)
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
                "rule_id": i.rule_id,
            }
            for i in issues
        ]
    }
    score_result = score_calculator.calculate_final_result(issues_data)

    # 构建完整结果
    result = {
        "candidate_schema": candidate_schema,
        "ground_truth_schema": ground_truth_schema,
        "diff_summary": diff_engine.get_summary(),
        "issue_summary": classifier.get_summary(),
        "score": score_result,
        "issues": issues_data["issues"],
    }

    # 生成报告
    score = result["score"]
    report = {
        "summary": {
            "score": score["score"],
            "risk_level": score["risk_level"],
            "risk_level_emoji": score["risk_level_emoji"],
            "recommendation": score["recommendation"],
            "total_issues": result["issue_summary"]["total"],
        },
        "issue_breakdown": score["issue_summary"],
        "score_breakdown": score["score_breakdown"],
        "critical_issues": score["critical_issues"],
        "issues": result["issues"],
    }

    return report


# ============================================================================
# 主入口
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Help Center Reviewer V3 - 集成知识库检索的一体化审查工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 自动全文匹配检索 SOP 并审查
  python review_with_search.py --candidate article.md -o report.json

  # 手动指定检索关键词
  python review_with_search.py --candidate article.md --query "reset password" -o report.json

  # 调整检索参数
  python review_with_search.py --candidate article.md --top-k 5 --min-score 0.4 -o report.json

  # 保存中间产物
  python review_with_search.py --candidate article.md --save-gt gt_output.md -o report.json

  # 仅检索（验证匹配效果）
  python review_with_search.py --candidate article.md --dry-run

  # 指定知识库路径
  python review_with_search.py --candidate article.md --kb-data-dir /path/to/kb/data -o report.json
        """,
    )

    # 输入选项
    parser.add_argument("--candidate", "-c", required=True, help="待审查的 Help Center 文章路径")
    parser.add_argument("--query", "-q", help="SOP 检索关键词（默认使用文章全文进行语义匹配）")

    # 检索选项
    parser.add_argument("--top-k", type=int, default=5, help="检索返回的 SOP 数量（默认: 5）")
    parser.add_argument("--min-score", type=float, default=0.3, help="最低相似度阈值（默认: 0.3）")
    parser.add_argument("--kb-data-dir", type=Path, help="知识库数据目录（默认自动探测）")

    # 输出选项
    parser.add_argument("-o", "--output", help="审查报告输出路径（JSON）")
    parser.add_argument("--save-gt", help="保存生成的 Ground Truth 文件")
    parser.add_argument("--output-schema", help="同时输出 Schema 文件")

    # 调试选项
    parser.add_argument("--dry-run", action="store_true", help="仅执行检索，不运行审查")
    parser.add_argument("--verbose", "-v", action="store_true", help="输出详细调试信息")

    args = parser.parse_args()

    # 验证输入文件
    candidate_path = Path(args.candidate)
    if not candidate_path.exists():
        print(f"[ERROR] Candidate file not found: {candidate_path}", file=sys.stderr)
        sys.exit(1)

    # ===== Step 1: 初始化知识库检索引擎 =====
    try:
        data_dir = _resolve_kb_data_dir(args.kb_data_dir)
        print(f"[INFO] Knowledge base data: {data_dir}", file=sys.stderr)
        search_engine = SOPSearchEngine(data_dir)
    except FileNotFoundError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)

    # ===== Step 2: 确定检索内容 =====
    if args.query:
        query = args.query
    else:
        query = extract_query_from_article(candidate_path)

    display_query = query[:100] + "..." if len(query) > 100 else query
    print(f"[INFO] Search mode: {'manual query' if args.query else 'full-text matching'}", file=sys.stderr)
    print(f"[INFO] Query preview ({len(query)} chars): \"{display_query}\"", file=sys.stderr)

    # ===== Step 3: 检索知识库 =====
    try:
        results = search_engine.search(query, top_k=args.top_k, min_score=args.min_score)
    except Exception as e:
        print(f"[ERROR] Search failed: {e}", file=sys.stderr)
        sys.exit(1)

    if not results:
        print("[ERROR] No relevant SOP found in knowledge base.", file=sys.stderr)
        print("[HINT] Try a different --query or lower --min-score.", file=sys.stderr)
        sys.exit(1)

    print(f"[INFO] Found {len(results)} relevant SOP(s):", file=sys.stderr)
    for r in results:
        print(f"  - [{r['score']:.4f}] {r.get('question', 'N/A')}", file=sys.stderr)

    # ===== Step 4: 构建 Ground Truth =====
    gt_content = build_ground_truth(results)

    if args.verbose:
        print(f"\n[DEBUG] Ground Truth ({len(gt_content)} chars):", file=sys.stderr)
        preview = gt_content[:500] + "..." if len(gt_content) > 500 else gt_content
        print(preview, file=sys.stderr)

    if args.save_gt:
        Path(args.save_gt).write_text(gt_content, encoding="utf-8")
        print(f"[INFO] Ground Truth saved to: {args.save_gt}", file=sys.stderr)

    # Dry run 模式
    if args.dry_run:
        print("\n[DRY-RUN] Search results (JSON):")
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return

    # ===== Step 5: 执行审查 =====
    candidate_text = candidate_path.read_text(encoding="utf-8")

    try:
        report = run_integrated_review(candidate_text, gt_content)
    except Exception as e:
        print(f"[ERROR] Review failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)

    # 注入知识库检索元信息
    report["_knowledge_base_metadata"] = {
        "search_mode": "manual_query" if args.query else "full_text_matching",
        "search_query_length": len(query),
        "results_count": len(results),
        "top_score": results[0]["score"] if results else 0,
        "sources": [
            {
                "id": r.get("id"),
                "question": r.get("question"),
                "category": r.get("category"),
                "score": r.get("score"),
            }
            for r in results
        ],
    }

    # ===== Step 6: 输出 =====
    output_json = json.dumps(report, ensure_ascii=False, indent=2)

    if args.output:
        Path(args.output).write_text(output_json, encoding="utf-8")
        print(f"\n[INFO] Report saved to: {args.output}", file=sys.stderr)
    else:
        print(output_json)

    # 打印摘要
    print("\n" + "=" * 50, file=sys.stderr)
    print("REVIEW SUMMARY", file=sys.stderr)
    print("=" * 50, file=sys.stderr)
    summary = report["summary"]
    print(f"Score: {summary['score']}", file=sys.stderr)
    print(f"Risk Level: {summary['risk_level_emoji']} {summary['risk_level']}", file=sys.stderr)
    print(f"Recommendation: {summary['recommendation']}", file=sys.stderr)
    print(f"Total Issues: {summary['total_issues']}", file=sys.stderr)

    issue_breakdown = report.get("issue_breakdown", {}).get("by_type", {})
    if issue_breakdown:
        print("\nIssue Breakdown:", file=sys.stderr)
        for issue_type, count in issue_breakdown.items():
            print(f"  - {issue_type}: {count}", file=sys.stderr)


if __name__ == "__main__":
    main()
