// === DOM Elements ===
const textForm = document.querySelector("#textForm");
const textInput = document.querySelector("#textInput");
const textSubmitBtn = document.querySelector("#textSubmitBtn");
const clearTextBtn = document.querySelector("#clearTextBtn");
const charCount = document.querySelector("#charCount");
const uploadForm = document.querySelector("#uploadForm");
const fileInput = document.querySelector("#fileInput");
const fileName = document.querySelector("#fileName");
const fileSubmitBtn = document.querySelector("#fileSubmitBtn");
const health = document.querySelector("#health");
const statusText = document.querySelector("#statusText");
const progressBar = document.querySelector("#progressBar");
const errorBox = document.querySelector("#errorBox");
const scoreValue = document.querySelector("#scoreValue");
const riskValue = document.querySelector("#riskValue");
const recommendation = document.querySelector("#recommendation");
const downloadLark = document.querySelector("#downloadLark");
const downloadJson = document.querySelector("#downloadJson");
const tabBtns = document.querySelectorAll(".tab-btn");
const issueDetailsSection = document.querySelector("#issueDetailsSection");
const issueDetailsContent = document.querySelector("#issueDetailsContent");
const sopLinksSection = document.querySelector("#sopLinksSection");
const sopLinksContent = document.querySelector("#sopLinksContent");
const aiRevisedSection = document.querySelector("#aiRevisedSection");
const aiRevisedContent = document.querySelector("#aiRevisedContent");
const copyRevisedBtn = document.querySelector("#copyRevisedBtn");

let pollTimer = null;
let lastAiRevised = "";

// === Tab Switching ===
tabBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    tabBtns.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const tab = btn.dataset.tab;
    if (tab === "text") {
      textForm.style.display = "";
      uploadForm.style.display = "none";
    } else {
      textForm.style.display = "none";
      uploadForm.style.display = "";
    }
  });
});

// === Text Input ===
textInput.addEventListener("input", () => {
  charCount.textContent = `${textInput.value.length} characters`;
});
textInput.addEventListener("paste", () => {
  setTimeout(() => { charCount.textContent = `${textInput.value.length} characters`; }, 0);
});
clearTextBtn.addEventListener("click", () => {
  textInput.value = "";
  charCount.textContent = "0 characters";
});

// === Copy AI Revised ===
copyRevisedBtn.addEventListener("click", () => {
  if (lastAiRevised) {
    navigator.clipboard.writeText(lastAiRevised).then(() => {
      copyRevisedBtn.textContent = "\u2705 Copied!";
      setTimeout(() => { copyRevisedBtn.textContent = "\uD83D\uDCCB Copy Article"; }, 2000);
    });
  }
});

// === Text Form Submit ===
textForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = textInput.value.trim();
  if (!text) { showError("Please paste or type some text first."); return; }
  resetResult();
  textSubmitBtn.disabled = true;
  statusText.textContent = "Submitting text for review...";
  progressBar.style.width = "16%";
  const blob = new Blob([text], { type: "text/plain" });
  const payload = new FormData();
  payload.append("file", blob, "pasted_article.txt");
  try {
    const response = await fetch("/api/reviews", { method: "POST", body: payload });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Submission failed");
    pollReview(data.job_id);
  } catch (error) {
    showError(error.message);
    textSubmitBtn.disabled = false;
  }
});

// === File Input ===
fileInput.addEventListener("change", () => {
  fileName.textContent = fileInput.files[0]?.name || "Supports .md and .txt files (max 2 MB)";
});
uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = fileInput.files[0];
  if (!file) return;
  resetResult();
  fileSubmitBtn.disabled = true;
  statusText.textContent = "Uploading article...";
  progressBar.style.width = "16%";
  const payload = new FormData();
  payload.append("file", file);
  try {
    const response = await fetch("/api/reviews", { method: "POST", body: payload });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Upload failed");
    pollReview(data.job_id);
  } catch (error) {
    showError(error.message);
    fileSubmitBtn.disabled = false;
  }
});

// === Health Check ===
async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    if (!response.ok) throw new Error("Service unavailable");
    const data = await response.json().catch(() => ({}));
    let text = "\u2705 Service ready";
    if (data && data.llm && data.llm.provider) {
      const provider = String(data.llm.provider);
      const model = data.llm.model ? ` (${String(data.llm.model)})` : "";
      if (provider === "openai" || provider === "mock") {
        const tag = provider === "openai" ? "\u2728 LLM" : "\u2699 LOCAL";
        text += ` \u00B7 ${tag}${model}`;
      } else {
        text += ` \u00B7 ${provider.toUpperCase()}${model}`;
      }
    }
    health.textContent = text;
  } catch {
    health.textContent = "\u274C Service offline";
  }
}

// === Polling ===
function pollReview(jobId) {
  clearInterval(pollTimer);
  pollTimer = setInterval(async () => {
    try {
      const response = await fetch(`/api/reviews/${jobId}`);
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Review status failed");
      renderJob(jobId, data);
      if (data.status === "completed") {
        clearInterval(pollTimer);
        textSubmitBtn.disabled = false;
        fileSubmitBtn.disabled = false;
        loadFullReport(jobId);
      } else if (data.status === "failed") {
        clearInterval(pollTimer);
        textSubmitBtn.disabled = false;
        fileSubmitBtn.disabled = false;
      }
    } catch (error) {
      clearInterval(pollTimer);
      textSubmitBtn.disabled = false;
      fileSubmitBtn.disabled = false;
      showError(error.message);
    }
  }, 1400);
}

// === Load Full Report (after completion) ===
async function loadFullReport(jobId) {
  try {
    if (jobId) window._currentJobId = jobId;
    const useJobId = jobId || window._currentJobId;
    if (!useJobId) return;
    const response = await fetch(`/api/reviews/${useJobId}/full`);
    if (!response.ok) return;
    const data = await response.json();
    renderIssueDetails(data.issues || []);
    renderSopLinks(data.sop_sources || []);
    renderAiRevised(data.ai_revised_article || "");
  } catch (e) {
    console.error("Failed to load full report:", e);
  }
}

// === Render Issue Details ===
function renderIssueDetails(issues) {
  if (!issues.length) {
    issueDetailsSection.hidden = true;
    return;
  }
  issueDetailsSection.hidden = false;

  const issueTypeLabels = {
    factual_error: "\uD83D\uDD34 FACTUAL ERROR",
    missing_info: "\uD83D\uDFE0 MISSING INFO",
    redundant_info: "\u26AA REDUNDANT INFO",
    expression_diff: "\uD83D\uDFE1 EXPRESSION DIFF",
    usability_issue: "\uD83D\uDFE3 USABILITY ISSUE",
    usability_missing: "\uD83D\uDFE3 USABILITY MISSING",
    brand_deviation: "\uD83D\uDFE1 BRAND DEVIATION",
    brand_violation: "\uD83D\uDD34 BRAND VIOLATION",
    format_error: "\u26AA FORMAT ERROR",
  };

  const issueTypeColors = {
    factual_error: "#dc2626",
    missing_info: "#ea580c",
    brand_violation: "#dc2626",
    brand_deviation: "#ca8a04",
    usability_issue: "#7c3aed",
    usability_missing: "#7c3aed",
    expression_diff: "#ca8a04",
    redundant_info: "#6b7280",
    format_error: "#6b7280",
  };

  // 小工具：优先使用 llm_refined 的字段，否则回退到原字段
  function pick(obj, keys, fallback) {
    for (const k of keys) {
      const v = obj && obj[k];
      if (v !== undefined && v !== null && (typeof v !== "string" || v.trim() !== "")) return v;
    }
    return fallback;
  }

  function renderEvidence(ev) {
    if (!Array.isArray(ev) || !ev.length) return "";
    const bullets = ev
      .map((e) => `<li>${escapeHtml(String(e))}</li>`)
      .join("");
    return `
      <div class="ic-evidence">
        <span class="ic-evidence-label">\uD83D\uDCD6 EVIDENCE</span>
        <ul class="ic-evidence-list">${bullets}</ul>
      </div>`;
  }

  function renderEvidenceSnippet(snippet) {
    if (!snippet || typeof snippet !== "string" || !snippet.trim()) return "";
    return `
      <div class="ic-evidence-snippet">
        <span class="ic-es-label">\uD83D\uDCDC RAW TEXT SNIPPET</span>
        <div class="ic-es-body">
          <pre class="ic-es-pre">${escapeHtml(snippet.trim())}</pre>
        </div>
      </div>`;
  }

  function renderHumanReview(idx, issue) {
    const hr = issue.human_review && typeof issue.human_review === "object" ? issue.human_review : null;
    const decision = hr ? hr.decision : null;
    const note = hr ? hr.note || "" : "";

    const statusBadge = decision === "approved"
      ? `<span class="ic-review-badge ic-review-approved">\u2705 REVIEWED: APPROVED</span>`
      : decision === "rejected"
        ? `<span class="ic-review-badge ic-review-rejected">\u274C REVIEWED: REJECTED (no deduct)</span>`
        : decision === "needs_clarification"
          ? `<span class="ic-review-badge ic-review-clarify">\u2753 REVIEWED: NEEDS CLARIFICATION</span>`
          : "";

    const noteHtml = note
      ? `<div class="ic-review-note">\uD83D\uDCDD ${escapeHtml(note)}</div>`
      : "";

    const disabledBy = decision ? "ic-review-disabled" : "";

    return `
      <div class="ic-review ${disabledBy}" data-idx="${idx}">
        <div class="ic-review-header">
          <span class="ic-review-label">\uD83D\uDC64 HUMAN REVIEW</span>
          ${statusBadge}
        </div>
        ${noteHtml}
        <div class="ic-review-actions">
          <button type="button" class="ic-review-btn ic-review-btn-approve" data-action="approved" data-idx="${idx}">\u2705 Approve</button>
          <button type="button" class="ic-review-btn ic-review-btn-reject" data-action="rejected" data-idx="${idx}">\u274C Reject (remove ded.)</button>
          <button type="button" class="ic-review-btn ic-review-btn-clarify" data-action="needs_clarification" data-idx="${idx}">\u2753 Needs Clarification</button>
        </div>
      </div>`;
  }

  let html = "";
  issues.forEach((issue, idx) => {
    const typeLabel = issueTypeLabels[issue.issue_type] || issue.issue_type.toUpperCase();
    const color = issueTypeColors[issue.issue_type] || "#6b7280";
    const field = issue.field_name || "unknown";
    const deduction = issue.deduction || 0;

    // LLM 精炼信息（若存在）
    const refined = (issue.llm_refined && typeof issue.llm_refined === "object") ? issue.llm_refined : null;
    const refinedSource = refined ? refined.refiner_source : null; // "llm" / "local_template"
    const aiBadge = refinedSource === "llm"
      ? `<span class="ic-badge ic-badge-ai">\u2728 AI REFINED</span>`
      : refinedSource === "local_template"
        ? `<span class="ic-badge ic-badge-local">\u2699 LOCAL</span>`
        : "";

    const problemSummary = pick(refined, ["problem_summary"], issue.description || "");
    const whyItMatters = pick(refined, ["why_it_matters"], "");
    const fixSuggestion = pick(refined, ["suggested_fix"], "");
    const exampleRewrite = pick(refined, ["example_rewrite"], "");

    // 候选/基准文本：优先使用清洗后的
    const candClean = pick(refined, ["cleaned_candidate"], "");
    const gtClean = pick(refined, ["cleaned_ground_truth"], "");
    const candDisplay = candClean ? formatValue(candClean) : formatValue(issue.candidate_value);
    const gtDisplay = gtClean ? formatValue(gtClean) : formatValue(issue.ground_truth_value);

    const evidence = (refined && Array.isArray(refined.evidence_sources))
      ? refined.evidence_sources.filter((x) => x && String(x).trim())
      : [];
    const evidenceSnippet = issue.evidence_snippet || "";

    html += `
      <div class="issue-card-v2" style="--issue-color: ${color}">
        <div class="ic-header">
          <span class="ic-type">${typeLabel}</span>
          <span class="ic-field">field: <code>${escapeHtml(field)}</code></span>
          ${aiBadge}
          <span class="ic-deduction">\u2212${deduction}</span>
        </div>
        <div class="ic-desc">
          <div class="ic-summary">\uD83D\uDCCB ${escapeHtml(problemSummary)}</div>
          ${whyItMatters ? `<div class="ic-why">${escapeHtml(whyItMatters)}</div>` : ""}
        </div>
        <div class="ic-comparison">
          <div class="ic-col ic-col-candidate">
            <div class="ic-col-label">CANDIDATE ARTICLE</div>
            <div class="ic-col-value">${candDisplay || '<span class="ic-empty">\u2014 (empty / not found)</span>'}</div>
          </div>
          <div class="ic-col ic-col-gt">
            <div class="ic-col-label">SOP / GROUND TRUTH</div>
            <div class="ic-col-value">${gtDisplay || '<span class="ic-empty">\u2014 (empty / not found)</span>'}</div>
          </div>
        </div>
        ${renderEvidenceSnippet(evidenceSnippet)}
        ${exampleRewrite ? `
          <div class="ic-example">
            <div class="ic-example-label">\uD83D\uDCDD EXAMPLE REWRITE</div>
            <div class="ic-example-body">
              <pre class="ic-example-pre" data-idx="${idx}">${escapeHtml(String(exampleRewrite))}</pre>
              <button class="ic-copy-btn" type="button" data-copy="${idx}">Copy</button>
            </div>
          </div>` : ""}
        ${renderEvidence(evidence)}
        ${fixSuggestion ? `
          <div class="ic-fix">
            <span class="ic-fix-icon">\uD83D\uDEE0</span>
            <span class="ic-fix-label">HOW TO FIX IT</span>
            <span class="ic-fix-text">${escapeHtml(fixSuggestion)}</span>
          </div>` : ""}
        ${renderHumanReview(idx, issue)}
      </div>`;
  });

  issueDetailsContent.innerHTML = html;

  // 绑定复制按钮
  issueDetailsContent.querySelectorAll(".ic-copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const idx = btn.getAttribute("data-copy");
      const pre = issueDetailsContent.querySelector(`.ic-example-pre[data-idx="${idx}"]`);
      if (!pre) return;
      try {
        await navigator.clipboard.writeText(pre.innerText);
        const original = btn.textContent;
        btn.textContent = "\u2705 Copied";
        setTimeout(() => (btn.textContent = original), 1400);
      } catch (e) {
        // fallback
        const range = document.createRange();
        range.selectNodeContents(pre);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        document.execCommand("copy");
        sel.removeAllRanges();
      }
    });
  });

  // 绑定人工 review 按钮
  issueDetailsContent.querySelectorAll(".ic-review-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const idx = btn.getAttribute("data-idx");
      const action = btn.getAttribute("data-action");
      if (!window._currentJobId) {
        alert("No active review. Please upload and process a file first.");
        return;
      }
      if (btn.disabled) return;
      btn.disabled = true;
      const orig = btn.textContent;
      btn.textContent = "\u23F3 Submitting...";
      let note = "";
      if (action !== "approved") {
        note = window.prompt("Review note (optional, max 500 chars):") || "";
      }
      try {
        const resp = await fetch(`/api/reviews/${window._currentJobId}/issues/${idx}/decision`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ decision: action, note: note }),
        });
        const data = await resp.json();
        if (!resp.ok || !data.ok) {
          throw new Error(data.detail || "Request failed");
        }
        alert(`Decision saved: ${action}. Score re-calculated.`);
        await loadFullReport();
      } catch (err) {
        alert(`Failed to submit decision: ${err.message}`);
        btn.disabled = false;
        btn.textContent = orig;
      }
    });
  });
}

// === Render SOP Links ===
function renderSopLinks(sources) {
  if (!sources.length) {
    sopLinksSection.hidden = true;
    return;
  }
  sopLinksSection.hidden = false;

  let html = '<div class="sop-list">';
  sources.forEach((src, idx) => {
    const question = escapeHtml(src.question || src.id || "Matched SOP");
    const category = escapeHtml(src.category || "");
    const score = src.score ? `${(src.score * 100).toFixed(1)}%` : "N/A";
    const deeplink = src.deeplink || src.sop_url || "";
    const linkHtml = deeplink
      ? `<a href="${escapeHtml(deeplink)}" target="_blank" rel="noopener" class="sop-link-url">\uD83D\uDD17 Open SOP Document</a>`
      : '<span class="sop-no-link">No link available</span>';

    html += `
      <div class="sop-item">
        <div class="sop-item-header">
          <span class="sop-rank">#${idx + 1}</span>
          <span class="sop-score-badge">Match: ${score}</span>
        </div>
        <div class="sop-question">${question}</div>
        ${category ? `<div class="sop-category">\uD83D\uDCC1 ${category}</div>` : ""}
        <div class="sop-link">${linkHtml}</div>
      </div>`;
  });
  html += "</div>";
  sopLinksContent.innerHTML = html;
}

// === Render AI Revised Article ===
function renderAiRevised(text) {
  if (!text) {
    aiRevisedSection.hidden = true;
    return;
  }
  aiRevisedSection.hidden = false;
  lastAiRevised = text;

  // Simple markdown-ish rendering
  const lines = text.split("\n");
  let html = "";
  for (const line of lines) {
    if (line.startsWith("### ")) {
      html += `<h5 class="rev-h3">${escapeHtml(line.slice(4))}</h5>`;
    } else if (line.startsWith("## ")) {
      html += `<h4 class="rev-h2">${escapeHtml(line.slice(3))}</h4>`;
    } else if (line.startsWith("# ")) {
      html += `<h3 class="rev-h1">${escapeHtml(line.slice(2))}</h3>`;
    } else if (line.startsWith("> ")) {
      html += `<blockquote class="rev-quote">${escapeHtml(line.slice(2))}</blockquote>`;
    } else if (line.startsWith("---")) {
      html += `<hr class="rev-hr">`;
    } else if (line.match(/^\d+\.\s/)) {
      html += `<p class="rev-li">${renderInline(line)}</p>`;
    } else if (line.startsWith("- ") || line.startsWith("* ")) {
      html += `<p class="rev-li">\u2022 ${renderInline(line.slice(2))}</p>`;
    } else if (line.trim().startsWith("\u2022")) {
      html += `<p class="rev-li">${renderInline(line.trim())}</p>`;
    } else if (line.trim() === "") {
      html += `<br>`;
    } else {
      html += `<p class="rev-p">${renderInline(line)}</p>`;
    }
  }
  aiRevisedContent.innerHTML = html;
}

// === Render Helpers ===
function renderInline(text) {
  return escapeHtml(text)
    .replace(/\*\*\[([^\]]+)\]\*\*/g, '<strong class="tag">[$1]</strong>')
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, '<code>$1</code>');
}

function renderJob(jobId, job) {
  statusText.textContent = statusLabel(job.status);
  progressBar.style.width = progressFor(job.status);
  if (job.status === "failed") { showError(job.error || "Review failed"); return; }
  errorBox.hidden = true;
  if (job.summary) {
    scoreValue.textContent = job.summary.score ?? "--";
    riskValue.textContent = `${job.summary.risk_level_emoji || ""} ${job.summary.risk_level || ""}`.trim();
    recommendation.textContent = job.summary.recommendation || "";
  }
  if (job.status === "completed") {
    enableDownload(downloadLark, `/api/reviews/${jobId}/report.lark.md`);
    enableDownload(downloadJson, `/api/reviews/${jobId}/report.json`);
  }
}

function resetResult() {
  errorBox.hidden = true;
  scoreValue.textContent = "--";
  riskValue.textContent = "Running";
  recommendation.textContent = "Analysis in progress.";
  disableDownload(downloadLark);
  disableDownload(downloadJson);
  issueDetailsSection.hidden = true;
  sopLinksSection.hidden = true;
  aiRevisedSection.hidden = true;
  issueDetailsContent.innerHTML = "";
  sopLinksContent.innerHTML = "";
  aiRevisedContent.innerHTML = "";
}

function showError(message) {
  statusText.textContent = "Review failed.";
  progressBar.style.width = "100%";
  errorBox.textContent = message;
  errorBox.hidden = false;
}

function enableDownload(anchor, href) { anchor.href = href; anchor.classList.remove("disabled"); }
function disableDownload(anchor) { anchor.href = "#"; anchor.classList.add("disabled"); }

function statusLabel(status) {
  return { queued: "Queued for analysis.", running: "Analyzing article and matching SOP.", completed: "Review completed.", failed: "Review failed." }[status] || status;
}
function progressFor(status) {
  return { queued: "28%", running: "68%", completed: "100%", failed: "100%" }[status] || "8%";
}

function formatValue(val) {
  if (val == null || val === "") return "";
  // Normalize to string
  let text = "";
  if (Array.isArray(val)) {
    // For arrays, format each item as a separate line/bullet
    const items = val.filter(v => v != null && v !== "");
    if (items.length === 0) return "";
    if (items.length === 1) {
      text = String(items[0]);
    } else {
      // Multiple items: render as formatted list
      return items.map(item => {
        const cleaned = cleanFieldText(String(item));
        return `<div class="ic-list-item">${cleaned}</div>`;
      }).join("");
    }
  } else if (typeof val === "object") {
    // For objects (e.g., usability_navigation_clarity), format key-value pairs
    const entries = Object.entries(val).filter(([k, v]) => v != null && v !== "");
    if (entries.length === 0) return "";
    return entries.map(([k, v]) => {
      const cleaned = cleanFieldText(String(v));
      return `<div class="ic-kv-item"><span class="ic-kv-key">${escapeHtml(k)}:</span> ${cleaned}</div>`;
    }).join("");
  } else {
    text = String(val);
  }
  return cleanFieldText(text);
}

/**
 * Clean and format a raw field text value for display:
 * - Remove raw URLs/document links (keep just the display text or domain)
 * - Convert \n to proper line breaks
 * - Strip markdown artifacts (**, ##, etc.)
 * - Trim excessive whitespace
 */
function cleanFieldText(raw) {
  let text = raw;

  // 1. Replace markdown links [text](url) with just the text
  text = text.replace(/\[([^\]]*)\]\([^)]*\)/g, '$1');

  // 2. Replace raw URLs (https://...) with shortened domain or remove
  text = text.replace(/https?:\/\/[^\s,;)}\]]+/g, (url) => {
    try {
      const domain = new URL(url).hostname.replace(/^www\./, '');
      return `[${domain}]`;
    } catch {
      return '[link]';
    }
  });

  // 3. Strip markdown bold/italic markers
  text = text.replace(/\*{1,3}([^*]+)\*{1,3}/g, '$1');
  text = text.replace(/_{1,3}([^_]+)_{1,3}/g, '$1');

  // 4. Strip markdown heading markers
  text = text.replace(/^#{1,6}\s+/gm, '');

  // 5. Remove HTML comment blocks <!-- ... -->
  text = text.replace(/<!--[\s\S]*?-->/g, '');

  // 6. Clean up raw newlines: convert to <br> for display
  // First collapse multiple blank lines
  text = text.replace(/\n{3,}/g, '\n\n');
  // Convert \n to <br> after escaping
  text = escapeHtml(text.trim());
  text = text.replace(/\n/g, '<br>');

  // 7. Collapse excessive <br> sequences
  text = text.replace(/(<br>){3,}/g, '<br><br>');

  // 8. Format numbered items nicely
  text = text.replace(/(\d+)\.\s/g, '<span class="ic-step-num">$1.</span> ');

  return text;
}

function escapeHtml(str) {
  return String(str).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

checkHealth();
