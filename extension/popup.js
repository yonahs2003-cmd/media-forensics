/**
 * Media Forensics Extension — Popup Logic.
 *
 * Reads analysis state from chrome.storage.local and renders the
 * appropriate view (idle / loading / result / error).
 */

const DEFAULT_API_BASE = "http://localhost:8000";

// ---------------------------------------------------------------------------
// DOM references
// ---------------------------------------------------------------------------
const stateIdle = document.getElementById("state-idle");
const stateLoading = document.getElementById("state-loading");
const stateResult = document.getElementById("state-result");
const stateError = document.getElementById("state-error");
const mainContent = document.getElementById("main-content");

const settingsToggle = document.getElementById("settings-toggle");
const settingsPanel = document.getElementById("settings-panel");
const apiBaseInput = document.getElementById("api-base-input");
const saveSettingsBtn = document.getElementById("save-settings");
const cancelSettingsBtn = document.getElementById("cancel-settings");

const loadingUrl = document.getElementById("loading-url");
const verdictBanner = document.getElementById("verdict-banner");
const aiLikelihood = document.getElementById("ai-likelihood");
const confidence = document.getElementById("confidence");
const summaryText = document.getElementById("summary-text");
const evidenceStats = document.getElementById("evidence-stats");
const viewReportLink = document.getElementById("view-report");
const downloadReportLink = document.getElementById("download-report");
const openAppLink = document.getElementById("open-app");
const errorMsg = document.getElementById("error-msg");
const retryBtn = document.getElementById("retry-btn");

// ---------------------------------------------------------------------------
// State management
// ---------------------------------------------------------------------------
function hideAll() {
  stateIdle.style.display = "none";
  stateLoading.style.display = "none";
  stateResult.style.display = "none";
  stateError.style.display = "none";
}

function showState(state) {
  hideAll();
  if (state === "idle") stateIdle.style.display = "";
  else if (state === "loading") stateLoading.style.display = "";
  else if (state === "done") stateResult.style.display = "";
  else if (state === "error") stateError.style.display = "";
}

// ---------------------------------------------------------------------------
// Verdict styling
// ---------------------------------------------------------------------------
const VERDICT_CONFIG = {
  likely_ai_generated: { label: "LIKELY AI-GENERATED", cls: "verdict-ai", icon: "🤖" },
  likely_authentic:    { label: "LIKELY AUTHENTIC", cls: "verdict-real", icon: "✅" },
  likely_edited:       { label: "LIKELY EDITED", cls: "verdict-edited", icon: "✏️" },
  inconclusive:        { label: "INCONCLUSIVE", cls: "verdict-inconclusive", icon: "❓" },
};

// ---------------------------------------------------------------------------
// Render result
// ---------------------------------------------------------------------------
function renderResult(result, apiBase) {
  if (!result) return;

  // Verdict banner
  const vc = VERDICT_CONFIG[result.verdict] || VERDICT_CONFIG.inconclusive;
  verdictBanner.className = `verdict-banner ${vc.cls}`;
  verdictBanner.textContent = `${vc.icon}  ${vc.label}`;

  // Gauge values
  const aiVal = Math.round(result.ai_likelihood ?? 50);
  const confVal = Math.round(result.confidence ?? 0);
  aiLikelihood.innerHTML = `${aiVal}<span class="gauge-unit">%</span>`;
  confidence.innerHTML = `${confVal}<span class="gauge-unit">%</span>`;

  // Color the gauge values
  if (aiVal >= 65) {
    aiLikelihood.style.color = "var(--red)";
  } else if (aiVal <= 35) {
    aiLikelihood.style.color = "var(--teal)";
  } else {
    aiLikelihood.style.color = "var(--amber)";
  }

  // Summary
  summaryText.textContent = result.summary || "No summary available.";

  // Evidence stats
  const evidence = result.evidence || [];
  const toward_ai = evidence.filter((e) => e.direction === "toward_ai").length;
  const toward_real = evidence.filter((e) => e.direction === "toward_real").length;
  const neutral = evidence.filter((e) => e.direction === "neutral").length;
  const highSev = evidence.filter((e) => e.severity === "high").length;
  const detectors = new Set(evidence.map((e) => e.detector)).size;

  evidenceStats.innerHTML = `
    <span class="stat-chip"><span class="stat-val">${evidence.length}</span> findings</span>
    <span class="stat-chip"><span class="stat-val">${detectors}</span> detectors</span>
    <span class="stat-chip" style="color:var(--red)"><span class="stat-val">${toward_ai}</span> → AI</span>
    <span class="stat-chip" style="color:var(--teal)"><span class="stat-val">${toward_real}</span> → real</span>
    ${highSev > 0 ? `<span class="stat-chip" style="color:var(--red)"><span class="stat-val">${highSev}</span> high severity</span>` : ""}
  `;

  // Action links
  const caseId = result.case_id || "";
  const base = apiBase || DEFAULT_API_BASE;
  viewReportLink.href = `${base}/cases/${encodeURIComponent(caseId)}/report`;
  downloadReportLink.href = `${base}/cases/${encodeURIComponent(caseId)}/report`;
  openAppLink.href = base;
}

// ---------------------------------------------------------------------------
// Load state from storage
// ---------------------------------------------------------------------------
async function loadState() {
  const data = await chrome.storage.local.get([
    "analysisState",
    "analysisResult",
    "analysisError",
    "analysisImageUrl",
    "apiBase",
  ]);

  const state = data.analysisState || "idle";
  showState(state);

  if (state === "loading") {
    const url = data.analysisImageUrl || "";
    loadingUrl.textContent = url.length > 80 ? url.slice(0, 80) + "…" : url;
  } else if (state === "done") {
    renderResult(data.analysisResult, data.apiBase || DEFAULT_API_BASE);
  } else if (state === "error") {
    errorMsg.textContent = data.analysisError || "An unknown error occurred.";
  }
}

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------
let settingsVisible = false;

settingsToggle.addEventListener("click", async () => {
  settingsVisible = !settingsVisible;
  settingsPanel.classList.toggle("visible", settingsVisible);
  mainContent.style.display = settingsVisible ? "none" : "";

  if (settingsVisible) {
    const data = await chrome.storage.local.get(["apiBase"]);
    apiBaseInput.value = data.apiBase || DEFAULT_API_BASE;
  }
});

saveSettingsBtn.addEventListener("click", async () => {
  const val = apiBaseInput.value.trim().replace(/\/+$/, "");
  await chrome.storage.local.set({ apiBase: val || DEFAULT_API_BASE });
  settingsVisible = false;
  settingsPanel.classList.remove("visible");
  mainContent.style.display = "";
});

cancelSettingsBtn.addEventListener("click", () => {
  settingsVisible = false;
  settingsPanel.classList.remove("visible");
  mainContent.style.display = "";
});

// ---------------------------------------------------------------------------
// Retry
// ---------------------------------------------------------------------------
retryBtn.addEventListener("click", async () => {
  const data = await chrome.storage.local.get(["analysisImageUrl"]);
  if (data.analysisImageUrl) {
    // Re-trigger analysis via background
    chrome.runtime.sendMessage({
      type: "retry-analysis",
      imageUrl: data.analysisImageUrl,
    });
    showState("loading");
    loadingUrl.textContent = data.analysisImageUrl.slice(0, 80);
  }
});

// ---------------------------------------------------------------------------
// Listen for state changes from background
// ---------------------------------------------------------------------------
chrome.runtime.onMessage.addListener((msg) => {
  if (msg.type === "state-changed") {
    loadState();
  }
});

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------
loadState();
