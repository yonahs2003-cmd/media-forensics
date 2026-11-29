/**
 * Media Forensics — Background Service Worker (Manifest V3).
 *
 * Responsibilities:
 *   1. Register the "Analyze with Media Forensics" context-menu item.
 *   2. On click: fetch the image URL as a blob, POST it to the backend.
 *   3. Store the result in chrome.storage.local so the popup can display it.
 */

const DEFAULT_API_BASE = "http://localhost:8000";

// ---------------------------------------------------------------------------
// Context menu setup
// ---------------------------------------------------------------------------
chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({
    id: "analyze-image",
    title: "🔍 Analyze with Media Forensics",
    contexts: ["image"],
  });
});

// ---------------------------------------------------------------------------
// Helper: get the configured backend URL
// ---------------------------------------------------------------------------
async function getApiBase() {
  return new Promise((resolve) => {
    chrome.storage.local.get(["apiBase"], (result) => {
      resolve(result.apiBase || DEFAULT_API_BASE);
    });
  });
}

// ---------------------------------------------------------------------------
// Helper: generate a case ID
// ---------------------------------------------------------------------------
function genCaseId() {
  const d = new Date().toISOString().slice(0, 10).replace(/-/g, "");
  const r = Math.floor(Math.random() * 9000 + 1000);
  return `MA-${d}-${r}`;
}

// ---------------------------------------------------------------------------
// Core: fetch image → upload to backend → store result
// ---------------------------------------------------------------------------
async function analyzeImage(imageUrl, tabId) {
  const apiBase = await getApiBase();

  // Signal the popup that analysis is in progress
  await chrome.storage.local.set({
    analysisState: "loading",
    analysisError: null,
    analysisResult: null,
    analysisImageUrl: imageUrl,
  });

  // Notify popup to refresh (if open)
  try {
    chrome.runtime.sendMessage({ type: "state-changed", state: "loading" });
  } catch (_) { /* popup may not be open */ }

  try {
    // 1. Fetch the image as a blob
    let blob;
    try {
      const response = await fetch(imageUrl);
      if (!response.ok) {
        throw new Error(`Failed to fetch image (HTTP ${response.status})`);
      }
      blob = await response.blob();
    } catch (fetchErr) {
      // If direct fetch fails (CORS), try via the active tab
      throw new Error(
        `Could not download the image. The source server may be blocking direct access. Details: ${fetchErr.message}`
      );
    }

    // Validate it looks like an image
    if (!blob.type.startsWith("image/")) {
      throw new Error(`Fetched content is not an image (type: ${blob.type}).`);
    }

    // 2. Determine filename from URL
    const urlPath = new URL(imageUrl).pathname;
    const segments = urlPath.split("/");
    let filename = segments[segments.length - 1] || "image.jpg";
    // Ensure it has an extension
    if (!filename.match(/\.(jpe?g|png|webp|bmp)$/i)) {
      const extMap = { "image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp", "image/bmp": ".bmp" };
      filename += extMap[blob.type] || ".jpg";
    }

    // 3. POST to backend
    const caseId = genCaseId();
    const formData = new FormData();
    formData.append("file", blob, filename);

    const apiRes = await fetch(`${apiBase}/analyze/image?case_id=${caseId}`, {
      method: "POST",
      body: formData,
    });

    if (!apiRes.ok) {
      const text = await apiRes.text();
      let detail = text;
      try { detail = JSON.parse(text).detail || text; } catch (_) {}
      throw new Error(`Backend error (HTTP ${apiRes.status}): ${detail}`);
    }

    const result = await apiRes.json();

    // 4. Store result
    await chrome.storage.local.set({
      analysisState: "done",
      analysisResult: result,
      analysisError: null,
      analysisImageUrl: imageUrl,
    });

    try {
      chrome.runtime.sendMessage({ type: "state-changed", state: "done" });
    } catch (_) {}

  } catch (err) {
    await chrome.storage.local.set({
      analysisState: "error",
      analysisError: err.message,
      analysisResult: null,
      analysisImageUrl: imageUrl,
    });

    try {
      chrome.runtime.sendMessage({ type: "state-changed", state: "error" });
    } catch (_) {}
  }
}

// ---------------------------------------------------------------------------
// Context menu click handler
// ---------------------------------------------------------------------------
chrome.contextMenus.onClicked.addListener((info, tab) => {
  if (info.menuItemId === "analyze-image" && info.srcUrl) {
    analyzeImage(info.srcUrl, tab?.id);
  }
});

// ---------------------------------------------------------------------------
// Message listener (for retry from popup)
// ---------------------------------------------------------------------------
chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (msg.type === "retry-analysis" && msg.imageUrl) {
    analyzeImage(msg.imageUrl, null);
  }
});

