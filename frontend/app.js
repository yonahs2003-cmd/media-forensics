/* ═══════════════════════════════════════════════════════════════════
 *  app.js — Media Authenticity Engine frontend logic
 *
 *  Architecture:
 *    §1  Configuration & DOM References
 *    §2  File Handling & API Communication
 *    §3  Report Rendering
 *    §4  Evidence & Region Rendering
 *    §5  Canvas & Heatmap Rendering
 *    §6  History Management
 *    §7  View Toggling & UI Controls
 *    §8  Conclusion & Summary
 * ═══════════════════════════════════════════════════════════════════ */

/* ── §1  Configuration & DOM References ──────────────────────────── */

const API_BASE = (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1') && window.location.port !== '8000'
  ? `http://${window.location.hostname}:8000`
  : (window.location.protocol === 'file:' ? 'http://localhost:8000' : window.location.origin);

document.getElementById('apiHost').textContent = API_BASE;

const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const browseBtn = document.getElementById('browseBtn');
const demoBtn = document.getElementById('demoBtn');
const loading = document.getElementById('loading');
const report = document.getElementById('report');
const errorBox = document.getElementById('errorBox');

browseBtn.onclick = () => fileInput.click();
dropzone.onclick = (e) => { if(e.target === dropzone) fileInput.click(); };
dropzone.ondragover = (e) => { e.preventDefault(); dropzone.classList.add('drag'); };
dropzone.ondragleave = () => dropzone.classList.remove('drag');
dropzone.ondrop = (e) => {
  e.preventDefault(); dropzone.classList.remove('drag');
  if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
};
fileInput.onchange = () => { if (fileInput.files.length) handleFile(fileInput.files[0]); };

function genCaseId(){
  return 'MA-' + new Date().toISOString().slice(0,10).replace(/-/g,'') + '-' + Math.floor(Math.random()*9000+1000);
}

// Safely set text content (XSS-safe)
function safeText(el, text) {
  if (typeof el === 'string') el = document.getElementById(el);
  el.textContent = text;
}

// Ensure URLs only use http or https protocols (prevent javascript: protocol injection)
function sanitizeUrl(url) {
  if (!url) return '#';
  try {
    const protocol = new URL(url, window.location.href).protocol;
    if (protocol === 'http:' || protocol === 'https:') {
      return url;
    }
  } catch (e) {}
  return '#';
}

// Store last report data for view toggling
let lastReportData = null;
let currentView = 'original'; // 'original' | 'heatmap' | 'sidebyside'

/* ── §2  File Handling & API Communication ───────────────────────── */

// Detector steps for progress display
const DETECTOR_STEPS = [
  { name: 'metadata', label: 'Metadata & EXIF Analysis' },
  { name: 'frequency', label: 'Frequency Domain Analysis' },
  { name: 'ela', label: 'Error Level Analysis' },
  { name: 'ai_model', label: 'AI Model Inference' },
  { name: 'reverse_image', label: 'Visual Registry Search' },
  { name: 'face', label: 'Face Forensics' },
];

function updateLoadingProgress(stepIndex, totalSteps) {
  const progressEl = document.getElementById('loadingProgress');
  if (!progressEl) return;

  if (stepIndex < 0) {
    // Reset
    progressEl.innerHTML = '';
    return;
  }

  let html = '<div class="detector-steps">';
  for (let i = 0; i < totalSteps; i++) {
    const step = DETECTOR_STEPS[i] || { label: `Detector ${i + 1}` };
    let stateClass = '';
    let icon = '';
    if (i < stepIndex) {
      stateClass = 'step-done';
      icon = '✓';
    } else if (i === stepIndex) {
      stateClass = 'step-active';
      icon = '⟳';
    } else {
      stateClass = 'step-pending';
      icon = '·';
    }
    html += `<span class="detector-step ${stateClass}"><span class="step-icon">${icon}</span> ${escapeHtml(step.label)}</span>`;
  }
  html += '</div>';
  progressEl.innerHTML = html;
}

async function handleFile(file){
  errorBox.style.display = 'none';
  document.getElementById('previewImg').src = URL.createObjectURL(file);
  const caseId = genCaseId();
  safeText('fileMeta', file.name);
  safeText('caseId', caseId);
  safeText('caseTime', new Date().toLocaleString());

  loading.classList.add('active');
  report.style.display = 'none';

  // Show step-by-step progress animation
  const totalSteps = DETECTOR_STEPS.length;
  let currentStep = 0;
  const progressInterval = setInterval(() => {
    updateLoadingProgress(currentStep, totalSteps);
    currentStep++;
    if (currentStep >= totalSteps) {
      clearInterval(progressInterval);
    }
  }, 800); // Advance visual step every 800ms

  const form = new FormData();
  form.append('file', file);

  try{
    const res = await fetch(`${API_BASE}/analyze/image?case_id=${caseId}`, { method:'POST', body:form });
    if(!res.ok){
      const t = await res.text();
      throw new Error(`API returned ${res.status}: ${t}`);
    }
    const data = await res.json();
    clearInterval(progressInterval);
    updateLoadingProgress(totalSteps, totalSteps); // All done
    renderReport(data);
    fetchHistory(); // Refresh history sidebar
  }catch(err){
    clearInterval(progressInterval);
    updateLoadingProgress(-1, totalSteps); // Reset
    errorBox.style.display = 'block';
    safeText(errorBox,
      `Could not reach the analysis API (${API_BASE}). ` +
      `Start the backend with "uvicorn main:app --reload" in /backend, or click "Load demo report" to preview the UI. Details: ${err.message}`
    );
  }finally{
    loading.classList.remove('active');
  }
}


/* ── §3  Report Rendering ────────────────────────────────────── */

function renderReport(data){
  lastReportData = data;
  report.style.display = 'block';
  safeText('procTime', (data.processing_time ?? 0) + 's');

  const likelihood = Math.round(data.ai_likelihood);
  const confidence = Math.round(data.confidence);
  const editingLikelihood = Math.round(data.editing_likelihood ?? 0);

  safeText('gaugeNum', likelihood + '%');
  safeText('confNum', confidence + '%');
  document.getElementById('confBar').style.width = confidence + '%';
  document.getElementById('confBar').style.background =
    confidence >= 60 ? 'var(--blue)' : confidence >= 30 ? 'var(--amber)' : 'var(--dim)';
  safeText('evCount', data.evidence.length);
  safeText('summaryText', data.summary);

  // Editing likelihood bar
  safeText('editNum', editingLikelihood + '%');
  document.getElementById('editBar').style.width = editingLikelihood + '%';
  document.getElementById('editBar').style.background =
    editingLikelihood >= 60 ? 'var(--amber)' : editingLikelihood >= 30 ? 'var(--purple)' : 'var(--dim)';

  // Gauge arc
  const circumference = 2 * Math.PI * 62;
  const offset = circumference - (likelihood/100) * circumference;
  const arc = document.getElementById('gaugeArc');
  arc.style.strokeDasharray = circumference;
  arc.style.strokeDashoffset = offset;
  arc.style.stroke = likelihood >= 65 ? 'var(--red)' : likelihood <= 35 ? 'var(--teal)' : 'var(--amber)';

  // Verdict tag
  const tag = document.getElementById('verdictTag');
  const verdictLabels = {
    likely_ai_generated: ['LIKELY AI-GENERATED','tag-ai'],
    likely_authentic: ['LIKELY AUTHENTIC','tag-real'],
    likely_edited: ['LIKELY EDITED','tag-edited'],
    inconclusive: ['INCONCLUSIVE','tag-inconclusive'],
  };
  const [label, cls] = verdictLabels[data.verdict] || ['UNKNOWN','tag-inconclusive'];
  tag.textContent = label;
  tag.className = 'verdict-tag ' + cls;

  // Evidence ledger, sorted by severity
  const sevOrder = {high:0, medium:1, low:2};
  const sorted = [...data.evidence].sort((a,b)=> sevOrder[a.severity]-sevOrder[b.severity]);
  const list = document.getElementById('evidenceList');
  list.innerHTML = '';
  for(const ev of sorted){
    const row = document.createElement('div');
    row.className = 'ev-item';

    const sevDiv = document.createElement('div');
    sevDiv.className = `ev-sev sev-${ev.severity}`;

    const bodyDiv = document.createElement('div');
    bodyDiv.className = 'ev-body';

    const topDiv = document.createElement('div');
    topDiv.className = 'ev-top';

    const findingSpan = document.createElement('span');
    findingSpan.className = 'ev-finding';
    findingSpan.textContent = (ev.finding || "").replace(/_/g, ' ');

    const detectorSpan = document.createElement('span');
    detectorSpan.className = 'ev-detector';
    detectorSpan.textContent = `${ev.detector} · conf ${(ev.confidence*100).toFixed(0)}%`;

    topDiv.appendChild(findingSpan);
    topDiv.appendChild(detectorSpan);

    const descDiv = document.createElement('div');
    descDiv.className = 'ev-desc';
    descDiv.textContent = ev.description;

    const dirSpan = document.createElement('span');
    dirSpan.className = `ev-dir dir-${ev.direction}`;
    dirSpan.textContent = (ev.direction || "").replace(/_/g, ' ');

    bodyDiv.appendChild(topDiv);
    bodyDiv.appendChild(descDiv);

    if (ev.detector === 'reverse_image' && ev.details) {
      const detailsDiv = document.createElement('div');
      detailsDiv.className = 'ev-details';

      if (ev.finding === 'internet_match_found' && ev.details.matched_url) {
        const link = document.createElement('a');
        link.className = 'ev-link';
        link.href = sanitizeUrl(ev.details.matched_url);
        link.target = '_blank';
        link.innerHTML = `
          <svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="2" style="vertical-align: middle; margin-right: 4px;">
            <path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"></path>
            <polyline points="15 3 21 3 21 9"></polyline>
            <line x1="10" y1="14" x2="21" y2="3"></line>
          </svg>View Live Match
        `;
        detailsDiv.appendChild(link);

        if (ev.details.source || ev.details.publish_date) {
          const metaDetail = document.createElement('div');
          metaDetail.className = 'ev-meta-detail';
          const srcText = ev.details.source ? `Source: ${ev.details.source}` : '';
          const dateText = ev.details.publish_date ? `Published: ${ev.details.publish_date}` : '';
          metaDetail.textContent = [srcText, dateText].filter(Boolean).join(' · ');
          bodyDiv.appendChild(metaDetail);
        }
      } else if (ev.finding === 'no_internet_match' && ev.details.search_engines) {
        for (const [name, url] of Object.entries(ev.details.search_engines)) {
          const link = document.createElement('a');
          link.className = 'ev-link';
          link.href = sanitizeUrl(url);
          link.target = '_blank';
          link.innerHTML = `
            <svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="2" style="vertical-align: middle; margin-right: 4px;">
              <circle cx="11" cy="11" r="8"></circle>
              <line x1="21" y1="21" x2="16.65" y2="16.65"></line>
            </svg>${name}
          `;
          detailsDiv.appendChild(link);
        }
      }
      
      if (detailsDiv.children.length > 0) {
        bodyDiv.appendChild(detailsDiv);
      }

      // Render visual matches if available in details payload
      if (ev.details.visual_matches && ev.details.visual_matches.length > 0) {
        const matchesTitle = document.createElement('div');
        matchesTitle.style.cssText = 'font-family:var(--mono);font-size:11px;color:var(--muted);margin-top:14px;font-weight:600;text-transform:uppercase;';
        matchesTitle.textContent = 'Automated Visual Matches Found:';
        bodyDiv.appendChild(matchesTitle);

        const matchesContainer = document.createElement('div');
        matchesContainer.className = 'visual-matches-container';

        for (const match of ev.details.visual_matches) {
          const card = document.createElement('a');
          card.className = 'match-card';
          card.href = sanitizeUrl(match.link);
          card.target = '_blank';

          const thumbWrap = document.createElement('div');
          thumbWrap.className = 'match-thumb-wrap';
          if (match.thumbnail) {
            const img = document.createElement('img');
            img.className = 'match-thumb';
            img.src = match.thumbnail;
            img.alt = match.title;
            thumbWrap.appendChild(img);
          } else {
            thumbWrap.innerHTML = `
              <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="var(--dim)" stroke-width="2">
                <rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect>
                <circle cx="8.5" cy="8.5" r="1.5"></circle>
                <polyline points="21 15 16 10 5 21"></polyline>
              </svg>
            `;
          }

          const info = document.createElement('div');
          info.className = 'match-info';

          const title = document.createElement('div');
          title.className = 'match-title';
          title.textContent = match.title;

          const src = document.createElement('div');
          src.className = 'match-source';
          src.textContent = match.source || 'Web Link';

          info.appendChild(title);
          info.appendChild(src);
          card.appendChild(thumbWrap);
          card.appendChild(info);
          matchesContainer.appendChild(card);
        }
        bodyDiv.appendChild(matchesContainer);
      }
    }

    bodyDiv.appendChild(dirSpan);
    row.appendChild(sevDiv);
    row.appendChild(bodyDiv);
    list.appendChild(row);
  }

  // Metadata grid
  const metaGrid = document.getElementById('metaGrid');
  metaGrid.innerHTML = '';
  const fileInfo = data.evidence.find(e => e.finding === 'file_info');
  const exifInfo = data.evidence.find(e => e.finding === 'exif_dump');
  const kv = {};
  if(fileInfo){
    Object.assign(kv, {
      Format: fileInfo.details.format, Dimensions: fileInfo.details.dimensions,
      Size: fileInfo.details.size_bytes + ' bytes', SHA256: (fileInfo.details.sha256||'').slice(0,16)+'…'
    });
  }
  if(exifInfo && exifInfo.details.exif){
    const e = exifInfo.details.exif;
    if(e.Make) kv['Camera Make'] = e.Make;
    if(e.Model) kv['Camera Model'] = e.Model;
    if(e.LensModel) kv['Lens'] = e.LensModel;
    if(e.Software) kv['Software'] = e.Software;
    if(e.DateTimeOriginal) kv['Captured'] = e.DateTimeOriginal;
    if(e.ISOSpeedRatings) kv['ISO'] = e.ISOSpeedRatings;
    if(e.ExposureTime) kv['Shutter'] = e.ExposureTime;
    if(e.FNumber) kv['Aperture'] = 'f/' + e.FNumber;
    // GPS presence
    const hasGPS = Object.keys(exifInfo.details.exif).some(k => k.startsWith('GPS'));
    kv['GPS'] = hasGPS ? 'Present' : 'Not available';
  }
  if(Object.keys(kv).length === 0) kv['Metadata'] = 'none extracted';
  for(const [k,v] of Object.entries(kv)){
    const kDiv = document.createElement('div');
    kDiv.className = 'k';
    kDiv.textContent = k;
    const vDiv = document.createElement('div');
    vDiv.className = 'v';
    vDiv.textContent = v;
    metaGrid.appendChild(kDiv);
    metaGrid.appendChild(vDiv);
  }

  // Suspicious regions breakdown
  renderSuspiciousRegions(data.evidence);

  // ELA heatmap
  renderELAHeatmap(data.evidence);

  // Reticle overlay
  drawReticle(data.evidence);

  // Conclusion
  renderConclusion(data);

  // Reset to original view
  setView('original');
}


/* ── §4  Evidence & Region Rendering ─────────────────────────── */

function renderSuspiciousRegions(evidence) {
  const container = document.getElementById('regionsContainer');
  container.innerHTML = '';
  const hotspotEv = evidence.find(e => e.finding === 'error_level_hotspots');
  if (!hotspotEv || !hotspotEv.details.hotspots) {
    const noData = document.createElement('div');
    noData.style.cssText = 'font-family:var(--mono);font-size:12px;color:var(--dim);padding:4px 0;';
    noData.textContent = 'No suspicious regions detected.';
    container.appendChild(noData);
    return;
  }

  // Map ELA grid regions to human-readable areas
  const grid = 8;
  const hotspots = hotspotEv.details.hotspots;

  // Build region labels based on grid position
  const regionMap = {};
  for (const h of hotspots) {
    let regionName;
    const yRatio = h.grid_y / grid;
    const xRatio = h.grid_x / grid;
    if (yRatio < 0.25) regionName = 'Upper region';
    else if (yRatio < 0.5) regionName = 'Upper-mid region';
    else if (yRatio < 0.75) regionName = 'Lower-mid region';
    else regionName = 'Lower region';

    if (xRatio < 0.33) regionName += ' (left)';
    else if (xRatio > 0.66) regionName += ' (right)';
    else regionName += ' (center)';

    if (!regionMap[regionName]) regionMap[regionName] = [];
    regionMap[regionName].push(h.z_score);
  }

  const entries = Object.entries(regionMap)
    .map(([name, scores]) => ({ name, score: Math.max(...scores) }))
    .sort((a, b) => b.score - a.score);

  for (const { name, score } of entries) {
    const severity = score > 2.5 ? 'high' : score > 1.8 ? 'medium' : 'low';
    const pct = Math.min(100, (score / 4) * 100);
    const row = document.createElement('div');
    row.className = 'region-bar';
    row.innerHTML = `
      <span class="region-label">${escapeHtml(name)}</span>
      <div class="region-track"><div class="region-fill fill-${severity}" style="width:${pct}%"></div></div>
      <span class="region-score">${severity.toUpperCase()}</span>`;
    container.appendChild(row);
  }
}


/* ── §5  Canvas & Heatmap Rendering ──────────────────────────── */

function escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

function renderELAHeatmap(evidence) {
  const canvas = document.getElementById('heatmapCanvas');
  const ctx = canvas.getContext('2d');
  const hotspotEv = evidence.find(e => e.finding === 'error_level_hotspots');

  // Clear previous heatmap
  canvas.width = 400;
  canvas.height = 400;
  ctx.clearRect(0, 0, 400, 400);

  if (!hotspotEv || !hotspotEv.details.hotspots) return;

  const grid = 8;
  const cellW = 400 / grid;
  const cellH = 400 / grid;
  const hotspots = hotspotEv.details.hotspots;

  // Build a z-score grid
  const zGrid = Array.from({length: grid}, () => Array(grid).fill(0));
  let maxZ = 0;
  for (const h of hotspots) {
    zGrid[h.grid_y][h.grid_x] = h.z_score;
    maxZ = Math.max(maxZ, h.z_score);
  }

  // Render heatmap
  for (let gy = 0; gy < grid; gy++) {
    for (let gx = 0; gx < grid; gx++) {
      const z = zGrid[gy][gx];
      if (z > 0) {
        const intensity = Math.min(1, z / Math.max(maxZ, 1));
        // Amber-to-red gradient based on intensity
        const r = Math.round(217 + (255 - 217) * intensity);
        const g = Math.round(99 * (1 - intensity * 0.5));
        const b = Math.round(91 * (1 - intensity * 0.7));
        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${0.3 + intensity * 0.5})`;
        ctx.fillRect(gx * cellW, gy * cellH, cellW, cellH);

        // Add subtle border
        ctx.strokeStyle = `rgba(232, 163, 61, ${0.4 + intensity * 0.4})`;
        ctx.lineWidth = 1.5;
        ctx.strokeRect(gx * cellW + 1, gy * cellH + 1, cellW - 2, cellH - 2);
      } else {
        // Very subtle overlay for non-hotspot regions
        ctx.fillStyle = 'rgba(79, 176, 160, 0.05)';
        ctx.fillRect(gx * cellW, gy * cellH, cellW, cellH);
      }
    }
  }
}

function renderAIHeatmap(evidence) {
  const canvas = document.getElementById('heatmapCanvas');
  const ctx = canvas.getContext('2d');
  const aiEv = evidence.find(e => e.finding === 'efficientnet_b0_classification' || e.detector === 'ai_model');

  // Clear previous heatmap
  canvas.width = 400;
  canvas.height = 400;
  ctx.clearRect(0, 0, 400, 400);

  if (!aiEv || !aiEv.details || !aiEv.details.gradcam_regions) {
    // If no Grad-CAM regions exist, draw a message
    ctx.fillStyle = 'rgba(217, 99, 91, 0.15)';
    ctx.fillRect(0, 0, 400, 400);
    ctx.fillStyle = '#ff7b72';
    ctx.font = '12px monospace';
    ctx.fillText('Grad-CAM not available for placeholder', 20, 200);
    return;
  }

  const regions = aiEv.details.gradcam_regions;
  const gridRows = 4;
  const gridCols = 4;
  const cellW = 400 / gridCols;
  const cellH = 400 / gridRows;

  // Render Grad-CAM grid cells
  for (const r of regions) {
    const score = r.score; // 0-1 Grad-CAM score
    if (score > 0.05) {
      // Warm, high-suspicion colors (yellow/red/orange gradient)
      const r_val = Math.round(255);
      const g_val = Math.round(100 * (1 - score) + 255 * score * 0.7);
      const b_val = Math.round(150 * (1 - score) * 0.2);
      ctx.fillStyle = `rgba(${r_val}, ${g_val}, ${b_val}, ${0.15 + score * 0.55})`;
      ctx.fillRect(r.col * cellW, r.row * cellH, cellW, cellH);

      // Highlight cell borders based on severity
      ctx.strokeStyle = `rgba(217, 99, 91, ${0.3 + score * 0.4})`;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(r.col * cellW + 1, r.row * cellH + 1, cellW - 2, cellH - 2);
    } else {
      ctx.fillStyle = 'rgba(79, 176, 160, 0.02)';
      ctx.fillRect(r.col * cellW, r.row * cellH, cellW, cellH);
    }
  }
}

function renderFFTCanvas(evidence) {
  const canvas = document.getElementById('heatmapCanvas');
  const ctx = canvas.getContext('2d');
  const freqEv = evidence.find(e => e.detector === 'frequency' && e.details && e.details.fft_spectrum_image);

  // Clear previous canvas
  canvas.width = 400;
  canvas.height = 400;
  ctx.clearRect(0, 0, 400, 400);

  if (!freqEv || !freqEv.details.fft_spectrum_image) {
    ctx.fillStyle = 'rgba(79, 176, 160, 0.15)';
    ctx.fillRect(0, 0, 400, 400);
    ctx.fillStyle = '#ff7b72';
    ctx.font = '12px monospace';
    ctx.fillText('FFT Spectrum not available', 20, 200);
    return;
  }

  if (freqEv.details.fft_spectrum_image === 'mock_fft') {
    // Render a gorgeous mock 2D FFT spectrum (central white peak with decaying radial lines)
    ctx.fillStyle = '#05070a';
    ctx.fillRect(0, 0, 400, 400);
    
    // Draw central bright peak
    const grad = ctx.createRadialGradient(200, 200, 1, 200, 200, 60);
    grad.addColorStop(0, '#ffffff');
    grad.addColorStop(0.1, '#81e6d9');
    grad.addColorStop(0.4, '#1d4ed8');
    grad.addColorStop(1, 'transparent');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(200, 200, 60, 0, Math.PI * 2);
    ctx.fill();
    
    // Draw cross hairs and noise
    ctx.strokeStyle = 'rgba(129, 230, 217, 0.15)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(200, 0); ctx.lineTo(200, 400);
    ctx.moveTo(0, 200); ctx.lineTo(400, 200);
    ctx.stroke();
    
    ctx.fillStyle = '#8b96a3';
    ctx.font = '10px monospace';
    ctx.fillText('FFT SPECTRUM (SIMULATED DEMO)', 10, 390);
    return;
  }

  const img = new Image();
  img.onload = () => {
    ctx.drawImage(img, 0, 0, 400, 400);
  };
  img.src = freqEv.details.fft_spectrum_image;
}


/* ── §7  View Toggling & UI Controls ─────────────────────────── */

function setView(mode) {
  currentView = mode;
  const canvas = document.getElementById('heatmapCanvas');
  const img = document.getElementById('previewImg');
  const reticle = document.getElementById('reticleOverlay');
  const scanline = document.getElementById('scanline');

  // Update tab active states
  document.querySelectorAll('.view-tab').forEach(tab => {
    tab.classList.toggle('active', tab.dataset.view === mode);
  });

  if (!lastReportData) return;

  if (mode === 'original') {
    canvas.classList.remove('visible');
    reticle.style.display = 'block';
    scanline.style.display = 'none';
  } else if (mode === 'heatmap') {
    renderAIHeatmap(lastReportData.evidence);
    canvas.classList.add('visible');
    reticle.style.display = 'none';
    scanline.style.display = 'block';
  } else if (mode === 'fft') {
    renderFFTCanvas(lastReportData.evidence);
    canvas.classList.add('visible');
    reticle.style.display = 'none';
    scanline.style.display = 'none';
  } else if (mode === 'sidebyside') {
    renderELAHeatmap(lastReportData.evidence);
    canvas.classList.add('visible');
    reticle.style.display = 'block';
    scanline.style.display = 'block';
  }
}

// Wire up view tabs
document.querySelectorAll('.view-tab').forEach(tab => {
  tab.addEventListener('click', () => setView(tab.dataset.view));
});

function drawReticle(evidence){
  const overlay = document.getElementById('reticleOverlay');
  const hotspotEv = evidence.find(e => e.finding === 'error_level_hotspots');
  overlay.innerHTML = '';
  if(!hotspotEv) return;
  const grid = 8;
  let svg = `<svg viewBox="0 0 ${grid} ${grid}" preserveAspectRatio="none">`;
  for(const h of hotspotEv.details.hotspots){
    const intensity = Math.min(1, (h.z_score || 1.5) / 3);
    const opacity = 0.4 + intensity * 0.5;
    svg += `<rect x="${h.grid_x}" y="${h.grid_y}" width="1" height="1"
             fill="none" stroke="rgba(232,163,61,${opacity})" stroke-width="0.06" vector-effect="non-scaling-stroke"/>`;
  }
  svg += `</svg>`;
  overlay.innerHTML = svg;
}


/* ── §8  Conclusion & Summary ────────────────────────────────── */

function renderConclusion(data) {
  const textEl = document.getElementById('conclusionText');
  const disclaimerEl = document.getElementById('conclusionDisclaimer');

  let text = data.summary;
  const editing = Math.round(data.editing_likelihood ?? 0);
  if (editing > 30) {
    text += ` Editing indicators suggest a ${editing}% likelihood of post-processing.`;
  }
  textEl.textContent = text;

  const evCount = data.evidence.filter(e => e.direction !== 'neutral').length;
  const totalCount = data.evidence.length;
  disclaimerEl.textContent =
    `This conclusion is probabilistic, based on ${evCount} directional evidence items ` +
    `out of ${totalCount} total. It is not a legal determination or definitive proof.`;
}

// ---- Demo data so the UI can be previewed without a running backend ----
demoBtn.onclick = () => {
  errorBox.style.display = 'none';
  document.getElementById('previewImg').src =
    'data:image/svg+xml;utf8,' + encodeURIComponent(
      `<svg xmlns="http://www.w3.org/2000/svg" width="400" height="400"><rect width="400" height="400" fill="#20262e"/><text x="50%" y="50%" fill="#5c6672" font-family="monospace" font-size="14" text-anchor="middle">demo exhibit</text></svg>`);
  safeText('fileMeta', 'demo_exhibit.jpg');
  safeText('caseId', genCaseId());
  safeText('caseTime', new Date().toLocaleString());
  renderReport({
    verdict: "likely_ai_generated",
    ai_likelihood: 87,
    confidence: 74,
    editing_likelihood: 22,
    summary: "The available evidence leans strongly toward synthetic/AI-generated origin, based on the absence of camera metadata, a smooth high-frequency profile, and a placeholder model score. This conclusion is probabilistic, not a proof.",
    processing_time: 1.842,
    evidence: [
      {
        detector: "ai_model",
        finding: "efficientnet_b0_classification",
        description: "EfficientNet-B0 AI classifier score: 0.87 (likely AI-generated). Trained on CIFAKE dataset.",
        severity: "high",
        confidence: 0.74,
        direction: "toward_ai",
        details: {
          ai_probability: 0.87,
          model: "efficientnet_b0",
          gradcam_regions: [
            {label: "Upper-Left", row: 0, col: 0, score: 0.85, severity: "high"},
            {label: "Upper-Center", row: 0, col: 1, score: 0.42, severity: "medium"},
            {label: "Upper-Right", row: 0, col: 2, score: 0.12, severity: "low"},
            {label: "Mid-Left", row: 1, col: 0, score: 0.91, severity: "high"},
            {label: "Mid-Center", row: 1, col: 1, score: 0.73, severity: "high"},
            {label: "Mid-Right", row: 1, col: 2, score: 0.25, severity: "low"},
            {label: "Lower-Left", row: 2, col: 0, score: 0.15, severity: "low"},
            {label: "Lower-Center", row: 2, col: 1, score: 0.08, severity: "low"},
            {label: "Lower-Right", row: 2, col: 2, score: 0.05, severity: "low"}
          ],
          heatmap_available: true
        }
      },
      {detector:"frequency", finding:"high_frequency_energy_ratio", description:"High-frequency spectral energy ratio: 0.021. Unusually smooth relative to typical camera sensor noise — diffusion/GAN generators often produce lower high-frequency content.", severity:"medium", confidence:0.65, direction:"toward_ai", details:{high_freq_ratio: 0.021, fft_spectrum_image: "mock_fft"}},
      {detector:"frequency", finding:"dct_block_statistics", description:"Mean AC coefficient energy: 2.14, cross-block std: 5.8. Low DCT variance suggests over-smoothing typical of some generative pipelines.", severity:"low", confidence:0.50, direction:"toward_ai", details:{mean_ac_energy:2.14, block_std:5.8}},
      {detector:"metadata", finding:"no_exif", description:"No EXIF metadata present. Weak, non-diagnostic evidence on its own.", severity:"low", confidence:0.35, direction:"toward_ai", details:{}},
      {detector:"ela", finding:"error_level_hotspots", description:"3 region(s) show error levels notably higher than the rest of the image (avg z-score 2.1). This CAN indicate localized editing/compositing.", severity:"medium", confidence:0.47, direction:"toward_ai", details:{hotspots:[{grid_x:5,grid_y:1,z_score:2.8},{grid_x:2,grid_y:6,z_score:1.9},{grid_x:3,grid_y:2,z_score:1.7}], avg_z_score:2.1}},
      {detector:"ela", finding:"error_level_summary", description:"Mean error level 4.52, std 3.21, max 18.7 (JPEG q=90 recompression diff).", severity:"low", confidence:0.4, direction:"neutral", details:{mean:4.52, std:3.21, max:18.7}},
      {detector:"metadata", finding:"file_info", description:"JPEG image, 1024x1024, 812004 bytes", severity:"low", confidence:1.0, direction:"neutral", details:{format:"JPEG", dimensions:"1024x1024", size_bytes:812004, sha256:"a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4"}},
      {
        detector: "reverse_image",
        finding: "no_internet_match",
        description: "No exact matches found in visual search registry. Note: Visual search databases do not index private, unshared, or newly generated content.",
        severity: "low",
        confidence: 0.70,
        direction: "neutral",
        details: {
          sha256: "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4",
          search_engines: {
            "Google Lens": "https://lens.google.com/",
            "TinEye": "https://tineye.com/",
            "Yandex Images": "https://yandex.com/images/"
          },
          visual_matches: [
            {
              title: "Stock Photo Target - JPEG Artifact Calibration Target",
              link: "https://commons.wikimedia.org/wiki/File:JPEG_example_JPG_RIP_100.jpg",
              source: "Wikimedia Commons",
              thumbnail: "https://upload.wikimedia.org/wikipedia/commons/b/b4/JPEG_example_JPG_RIP_100.jpg"
            },
            {
              title: "Digital Image Forensic Analysis Targets",
              link: "https://example.com/forensic-test-targets",
              source: "Calibration Registry",
              thumbnail: "https://upload.wikimedia.org/wikipedia/commons/3/3f/Fuji_Film_X-T1_calibration.jpg"
            }
          ]
        }
      },
    ]
  });
};

// ---- Case History Persistence ----


/* ── §6  History Management ─────────────────────────────────── */

async function fetchHistory() {
  const list = document.getElementById('caseHistoryList');
  try {
    const res = await fetch(`${API_BASE}/cases`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const cases = await res.json();
    
    list.innerHTML = '';
    if (cases.length === 0) {
      list.innerHTML = '<div class="history-empty">No past cases found.<br><span style="font-size:10px;color:var(--dim)">Analyze an image to create history.</span></div>';
      return;
    }
    
    for (const c of cases) {
      const item = document.createElement('div');
      item.className = 'history-item';
      item.dataset.id = c.id;
      
      const title = document.createElement('div');
      title.className = 'history-item-title';
      title.textContent = c.filename;
      
      const meta = document.createElement('div');
      meta.className = 'history-item-meta';
      
      const date = document.createElement('span');
      try {
        const t = c.created_at.replace('T', ' ').slice(0, 16);
        date.textContent = t;
      } catch(e) {
        date.textContent = c.created_at;
      }
      
      const verdictClassMap = {
        likely_ai_generated: 'verdict-ai',
        likely_authentic: 'verdict-real',
        likely_edited: 'verdict-edited',
        inconclusive: 'verdict-inconclusive'
      };
      const verdict = document.createElement('span');
      verdict.className = `history-item-verdict ${verdictClassMap[c.verdict] || 'verdict-inconclusive'}`;
      verdict.textContent = (c.verdict || 'inconclusive').replace(/_/g, ' ');
      
      meta.appendChild(date);
      meta.appendChild(verdict);
      item.appendChild(title);
      item.appendChild(meta);

      const delBtn = document.createElement('button');
      delBtn.className = 'history-item-delete';
      delBtn.title = 'Delete case';
      delBtn.innerHTML = `
        <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2">
          <polyline points="3 6 5 6 21 6"></polyline>
          <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
          <line x1="10" y1="11" x2="10" y2="17"></line>
          <line x1="14" y1="11" x2="14" y2="17"></line>
        </svg>
      `;
      delBtn.onclick = (e) => {
        e.stopPropagation();
        if (confirm(`Delete case history for "${c.filename}"?`)) {
          deleteCase(c.id);
        }
      };
      item.appendChild(delBtn);
      
      item.onclick = () => loadCase(c.id);
      list.appendChild(item);
    }
  } catch (err) {
    console.error("Failed to load case history:", err);
    list.innerHTML = '<div class="history-empty" style="color:var(--red);">Failed to load history from local server.</div>';
  }
}

async function deleteCase(id) {
  try {
    const res = await fetch(`${API_BASE}/cases/${id}`, { method: 'DELETE' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    
    // Clear currently loaded exhibit details if they match the deleted case
    const activeCaseId = document.getElementById('caseId').textContent;
    if (activeCaseId === id) {
      document.getElementById('report').style.display = 'none';
      safeText('caseId', '—');
      safeText('caseTime', '—');
      safeText('fileMeta', '');
    }
    
    fetchHistory();
  } catch (err) {
    alert(`Failed to delete case: ${err.message}`);
  }
}

async function loadCase(id) {
  document.querySelectorAll('.history-item').forEach(item => {
    item.classList.toggle('active', item.dataset.id === id);
  });
  
  errorBox.style.display = 'none';
  loading.classList.add('active');
  report.style.display = 'none';
  
  try {
    const res = await fetch(`${API_BASE}/cases/${id}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    
    const fileInfo = data.evidence.find(e => e.finding === 'file_info') || {};
    const fname = fileInfo.details?.filename || 'historical exhibit';
    const sha = fileInfo.details?.sha256 || '';
    
    const previewImg = document.getElementById('previewImg');
    let ext = '';
    const lastDot = fname.lastIndexOf('.');
    if (lastDot !== -1) {
      ext = fname.slice(lastDot).toLowerCase();
    }

    if (ext && id) {
      const imgUrl = `${API_BASE}/uploads/${id}${ext}`;
      previewImg.src = imgUrl;
      previewImg.onerror = () => {
        previewImg.onerror = null;
        previewImg.src = 'data:image/svg+xml;utf8,' + encodeURIComponent(
          `<svg xmlns="http://www.w3.org/2000/svg" width="400" height="400"><rect width="400" height="400" fill="#1d232a"/><text x="50%" y="45%" fill="#8b96a3" font-family="monospace" font-weight="bold" font-size="13" text-anchor="middle">${fname}</text><text x="50%" y="55%" fill="#5c6672" font-family="monospace" font-size="9.5" text-anchor="middle">SHA256: ${(sha).slice(0, 16)}...</text></svg>`
        );
      };
    } else {
      previewImg.src = 'data:image/svg+xml;utf8,' + encodeURIComponent(
        `<svg xmlns="http://www.w3.org/2000/svg" width="400" height="400"><rect width="400" height="400" fill="#1d232a"/><text x="50%" y="45%" fill="#8b96a3" font-family="monospace" font-weight="bold" font-size="13" text-anchor="middle">${fname}</text><text x="50%" y="55%" fill="#5c6672" font-family="monospace" font-size="9.5" text-anchor="middle">SHA256: ${(sha).slice(0, 16)}...</text></svg>`
      );
    }
      
    safeText('fileMeta', fname);
    safeText('caseId', id);
    const exifInfo = data.evidence.find(e => e.finding === 'exif_dump');
    const timestamp = exifInfo?.details?.exif?.DateTimeOriginal || 'Available in database';
    safeText('caseTime', timestamp);
    
    renderReport(data);
  } catch (err) {
    errorBox.style.display = 'block';
    safeText(errorBox, `Failed to load case ${id}: ${err.message}`);
  } finally {
    loading.classList.remove('active');
  }
}

// Initial case history load
fetchHistory();

