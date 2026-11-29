import React, { useState, useRef } from "react";

// ─── Severity styling helpers ────────────────────────────────────────────────
function severityColor(severity) {
  if (severity === "high") return "#e85d5d";
  if (severity === "medium") return "#e8a33d";
  return "#4fb0a0";
}
function severityBg(severity) {
  if (severity === "high") return "rgba(232,93,93,0.12)";
  if (severity === "medium") return "rgba(232,163,61,0.12)";
  return "rgba(79,176,160,0.08)";
}

// ─── Score bar ───────────────────────────────────────────────────────────────
function ScoreBar({ score }) {
  const pct = Math.round(score * 100);
  const color = score > 0.6 ? "#e85d5d" : score > 0.3 ? "#e8a33d" : "#4fb0a0";
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 6, marginTop: 4 }}>
      <div style={{ flex: 1, height: 4, background: "rgba(255,255,255,0.07)", borderRadius: 4, overflow: "hidden" }}>
        <div style={{ width: `${pct}%`, height: "100%", background: color, borderRadius: 4 }} />
      </div>
      <span style={{ fontFamily: "monospace", fontSize: 10, color, fontWeight: 700, minWidth: 28, textAlign: "right" }}>
        {pct}%
      </span>
    </div>
  );
}

// ─── Detector metadata ───────────────────────────────────────────────────────
const DETECTOR_META = {
  gradcam: {
    name: "EfficientNet-B0",
    technique: "Grad-CAM",
    scoreLabel: "Grad-CAM Activation",
    scoreExplain:
      "Gradient-weighted Class Activation Map: measures how much each pixel's gradient flowing into the last conv layer pushed the network toward its AI verdict. Higher = this region drove the classification.",
  },
  ela: {
    name: "Error Level Analysis",
    technique: "JPEG Re-compression",
    scoreLabel: "Anomaly Z-Score",
    scoreExplain:
      "Re-saves the image at a known quality and measures difference from the original. Regions edited after initial compression retain a higher error level than untouched areas.",
  },
};

// ─── Tooltip ─────────────────────────────────────────────────────────────────
function RegionTooltip({ cell, containerWidth, containerHeight }) {
  if (!cell) return null;
  const TW = 280;
  const TH_EST = 310;
  let left = cell.mouseX + 14;
  let top = cell.mouseY + 14;
  if (left + TW > containerWidth) left = cell.mouseX - TW - 10;
  if (top + TH_EST > containerHeight) top = cell.mouseY - TH_EST - 10;
  const color = severityColor(cell.severity);
  const meta = DETECTOR_META[cell.source] || DETECTOR_META.gradcam;
  const modelTag = cell.modelVersion ? ` · ${cell.modelVersion}` : "";

  return (
    <div
      style={{
        position: "absolute", left, top, width: TW,
        background: "rgba(11,14,20,0.98)",
        border: `1px solid ${color}40`,
        borderLeft: `3px solid ${color}`,
        borderRadius: 7, padding: "11px 13px",
        pointerEvents: "none", zIndex: 999,
        backdropFilter: "blur(16px)",
        boxShadow: `0 10px 40px rgba(0,0,0,0.75), 0 0 0 1px rgba(255,255,255,0.03)`,
        fontFamily: "monospace",
      }}
    >
      {/* ── Detector chip ── */}
      <div style={{
        display: "flex", justifyContent: "space-between", alignItems: "flex-start",
        marginBottom: 8, paddingBottom: 8, borderBottom: "1px solid rgba(255,255,255,0.07)",
        gap: 6,
      }}>
        <div>
          <div style={{ fontSize: 8.5, letterSpacing: "0.13em", textTransform: "uppercase", color: "#556070", marginBottom: 2 }}>
            Detector
          </div>
          <div style={{ fontSize: 10.5, fontWeight: 700, color: "#c8d6e8", lineHeight: 1.3 }}>
            {meta.name}
          </div>
          <div style={{ fontSize: 8.5, color: "#4a5a6a", marginTop: 1 }}>
            {meta.technique}{modelTag}
          </div>
        </div>
        <span style={{
          fontSize: 8.5, fontWeight: 700, padding: "3px 7px", borderRadius: 3,
          background: severityBg(cell.severity), color,
          border: `1px solid ${color}33`, textTransform: "uppercase",
          letterSpacing: "0.09em", whiteSpace: "nowrap", marginTop: 1,
        }}>
          {cell.severity}
        </span>
      </div>

      {/* ── Region name ── */}
      <div style={{ fontSize: 12.5, fontWeight: 700, color: "#e2e8f0", marginBottom: 6 }}>
        {cell.label || `Cell [${cell.col}, ${cell.row}]`}
      </div>

      {/* ── Score bar with label ── */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 2 }}>
        <span style={{ fontSize: 9, color: "#556070", textTransform: "uppercase", letterSpacing: "0.09em" }}>
          {meta.scoreLabel}
        </span>
        <span style={{ fontSize: 9, color: "#556070" }}>
          {cell.source === "gradcam"
            ? `raw: ${cell.score}`
            : `z: ${cell.z_score?.toFixed(2) ?? "—"}`
          }
        </span>
      </div>
      <ScoreBar score={cell.source === "gradcam" ? cell.score : Math.min(1, (cell.z_score || 0) / 4)} />

      {/* ── What this score means ── */}
      <div style={{
        marginTop: 8, paddingTop: 7,
        borderTop: "1px solid rgba(255,255,255,0.05)",
      }}>
        <div style={{ fontSize: 8.5, letterSpacing: "0.1em", textTransform: "uppercase", color: "#3a4a5a", marginBottom: 4 }}>
          What this measures
        </div>
        <div style={{ fontSize: 9.5, lineHeight: 1.58, color: "#5a7080" }}>
          {meta.scoreExplain}
        </div>
      </div>

      {/* ── Why this region ── */}
      {cell.reason && (
        <div style={{
          marginTop: 8, paddingTop: 7,
          borderTop: "1px solid rgba(255,255,255,0.05)",
        }}>
          <div style={{ fontSize: 8.5, letterSpacing: "0.1em", textTransform: "uppercase", color: `${color}99`, marginBottom: 4 }}>
            Why this region
          </div>
          <div style={{ fontSize: 9.5, lineHeight: 1.6, color: "#8a9bb0" }}>
            {cell.reason}
          </div>
        </div>
      )}
    </div>
  );
}

// ─── Main component ───────────────────────────────────────────────────────────
export default function CanvasOverlay({
  previewSrc,
  canvasRef,
  viewMode,
  setViewMode,
  reportData,
  fileMeta,
}) {
  const [hoveredCell, setHoveredCell] = useState(null);
  const containerRef = useRef(null);

  const gradcamEv = (() => {
    if (!reportData) return null;
    return reportData.evidence.find(
      (e) => e.finding === "efficientnet_b0_classification" || e.detector === "ai_model"
    ) || null;
  })();
  const gradcamRegions = gradcamEv?.details?.gradcam_regions || [];
  const modelVersion = gradcamEv?.details?.model_version || "";

  const elaHotspots = (() => {
    if (!reportData) return [];
    const ev = reportData.evidence.find((e) => e.finding === "error_level_hotspots");
    return ev?.details?.hotspots || [];
  })();

  const handleMouseMove = (e) => {
    if (!reportData || viewMode === "original" || viewMode === "fft") {
      setHoveredCell(null);
      return;
    }
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    if (viewMode === "heatmap") {
      const col = Math.floor((x / rect.width) * 4);
      const row = Math.floor((y / rect.height) * 4);
      if (col >= 0 && col < 4 && row >= 0 && row < 4) {
        const region = gradcamRegions.find((r) => r.col === col && r.row === row);
        if (region) {
          setHoveredCell({ ...region, source: "gradcam", modelVersion, mouseX: x, mouseY: y });
          return;
        }
      }
    } else if (viewMode === "sidebyside") {
      const gx = Math.floor((x / rect.width) * 8);
      const gy = Math.floor((y / rect.height) * 8);
      if (gx >= 0 && gx < 8 && gy >= 0 && gy < 8) {
        const match = elaHotspots.find((h) => h.grid_x === gx && h.grid_y === gy);
        if (match) {
          const severity = match.z_score > 2.5 ? "high" : match.z_score > 1.8 ? "medium" : "low";
          setHoveredCell({
            col: gx, row: gy,
            label: `ELA Block [${gx}, ${gy}]`,
            z_score: match.z_score,
            score: Math.min(1, match.z_score / 4),
            severity, source: "ela", mouseX: x, mouseY: y,
          });
          return;
        }
      }
    }
    setHoveredCell(null);
  };

  const handleMouseLeave = () => setHoveredCell(null);
  const interactive = viewMode === "heatmap" || viewMode === "sidebyside";
  const containerEl = containerRef.current;

  return (
    <div className="panel bg-panel border border-hairline rounded-md overflow-hidden scale-on-hover flex flex-col">
      <div className="panel-head font-mono text-[11px] uppercase tracking-widest text-dim px-3.5 py-2.5 border-b border-hairline flex justify-between">
        <span>Forensic Exhibit View</span>
        <span className="text-muted truncate max-w-[200px]">{fileMeta}</span>
      </div>
      <div className="p-4 flex-1 flex flex-col justify-between">
        <div
          ref={containerRef}
          className={`relative bg-black/90 rounded border border-hairline/30 overflow-hidden aspect-square flex items-center justify-center shadow-inner ${interactive ? "cursor-crosshair" : "cursor-default"}`}
          onMouseMove={handleMouseMove}
          onMouseLeave={handleMouseLeave}
        >
          <img src={previewSrc} alt="uploaded exhibit" className="w-full h-full object-contain" />
          <canvas
            ref={canvasRef}
            className={`absolute inset-0 w-full h-full pointer-events-none transition-opacity duration-300 ${viewMode !== "original" ? "opacity-65" : "opacity-0"}`}
          />

          {/* ── Grad-CAM pin markers (Heatmap view) ── */}
          {viewMode === "heatmap" && gradcamRegions.length > 0 && (
            <div className="absolute inset-0 pointer-events-none">
              {gradcamRegions
                .filter((r) => r.severity === "high" || r.severity === "medium")
                .map((r, i) => {
                  const cellW = 100 / 4;
                  const cellH = 100 / 4;
                  const cx = r.col * cellW + cellW / 2;
                  const cy = r.row * cellH + cellH / 2;
                  const color = severityColor(r.severity);
                  return (
                    <div
                      key={i}
                      style={{
                        position: "absolute",
                        left: `${cx}%`, top: `${cy}%`,
                        transform: "translate(-50%, -50%)",
                        display: "flex", flexDirection: "column", alignItems: "center", gap: 3,
                      }}
                    >
                      <div style={{
                        width: 10, height: 10, borderRadius: "50%",
                        background: color,
                        boxShadow: `0 0 0 3px ${color}44, 0 0 14px ${color}88`,
                        animation: "hm-pulse 1.8s ease-in-out infinite",
                      }} />
                      <div style={{
                        fontFamily: "monospace", fontSize: 8.5, fontWeight: 700, color,
                        background: "rgba(10,12,16,0.88)", border: `1px solid ${color}55`,
                        borderRadius: 3, padding: "1px 4px", backdropFilter: "blur(4px)",
                        whiteSpace: "nowrap", letterSpacing: "0.04em",
                      }}>
                        {Math.round(r.score * 100)}%
                      </div>
                    </div>
                  );
                })}
              {/* Hover hint */}
              <div style={{
                position: "absolute", bottom: 6, left: "50%", transform: "translateX(-50%)",
                fontFamily: "monospace", fontSize: 9, color: "rgba(138,155,176,0.75)",
                background: "rgba(0,0,0,0.55)", borderRadius: 3, padding: "2px 8px",
                whiteSpace: "nowrap",
              }}>
                Hover a region for explanation
              </div>
            </div>
          )}

          {/* ── ELA reticle overlay ── */}
          {viewMode !== "heatmap" && viewMode !== "fft" && reportData && elaHotspots.length > 0 && (
            <div className="absolute inset-0 pointer-events-none">
              <svg viewBox="0 0 8 8" preserveAspectRatio="none" className="w-full h-full">
                {elaHotspots.map((h, i) => {
                  const intensity = Math.min(1, (h.z_score || 1.5) / 3);
                  return (
                    <rect key={i} x={h.grid_x} y={h.grid_y} width="1" height="1"
                      fill="none" stroke={`rgba(232,163,61,${0.4 + intensity * 0.5})`}
                      strokeWidth="0.06" vectorEffect="non-scaling-stroke" />
                  );
                })}
              </svg>
            </div>
          )}

          {/* Moving scanline */}
          {(viewMode === "heatmap" || viewMode === "sidebyside") && (
            <div className="absolute left-0 right-0 height-[2px] bg-gradient-to-r from-transparent via-amber to-transparent scanline-animate opacity-80 w-full h-[2px]" />
          )}

          {/* ── Tooltip ── */}
          {hoveredCell && containerEl && (
            <RegionTooltip
              cell={hoveredCell}
              containerWidth={containerEl.clientWidth}
              containerHeight={containerEl.clientHeight}
            />
          )}
        </div>

        {/* View Switcher Tabs */}
        <div className="flex border border-hairline rounded overflow-hidden mt-4 bg-panel-raised/20 shadow-sm">
          {[
            { id: "original", label: "Original" },
            { id: "heatmap", label: "AI Heatmap" },
            { id: "fft", label: "FFT Spectrum" },
            { id: "sidebyside", label: "ELA" },
          ].map((tab) => (
            <button
              key={tab.id} type="button" onClick={() => setViewMode(tab.id)}
              className={`flex-1 py-2.5 text-center cursor-pointer font-mono text-[10.5px] font-bold tracking-wider uppercase border-none border-r border-hairline last:border-r-0 transition hover:text-text ${
                viewMode === tab.id ? "bg-panel-raised text-amber shadow-inner border-b-2 border-b-amber" : "text-dim bg-transparent"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      <style>{`
        @keyframes hm-pulse {
          0%, 100% { transform: scale(1); opacity: 1; }
          50% { transform: scale(1.4); opacity: 0.65; }
        }
      `}</style>
    </div>
  );
}


