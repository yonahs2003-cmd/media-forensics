import React from "react";

export default function EvidenceLedger({ reportData }) {
  const sanitizeUrl = (url) => {
    if (!url) return "#";
    if (url.startsWith("http://") || url.startsWith("https://")) {
      return url;
    }
    return "#";
  };

  const renderVisualMatches = (ev) => {
    if (!ev.details || !ev.details.visual_matches || ev.details.visual_matches.length === 0) {
      return null;
    }

    return (
      <div className="mt-4 pt-4 border-t border-hairline">
        <div className="font-mono text-[10.5px] text-dim uppercase font-bold tracking-widest mb-3">
          Automated Visual Search Matches:
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
          {ev.details.visual_matches.map((match, idx) => (
            <a
              key={idx}
              href={sanitizeUrl(match.link)}
              target="_blank"
              rel="noreferrer"
              className="bg-panel-raised border border-hairline rounded overflow-hidden flex flex-col transition-all duration-200 hover:-translate-y-0.5 hover:border-amber/50 hover:shadow-md group"
            >
              <div className="w-full aspect-[4/3] bg-black flex items-center justify-center overflow-hidden relative">
                {match.thumbnail ? (
                  <img
                    src={match.thumbnail}
                    alt={match.title}
                    className="w-full h-full object-cover transition duration-300 group-hover:scale-105"
                  />
                ) : (
                  <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="var(--dim)" strokeWidth="2">
                    <rect x="3" y="3" width="18" height="18" rx="2" ry="2" />
                    <circle cx="8.5" cy="8.5" r="1.5" />
                    <polyline points="21 15 16 10 5 21" />
                  </svg>
                )}
                <div className="absolute inset-0 bg-gradient-to-t from-black/40 to-transparent opacity-0 group-hover:opacity-100 transition duration-300" />
              </div>
              <div className="p-2.5 flex flex-col flex-1">
                <div className="text-[11px] font-semibold text-text line-clamp-2 leading-snug group-hover:text-amber transition-colors">
                  {match.title}
                </div>
                <div className="text-[9px] text-dim font-mono mt-auto pt-1.5 uppercase tracking-wider">
                  {match.source || "External Link"}
                </div>
              </div>
            </a>
          ))}
        </div>
      </div>
    );
  };

  return (
    <div className="panel bg-panel border border-hairline rounded-md overflow-hidden scale-on-hover">
      <div className="panel-head font-mono text-[11px] uppercase tracking-widest text-dim px-3.5 py-2.5 border-b border-hairline flex justify-between">
        <span>Evidence Ledger</span>
        <span className="text-muted">ordered by severity</span>
      </div>
      <div className="divide-y divide-hairline">
        {reportData.evidence
          .filter((ev) => ev.finding !== "file_info")
          .sort((a, b) => {
            const order = { high: 0, medium: 1, low: 2 };
            return order[a.severity] - order[b.severity];
          })
          .map((ev, index) => {
            const isDetectorError = ev.finding === "detector_error";

            const severityStyles =
              ev.severity === "high"
                ? "text-red bg-red/10 border-red/30"
                : ev.severity === "medium"
                ? "text-amber bg-amber/10 border-amber/30"
                : "text-dim bg-panel-raised border-hairline";
            
            const directionStyles =
              ev.direction === "toward_ai"
                ? "text-red border-red/20 bg-red/5"
                : ev.direction === "toward_real"
                ? "text-teal border-teal/20 bg-teal/5"
                : "text-dim border-hairline bg-panel-raised/40";

            if (isDetectorError) {
              return (
                <div
                  key={index}
                  className="p-4 flex gap-3 transition hover:bg-panel-raised/30 detector-error-card border border-amber/20"
                >
                  <div className="shrink-0 mt-0.5">
                    <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="var(--amber)" strokeWidth="2" opacity="0.7">
                      <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
                      <line x1="12" y1="9" x2="12" y2="13" />
                      <line x1="12" y1="17" x2="12.01" y2="17" />
                    </svg>
                  </div>
                  <div className="flex-1">
                    <div className="flex justify-between items-center gap-3 flex-wrap">
                      <span className="font-mono text-[12px] font-bold uppercase tracking-widest text-amber/80">
                        {ev.detector} — Detector Error
                      </span>
                      <span className="font-mono text-[9px] font-bold uppercase tracking-wider px-2 py-0.5 border rounded-[3px] text-amber/60 bg-amber/5 border-amber/20">
                        non-fatal
                      </span>
                    </div>
                    <div className="text-[12.5px] text-dim mt-2 leading-relaxed font-mono">
                      This detector encountered an unexpected error during analysis. The remaining detectors ran successfully — this does not affect the overall verdict.
                    </div>
                    <details className="mt-2">
                      <summary className="text-[10px] font-mono text-dim/70 uppercase tracking-wider cursor-pointer hover:text-muted transition select-none">
                        Show error details
                      </summary>
                      <div className="mt-1.5 text-[11px] font-mono text-dim/60 bg-panel-raised/40 rounded px-3 py-2 border border-hairline/30 break-all">
                        {ev.description}
                      </div>
                    </details>
                  </div>
                </div>
              );
            }

            return (
              <div
                key={index}
                className="p-4 flex gap-4 transition hover:bg-panel-raised/30"
              >
                <div className="flex-1">
                  <div className="flex justify-between items-center gap-3 flex-wrap">
                    <span className="font-mono text-[12px] font-bold uppercase tracking-widest text-text">
                      {(ev.finding || "").replace(/_/g, " ")}
                    </span>
                    <span className="font-mono text-[10px] text-dim">
                      {ev.detector} · confidence {Math.round(ev.confidence * 100)}%
                    </span>
                  </div>
                  <div className="text-[13px] text-muted mt-2 leading-relaxed font-sans">
                    {ev.description}
                  </div>
                  <div className="flex gap-2 mt-3 flex-wrap">
                    <span className={`font-mono text-[9px] font-bold uppercase tracking-wider px-2 py-0.5 border rounded-[3px] ${severityStyles}`}>
                      {ev.severity} severity
                    </span>
                    <span className={`font-mono text-[9px] font-bold uppercase tracking-wider px-2 py-0.5 border rounded-[3px] ${directionStyles}`}>
                      {(ev.direction || "").replace(/_/g, " ")}
                    </span>
                  </div>
                  {ev.detector === "reverse_image" && renderVisualMatches(ev)}
                </div>
              </div>
            );
          })}
      </div>
    </div>
  );
}
