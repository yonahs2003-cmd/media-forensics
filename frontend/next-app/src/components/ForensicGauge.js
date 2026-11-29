import React from "react";

export default function ForensicGauge({
  reportData,
  getVerdictLabel,
}) {
  const getConfidenceColor = (conf) => {
    if (conf >= 60) return "bg-blue";
    if (conf >= 30) return "bg-amber";
    return "bg-dim";
  };

  const getEditingColor = (edit) => {
    if (edit >= 60) return "bg-amber";
    if (edit >= 30) return "bg-purple";
    return "bg-dim";
  };

  // Circular gauge setup
  const radius = 62;
  const circumference = 2 * Math.PI * radius;
  const likelihoodVal = reportData ? Math.round(reportData.ai_likelihood) : 0;
  const strokeDashoffset = circumference - (likelihoodVal / 100) * circumference;
  const strokeColor =
    likelihoodVal >= 65
      ? "var(--red)"
      : likelihoodVal <= 35
      ? "var(--teal)"
      : "var(--amber)";

  const [label, tagClass] = reportData
    ? getVerdictLabel(reportData.verdict)
    : ["—", "text-muted bg-muted/10 border-muted/40"];

  return (
    <div className="panel bg-panel border border-hairline rounded-md overflow-hidden flex flex-col scale-on-hover">
      <div className="panel-head font-mono text-[11px] uppercase tracking-widest text-dim px-3.5 py-2.5 border-b border-hairline flex justify-between">
        <span>Verdict Metric</span>
        <span className="text-muted">
          {reportData.processing_time ?? 0}s latency
        </span>
      </div>
      <div className="p-5 flex flex-col justify-between flex-1">
        <div className="flex gap-6 items-center flex-wrap">
          <div className="relative w-[150px] h-[150px] shrink-0 flex items-center justify-center">
            {/* Glowing circle underlay */}
            <div 
              className="absolute w-[124px] h-[124px] rounded-full blur-[16px] opacity-15"
              style={{ backgroundColor: strokeColor }}
            />
            <svg viewBox="0 0 150 150" width="150" height="150" className="-rotate-90 relative z-10">
              <circle
                cx="75"
                cy="75"
                r="62"
                fill="none"
                stroke="rgba(255, 255, 255, 0.03)"
                strokeWidth="10"
              />
              <circle
                cx="75"
                cy="75"
                r="62"
                fill="none"
                stroke={strokeColor}
                strokeWidth="10"
                strokeLinecap="round"
                strokeDasharray={circumference}
                strokeDashoffset={strokeDashoffset}
                style={{
                  transition: "stroke-dashoffset 0.8s cubic-bezier(0.16, 1, 0.3, 1), stroke 0.3s ease",
                  filter: `drop-shadow(0 0 5px ${strokeColor})`
                }}
              />
            </svg>
            <div className="absolute inset-0 flex flex-col items-center justify-center text-center z-20">
              <div className="font-cond font-bold text-[32px] leading-none tracking-tight text-text">
                {likelihoodVal}%
              </div>
              <div className="font-mono text-[9px] text-dim mt-1.5 tracking-widest uppercase">
                AI Likelihood
              </div>
            </div>
          </div>
          <div className="flex-1 min-w-[180px]">
            <div className={`verdict-tag px-3 py-1.5 rounded-[4px] text-[11px] font-bold tracking-widest inline-block uppercase border mb-3.5 shadow-sm ${tagClass}`}>
              {label}
            </div>
            
            {/* Confidence bar */}
            <div className="metric-row font-mono text-[11px] text-dim flex justify-between mt-2">
              <span>Confidence Rating</span>
              <span className="text-muted">
                {Math.round(reportData.confidence)}%
              </span>
            </div>
            <div className="bg-panel-raised h-1.5 rounded-full overflow-hidden mt-1.5 mb-3">
              <div
                className={`h-full rounded-full transition-all duration-700 ${getConfidenceColor(
                  reportData.confidence
                )}`}
                style={{ width: `${reportData.confidence}%` }}
              />
            </div>

            {/* Editing likelihood bar */}
            <div className="metric-row font-mono text-[11px] text-dim flex justify-between mt-2">
              <span>Editing Probability</span>
              <span className="text-muted">
                {Math.round(reportData.editing_likelihood ?? 0)}%
              </span>
            </div>
            <div className="bg-panel-raised h-1.5 rounded-full overflow-hidden mt-1.5 mb-3">
              <div
                className={`h-full rounded-full transition-all duration-700 ${getEditingColor(
                  reportData.editing_likelihood ?? 0
                )}`}
                style={{ width: `${reportData.editing_likelihood ?? 0}%` }}
              />
            </div>

            <div className="metric-row font-mono text-[11px] text-dim flex justify-between mt-2.5">
              <span>Evidence Nodes</span>
              <span className="text-muted font-bold">{reportData.evidence.length}</span>
            </div>
          </div>
        </div>
        
        <div className="text-[13.5px] leading-relaxed text-muted mt-5 pt-4 border-t border-hairline font-sans">
          {reportData.summary}
        </div>
      </div>
    </div>
  );
}
