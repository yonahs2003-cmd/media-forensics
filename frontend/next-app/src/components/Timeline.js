import React from "react";

export default function Timeline({ reportData }) {
  const sanitizeUrl = (url) => {
    if (!url) return "#";
    if (url.startsWith("http://") || url.startsWith("https://")) {
      return url;
    }
    return "#";
  };

  if (!reportData.timeline || reportData.timeline.length === 0) {
    return null;
  }

  return (
    <div className="panel bg-panel border border-hairline rounded-md overflow-hidden scale-on-hover">
      <div className="panel-head font-mono text-[11px] uppercase tracking-widest text-dim px-3.5 py-2.5 border-b border-hairline">
        <span>Provenance Timeline</span>
      </div>
      <div className="p-5">
        <div className="relative pl-6 border-l border-hairline ml-2 flex flex-col gap-6 font-mono text-[12px]">
          {reportData.timeline.map((evt, i) => {
            const nodeColor =
              evt.event_type === "analysis_event"
                ? "bg-blue border-blue/30 shadow-[0_0_8px_rgba(79,135,232,0.5)]"
                : evt.event_type === "exif_creation"
                ? "bg-teal border-teal/30 shadow-[0_0_8px_rgba(58,191,155,0.5)]"
                : "bg-amber border-amber/30 shadow-[0_0_8px_rgba(232,163,61,0.5)]";

            return (
              <div key={i} className="relative group">
                {/* Timeline node */}
                <div className={`absolute -left-[31.5px] top-1.5 w-3.5 h-3.5 rounded-full border-4 border-bg transition duration-200 ${nodeColor}`} />
                <div className="text-[10px] text-dim mb-1 font-bold uppercase tracking-wider">{evt.date}</div>
                <div className="font-semibold text-text leading-snug group-hover:text-amber transition-colors">{evt.description}</div>
                <div className="text-[11px] text-muted mt-1">
                  Source:{" "}
                  {evt.link && evt.link !== "#" ? (
                    <a
                      href={sanitizeUrl(evt.link)}
                      target="_blank"
                      rel="noreferrer"
                      className="text-amber hover:underline inline-flex items-center gap-1 font-bold"
                    >
                      {evt.source}
                      <svg
                        viewBox="0 0 24 24"
                        width="9"
                        height="9"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2.5"
                        className="inline-block"
                      >
                        <path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"></path>
                        <polyline points="15 3 21 3 21 9"></polyline>
                        <line x1="10" y1="14" x2="21" y2="3"></line>
                      </svg>
                    </a>
                  ) : (
                    <span className="font-bold text-muted/80">{evt.source}</span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
