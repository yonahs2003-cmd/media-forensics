import React from "react";

export default function Sidebar({
  caseHistory,
  caseId,
  loadCase,
  deleteCase,
}) {
  return (
    <aside className="lg:sticky lg:top-5 flex flex-col gap-4">
      <div className="panel bg-panel border border-hairline rounded-md overflow-hidden">
        <div className="panel-head font-mono text-[11px] uppercase tracking-widest text-dim px-3.5 py-2.5 border-b border-hairline flex justify-between items-center">
          <span>Case History</span>
          {caseHistory.length > 0 && (
            <span className="text-[10px] text-muted font-bold bg-panel-raised px-1.5 py-0.5 rounded border border-hairline">
              {caseHistory.length}
            </span>
          )}
        </div>
        <div className="history-list max-h-[640px] overflow-y-auto divide-y divide-hairline">
          {caseHistory.length === 0 ? (
            <div className="history-empty text-center p-8 text-dim font-mono text-[11.5px] leading-relaxed">
              No past cases found.
              <br />
              <span className="text-[10px] text-dim/50 mt-1 block">
                Analyze an image to create history.
              </span>
            </div>
          ) : (
            caseHistory.map((c) => {
              const activeClass =
                caseId === c.id
                  ? "bg-panel-raised/80 border-l-amber shadow-sm"
                  : "border-l-transparent hover:bg-panel-raised/35";

              const badgeStyles =
                c.verdict === "likely_ai_generated"
                  ? "text-red"
                  : c.verdict === "likely_authentic"
                  ? "text-teal"
                  : c.verdict === "likely_edited"
                  ? "text-amber"
                  : "text-muted";

              return (
                <div
                  key={c.id}
                  onClick={() => loadCase(c.id, c.filename)}
                  className={`history-item relative p-4 pr-10 border-l-[3px] cursor-pointer transition-all duration-200 group ${activeClass}`}
                >
                  <div className="font-mono text-[12px] font-semibold text-text truncate mb-1.5 pr-2 group-hover:text-amber transition-colors">
                    {c.filename}
                  </div>
                  <div className="flex justify-between items-center font-mono text-[10px] text-dim">
                    <span>
                      {c.created_at
                        ? c.created_at.replace("T", " ").slice(0, 16)
                        : "—"}
                    </span>
                    <span className={`font-bold uppercase text-[9px] tracking-widest ${badgeStyles}`}>
                      {(c.verdict || "inconclusive").replace(/_/g, " ")}
                    </span>
                  </div>
                  <button
                    type="button"
                    title="Delete case"
                    onClick={(e) => deleteCase(e, c.id, c.filename)}
                    className="history-item-delete absolute right-2.5 top-1/2 -translate-y-1/2 bg-transparent border-none text-dim cursor-pointer p-2 rounded transition-all duration-200 hover:text-red hover:bg-red/10 lg:opacity-0 lg:group-hover:opacity-100 flex items-center justify-center"
                  >
                    <svg
                      viewBox="0 0 24 24"
                      width="13"
                      height="13"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2"
                    >
                      <polyline points="3 6 5 6 21 6"></polyline>
                      <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
                      <line x1="10" y1="11" x2="10" y2="17"></line>
                      <line x1="14" y1="11" x2="14" y2="17"></line>
                    </svg>
                  </button>
                </div>
              );
            })
          )}
        </div>
      </div>
    </aside>
  );
}
