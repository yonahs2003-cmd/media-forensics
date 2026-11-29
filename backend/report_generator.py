"""
PDF / HTML Report Generator for the Media Authenticity Engine.

Generates a professional forensic report from case data, suitable for
printing or archival. Uses only Python stdlib for HTML generation
(no external PDF libraries required — the browser's Print-to-PDF
handles the final conversion).

The HTML report is self-contained with inline CSS and includes:
  - Case header with ID, timestamp, and file metadata
  - Verdict gauge summary (AI likelihood, confidence, editing likelihood)
  - Evidence ledger table with severity/direction/confidence
  - Timeline of provenance events
  - Forensic summary and conclusion
  - Professional disclaimer
"""

from __future__ import annotations
import html
from datetime import datetime


def _severity_color(severity: str) -> str:
    """Return CSS color for a severity level."""
    return {"high": "#ef4444", "medium": "#f59e0b", "low": "#6b7280"}.get(severity, "#6b7280")


def _direction_icon(direction: str) -> str:
    """Return emoji/symbol for evidence direction."""
    return {
        "toward_ai": "⬆ AI",
        "toward_real": "⬇ Real",
        "neutral": "● Neutral",
    }.get(direction, "● —")


def _direction_color(direction: str) -> str:
    return {
        "toward_ai": "#ef4444",
        "toward_real": "#22c55e",
        "neutral": "#6b7280",
    }.get(direction, "#6b7280")


def _verdict_color(verdict: str) -> str:
    v = verdict.lower()
    if "ai" in v:
        return "#ef4444"
    elif "authentic" in v:
        return "#22c55e"
    elif "edited" in v:
        return "#f59e0b"
    return "#6b7280"


def generate_html_report(case_data: dict) -> str:
    """
    Generate a self-contained HTML forensic report from case data.

    Args:
        case_data: Full AnalyzeResponse dict (as stored in database).

    Returns:
        Complete HTML string ready to serve or save.
    """
    case_id = case_data.get("case_id", "Unknown")
    verdict = case_data.get("verdict", "inconclusive")
    ai_likelihood = case_data.get("ai_likelihood", 0)
    confidence = case_data.get("confidence", 0)
    editing_likelihood = case_data.get("editing_likelihood", 0)
    summary = case_data.get("summary", "No summary available.")
    evidence_list = case_data.get("evidence", [])
    processing_time = case_data.get("processing_time", 0)
    timeline = case_data.get("timeline", [])

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    verdict_color = _verdict_color(verdict)

    # Build evidence rows
    evidence_rows = ""
    for i, ev in enumerate(evidence_list):
        sev = ev.get("severity", "low")
        dir_val = ev.get("direction", "neutral")
        conf = ev.get("confidence", 0)
        detector = html.escape(ev.get("detector", "—"))
        finding = html.escape(ev.get("finding", "—"))
        desc = html.escape(ev.get("description", "—"))
        bg = "#1a1f2b" if i % 2 == 0 else "#151a24"

        evidence_rows += f"""
        <tr style="background:{bg};">
          <td style="padding:8px 12px; font-family:monospace; font-size:11px; color:#9ca3af; text-transform:uppercase;">{detector}</td>
          <td style="padding:8px 12px; font-size:12px; color:#e5e7eb;">{desc}</td>
          <td style="padding:8px 12px; text-align:center;">
            <span style="display:inline-block; padding:2px 8px; border-radius:3px; font-size:10px; font-weight:bold; text-transform:uppercase;
              background:{_severity_color(sev)}22; color:{_severity_color(sev)}; border:1px solid {_severity_color(sev)}44;">
              {sev}
            </span>
          </td>
          <td style="padding:8px 12px; text-align:center; font-family:monospace; font-size:11px; color:{_direction_color(dir_val)};">
            {_direction_icon(dir_val)}
          </td>
          <td style="padding:8px 12px; text-align:center; font-family:monospace; font-size:11px; color:#9ca3af;">
            {conf:.0%}
          </td>
        </tr>
        """

    # Build timeline rows
    timeline_html = ""
    if timeline:
        timeline_items = ""
        for event in timeline:
            date = html.escape(str(event.get("date", "—")))
            desc = html.escape(event.get("description", "—"))
            source = html.escape(event.get("source", "—"))
            timeline_items += f"""
            <div style="display:flex; align-items:flex-start; gap:12px; padding:10px 0; border-bottom:1px solid #1e2738;">
              <div style="font-family:monospace; font-size:11px; color:#f59e0b; min-width:100px; font-weight:bold;">{date}</div>
              <div>
                <div style="font-size:12px; color:#e5e7eb;">{desc}</div>
                <div style="font-size:10px; color:#6b7280; margin-top:2px;">Source: {source}</div>
              </div>
            </div>
            """
        timeline_html = f"""
        <div style="margin-top:24px;">
          <h3 style="font-family:monospace; font-size:12px; text-transform:uppercase; letter-spacing:2px; color:#6b7280; margin-bottom:12px; padding-bottom:8px; border-bottom:1px solid #1e2738;">
            Provenance Timeline
          </h3>
          {timeline_items}
        </div>
        """

    # Count directional evidence
    toward_ai = len([e for e in evidence_list if e.get("direction") == "toward_ai"])
    toward_real = len([e for e in evidence_list if e.get("direction") == "toward_real"])
    neutral = len([e for e in evidence_list if e.get("direction") == "neutral"])

    report_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Forensic Report — {html.escape(case_id)}</title>
  <style>
    @media print {{
      body {{ -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; }}
      .no-print {{ display: none !important; }}
    }}
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      background: #0d1117;
      color: #e5e7eb;
      line-height: 1.6;
      padding: 32px;
    }}
    .container {{ max-width: 900px; margin: 0 auto; }}
    .header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      border-bottom: 2px solid #f59e0b;
      padding-bottom: 16px;
      margin-bottom: 24px;
    }}
    .logo {{
      display: flex;
      align-items: center;
      gap: 12px;
    }}
    .logo-box {{
      width: 36px; height: 36px;
      border: 2px solid #f59e0b;
      border-radius: 4px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-family: monospace;
      font-weight: bold;
      font-size: 14px;
      color: #f59e0b;
    }}
  </style>
</head>
<body>
  <div class="container">
    <!-- Header -->
    <div class="header">
      <div class="logo">
        <div class="logo-box">MA</div>
        <div>
          <div style="font-size:18px; font-weight:bold; letter-spacing:1px;">Media Authenticity Engine</div>
          <div style="font-family:monospace; font-size:10px; color:#6b7280; text-transform:uppercase; letter-spacing:2px;">
            Forensic Analysis Report
          </div>
        </div>
      </div>
      <div style="font-family:monospace; font-size:10px; color:#6b7280; text-align:right; line-height:1.8;">
        CASE: <span style="color:#9ca3af; font-weight:bold;">{html.escape(case_id)}</span><br>
        GENERATED: <span style="color:#9ca3af; font-weight:bold;">{now}</span><br>
        PROCESSING: <span style="color:#9ca3af; font-weight:bold;">{processing_time:.2f}s</span>
      </div>
    </div>

    <!-- Verdict Summary -->
    <div style="background:#151a24; border:1px solid #1e2738; border-radius:8px; padding:24px; margin-bottom:24px; border-left:4px solid {verdict_color};">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:16px;">
        <div>
          <div style="font-family:monospace; font-size:10px; text-transform:uppercase; letter-spacing:2px; color:#6b7280; margin-bottom:4px;">Final Verdict</div>
          <div style="font-size:24px; font-weight:bold; color:{verdict_color}; text-transform:uppercase; letter-spacing:1px;">
            {html.escape(verdict.replace('_', ' '))}
          </div>
        </div>
        <div style="display:flex; gap:24px; flex-wrap:wrap;">
          <div style="text-align:center;">
            <div style="font-family:monospace; font-size:10px; text-transform:uppercase; letter-spacing:1px; color:#6b7280;">AI Likelihood</div>
            <div style="font-size:28px; font-weight:bold; color:{verdict_color};">{ai_likelihood:.0f}%</div>
          </div>
          <div style="text-align:center;">
            <div style="font-family:monospace; font-size:10px; text-transform:uppercase; letter-spacing:1px; color:#6b7280;">Confidence</div>
            <div style="font-size:28px; font-weight:bold; color:#9ca3af;">{confidence:.0f}%</div>
          </div>
          <div style="text-align:center;">
            <div style="font-family:monospace; font-size:10px; text-transform:uppercase; letter-spacing:1px; color:#6b7280;">Editing</div>
            <div style="font-size:28px; font-weight:bold; color:#f59e0b;">{editing_likelihood:.0f}%</div>
          </div>
        </div>
      </div>
    </div>

    <!-- Evidence Statistics Bar -->
    <div style="display:flex; gap:12px; margin-bottom:24px; flex-wrap:wrap;">
      <div style="flex:1; min-width:120px; background:#151a24; border:1px solid #1e2738; border-radius:6px; padding:12px; text-align:center;">
        <div style="font-size:22px; font-weight:bold; color:#ef4444;">{toward_ai}</div>
        <div style="font-family:monospace; font-size:9px; text-transform:uppercase; letter-spacing:1px; color:#6b7280;">Toward AI</div>
      </div>
      <div style="flex:1; min-width:120px; background:#151a24; border:1px solid #1e2738; border-radius:6px; padding:12px; text-align:center;">
        <div style="font-size:22px; font-weight:bold; color:#22c55e;">{toward_real}</div>
        <div style="font-family:monospace; font-size:9px; text-transform:uppercase; letter-spacing:1px; color:#6b7280;">Toward Real</div>
      </div>
      <div style="flex:1; min-width:120px; background:#151a24; border:1px solid #1e2738; border-radius:6px; padding:12px; text-align:center;">
        <div style="font-size:22px; font-weight:bold; color:#6b7280;">{neutral}</div>
        <div style="font-family:monospace; font-size:9px; text-transform:uppercase; letter-spacing:1px; color:#6b7280;">Neutral</div>
      </div>
      <div style="flex:1; min-width:120px; background:#151a24; border:1px solid #1e2738; border-radius:6px; padding:12px; text-align:center;">
        <div style="font-size:22px; font-weight:bold; color:#9ca3af;">{len(evidence_list)}</div>
        <div style="font-family:monospace; font-size:9px; text-transform:uppercase; letter-spacing:1px; color:#6b7280;">Total Evidence</div>
      </div>
    </div>

    <!-- Evidence Ledger Table -->
    <div style="margin-bottom:24px;">
      <h3 style="font-family:monospace; font-size:12px; text-transform:uppercase; letter-spacing:2px; color:#6b7280; margin-bottom:12px; padding-bottom:8px; border-bottom:1px solid #1e2738;">
        Evidence Ledger
      </h3>
      <table style="width:100%; border-collapse:collapse; background:#151a24; border:1px solid #1e2738; border-radius:6px; overflow:hidden; font-size:12px;">
        <thead>
          <tr style="background:#1a1f2b; border-bottom:2px solid #1e2738;">
            <th style="padding:10px 12px; text-align:left; font-family:monospace; font-size:10px; text-transform:uppercase; letter-spacing:1px; color:#6b7280; font-weight:600;">Detector</th>
            <th style="padding:10px 12px; text-align:left; font-family:monospace; font-size:10px; text-transform:uppercase; letter-spacing:1px; color:#6b7280; font-weight:600;">Finding</th>
            <th style="padding:10px 12px; text-align:center; font-family:monospace; font-size:10px; text-transform:uppercase; letter-spacing:1px; color:#6b7280; font-weight:600;">Severity</th>
            <th style="padding:10px 12px; text-align:center; font-family:monospace; font-size:10px; text-transform:uppercase; letter-spacing:1px; color:#6b7280; font-weight:600;">Direction</th>
            <th style="padding:10px 12px; text-align:center; font-family:monospace; font-size:10px; text-transform:uppercase; letter-spacing:1px; color:#6b7280; font-weight:600;">Conf.</th>
          </tr>
        </thead>
        <tbody>
          {evidence_rows}
        </tbody>
      </table>
    </div>

    <!-- Timeline -->
    {timeline_html}

    <!-- Summary & Conclusion -->
    <div style="background:#151a24; border:1px solid #1e2738; border-radius:8px; padding:20px; margin-top:24px; border-left:4px solid #f59e0b;">
      <h3 style="font-family:monospace; font-size:12px; text-transform:uppercase; letter-spacing:2px; color:#6b7280; margin-bottom:12px; padding-bottom:8px; border-bottom:1px solid #1e2738;">
        Forensic Summary &amp; Conclusion
      </h3>
      <p style="font-size:13px; line-height:1.8; color:#d1d5db;">
        {html.escape(summary)}
      </p>
    </div>

    <!-- Disclaimer -->
    <div style="margin-top:24px; padding:16px; background:#0d111722; border:1px solid #1e273844; border-radius:6px;">
      <p style="font-family:monospace; font-size:9px; color:#4b5563; text-transform:uppercase; letter-spacing:1px; line-height:1.8; text-align:center;">
        DISCLAIMER: This forensic report is generated by an automated analysis system. Results are probabilistic
        and based on {len(evidence_list)} evidence features from {len(set(e.get('detector','') for e in evidence_list))} detector modules.
        This report does not constitute a legal determination, absolute proof, or expert testimony.
        Independent verification by qualified forensic analysts is recommended for legal proceedings.
      </p>
    </div>

    <!-- Print Button (hidden in print) -->
    <div class="no-print" style="text-align:center; margin-top:24px;">
      <button onclick="window.print()" style="
        font-family:monospace; font-size:11px; font-weight:bold; text-transform:uppercase;
        letter-spacing:2px; padding:10px 24px; border:1px solid #f59e0b; border-radius:4px;
        background:transparent; color:#f59e0b; cursor:pointer;
      ">
        Print / Save as PDF
      </button>
    </div>
  </div>
</body>
</html>"""

    return report_html
