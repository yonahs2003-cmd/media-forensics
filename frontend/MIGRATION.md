# Frontend Migration: Legacy HTML → Next.js

## Current Status

The project has **two co-existing frontends**:

| Frontend | Path | Status | Stack |
|---|---|---|---|
| **Legacy** | `frontend/index.html` + `app.js` + `style.css` | ✅ Complete, tested | Vanilla HTML/JS/CSS |
| **Next.js** | `frontend/next-app/` | 🚧 Partial | Next.js + Tailwind CSS |

## Why Migrate?

The legacy frontend is a single-file monolith (`app.js` = 857 lines). While functional, it lacks:
- Component reusability
- State management
- Proper routing (for future multi-page features)
- Build-time optimizations
- TypeScript support

## What's Migrated

The Next.js app has componentized versions of:
- ✅ `Sidebar.js` — Case history panel
- ✅ `ForensicGauge.js` — Radial AI likelihood gauge
- ✅ `EvidenceLedger.js` — Sorted evidence display
- ✅ `CanvasOverlay.js` — Heatmap/FFT/ELA canvas overlays
- ✅ `Timeline.js` — Event timeline visualization

## What's NOT Migrated

- ❌ Step-by-step loading indicator
- ❌ Demo data/report functionality
- ❌ Responsive mobile layout testing
- ❌ Visual parity verification against legacy UI

## Migration Completion Criteria

Before the legacy frontend can be removed:
1. All features in `app.js` must have Next.js equivalents
2. Visual parity confirmed via side-by-side screenshot comparison
3. All API interactions tested (upload, history, delete, load case)
4. `npm run build` produces a working static export
5. Backend serves the Next.js `out/` directory correctly

## How the Backend Serves Frontends

In `main.py`, the backend auto-detects which frontend to serve:
```python
# Tries Next.js static export first, falls back to legacy
FRONTEND_DIR = Path(__file__).parent.parent / "frontend" / "next-app" / "out"
if not (FRONTEND_DIR / "index.html").exists():
    # Falls back to legacy frontend/index.html
```

## Development

```bash
# Legacy (no build step)
# Just open frontend/index.html in a browser

# Next.js
cd frontend/next-app
npm install
npm run dev       # Development server on :3000
npm run build     # Static export to out/
```

## Decision

**The Next.js app is the target frontend.** The legacy HTML/JS frontend is maintained for backward compatibility until migration is complete, but new features should be added to the Next.js app.
