# Media Authenticity Engine — MVP v0.1

A working slice of the full roadmap: upload → metadata → frequency/ELA
forensics → evidence fusion → report, in the "evidence, not verdicts"
architecture from the project plan.

## What's real vs. placeholder

**Real and tested** (see `backend/test_pipeline.py` output):
- `detectors/metadata.py` — EXIF/file extraction, `no EXIF ≠ AI` handled correctly
- `detectors/frequency.py` — actual 2D FFT radial energy + block-DCT analysis
- `detectors/ela.py` — actual JPEG-recompression error-level analysis with hotspot grid
- `evidence/aggregator.py` — real fusion logic; separates **likelihood** from
  **confidence** and supports an explicit `inconclusive` verdict
- `main.py` — FastAPI app wiring it all together, one detector failing
  doesn't crash the report
- `frontend/index.html` — full report UI (gauge, evidence ledger, metadata
  panel, hotspot reticle), works standalone against demo data

**Explicitly placeholder** — `detectors/ai_model_placeholder.py` implements
the same `Detector` interface a real model will use, but its score comes
from a toy noise-residual heuristic, not a trained classifier. It's wired
in at low confidence (0.3) so it doesn't dominate the fusion. This is the
piece that needs a real labeled dataset + fine-tuning to become real
(see "Next steps").

Not built at all yet (roadmap phases 6-13 in your original plan): PRNU,
lighting analysis, face forensics, reverse-image search, video, audio,
public API, browser extension.

## Run it

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
# API now at http://localhost:8000, docs at http://localhost:8000/docs
```

Then open `frontend/index.html` directly in a browser (no build step
needed — it's a single static file). Drop an image on it, or click
"Load demo report" to see the UI without a running backend.

Sanity-check the detectors alone, no server:
```bash
cd backend
python3 test_pipeline.py
```

## Architecture

```
frontend/index.html          single-file report UI
backend/
  main.py                    FastAPI app, /analyze/image endpoint
  models.py                  response schema
  database.py                SQLite persistence layer for cases/reports
  detectors/
    base.py                  Detector interface + Evidence dataclass
    metadata.py               Phase 1
    frequency.py               Phase 4
    ela.py                      Phase 5 (support)
    ai_model_placeholder.py     Phase 2 — swap this out first
  evidence/
    aggregator.py             evidence fusion → verdict + likelihood + confidence
  tests/
    test_database.py          unit tests for the database layer
  test_pipeline.py            offline test harness
```

Adding a new detector (PRNU, lighting, face, ...) means: implement
`Detector.analyze() -> list[Evidence]`, add it to the `DETECTORS` list
in `main.py`, and optionally add a reliability weight in
`DETECTOR_RELIABILITY` in `aggregator.py`. Nothing else changes.

## Environment configuration

Copy `.env.example` to `.env` and edit values as needed. All variables
are optional — the engine runs with sensible defaults.

Key variables:
- `API_KEY` — protect destructive endpoints with an API key (recommended
  for any non-local deployment)
- `SECURE_MODE` — defaults to `true`; prevents automatic upload of user
  images to external services for reverse image search
- `LOG_LEVEL` — control logging verbosity (`DEBUG`, `INFO`, `WARNING`)
- `UPLOAD_MAX_AGE_DAYS` — auto-cleanup of uploaded files (default: 30 days)

See `.env.example` for the full list including database and CORS settings.

## Docker

```bash
# Build and run (SQLite mode, default)
docker build -t media-forensics .
docker run -p 8000:8000 media-forensics

# Or use Docker Compose
docker compose up

# With PostgreSQL
docker compose --profile postgres up
```

## Frontend

There are two frontends. **The Next.js app is the target**; the legacy
HTML/JS frontend is maintained for backward compatibility.

| Frontend | Path | Status |
|---|---|---|
| Legacy | `frontend/index.html` | ✅ Complete |
| Next.js | `frontend/next-app/` | 🚧 In progress |

See `frontend/MIGRATION.md` for migration status and completion criteria.

## Next steps, in priority order

1. **Replace the placeholder AI detector.** Fine-tune EfficientNet or
   ConvNeXt on a real/AI image dataset, split by generator (train on
   generators A-C, test on D-E per your plan section 8) so it measures
   generalization, not memorization of one generator's artifacts.
2. **Calibrate `DETECTOR_RELIABILITY` and severity weights** in
   `aggregator.py` against a labeled evaluation set (plan section 23) —
   right now they're reasonable-looking numbers, not measured ones.
3. **Build the evaluation harness** (plan section 23-24): a private
   test set with real/AI/edited/screenshot/compressed images, tracked
   accuracy/precision/recall/F1/ROC-AUC, plus adversarial round-trips
   (resize → JPEG → crop → reupload).
4. **Grad-CAM heatmap** once a real trained model exists — the frontend
   reticle overlay is already wired to render region-level flags, it
   just needs coordinates from something other than the ELA hotspot grid.
5. Only after that: PRNU, lighting, face forensics, reverse-image,
   video, audio, public API, browser extension — in that order, per
   your original roadmap.

## Honest limitations of this MVP

- The frequency/ELA thresholds are illustrative starting points, not
  calibrated against real data — see plan section 8 & 23 for why that
  matters.
- ELA is skipped for PNGs (by design — it's a JPEG-recompression
  technique and would be misleading on lossless sources).
