# Implementation Plan — Database Persistence (SQLite)

We will implement database persistence to store cases, media metadata, detector evidence findings, and ELA/region hotspots using SQLite. This directly maps to Phase 5 / Section 22 of the design document and adds key case-retrieval features.

---

## Proposed Changes

### Backend Components

#### [NEW] [database.py](file:///c:/Users/yonah/OneDrive/Desktop/PG/media-forensics/backend/database.py)
Create a helper module to handle:
- SQLite connection management
- Schema initialization (tables: `cases`, `media`, `metadata`, `detector_results`, `regions` matching the design specification)
- Save transaction: saving a full `ForensicReport` and file metadata in a single atomic transaction
- Query functions: listing all past cases (`GET /cases`), and loading a full case record by ID

#### [MODIFY] [main.py](file:///c:/Users/yonah/OneDrive/Desktop/PG/media-forensics/backend/main.py)
- Call database initialization on startup
- Update `POST /analyze/image` to generate a database entry for the case and save the results
- Add `GET /cases` endpoint to list past cases (ID, filename, verdict, timestamp, likelihood)
- Add `GET /cases/{case_id}` endpoint to fetch the full detailed JSON report of a past case

---

### Frontend Components

#### [MODIFY] [index.html](file:///c:/Users/yonah/OneDrive/Desktop/PG/media-forensics/frontend/index.html)
- Add a "Case History" panel or sidebar to show previous runs (case ID, date, verdict)
- Link clicking a case in the history list to fetch and render that case's report

#### [MODIFY] [style.css](file:///c:/Users/yonah/OneDrive/Desktop/PG/media-forensics/frontend/style.css)
- Style the Sidebar layout / Case History drawer
- Style hover states and list item status tags (AI = red border, Real = green, etc.)

#### [MODIFY] [app.js](file:///c:/Users/yonah/OneDrive/Desktop/PG/media-forensics/frontend/app.js)
- Fetch and display the list of past cases on page load
- Update dropzone handle to reload history list upon a new analysis
- Implement case fetching from history item selection

---

## Verification Plan

### Automated Verification
Run the existing and new test suites:
- Create `tests/test_database.py` to test saving and loading case data
- Check that FastAPI startup correctly creates `forensics.db` SQLite database file
- Run tests via `python tests/test_database.py` and ensure they pass

### Manual Verification
1. Run `python -m uvicorn main:app --reload`
2. Open `index.html` in browser
3. Upload 1-2 different test images and verify they show up in the "Case History" sidebar
4. Click between the case history list items to load and switch between past reports
5. Reload the browser and verify the history persists
