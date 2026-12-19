# Roadmap & Execution Tracker (`continue.md`)

This document tracks every planned forensic upgrade, why it is needed, what is verified so far, and exact step-by-step execution status (done strictly one by one).

---

## Verified Baseline State (`Commit 0da266b`)

- **Core Pipeline:** 11 detectors + FastAPI gateway + 4-worker pool + 5-table relational store + Next.js UI + Chrome MV3 extension.
- **Completed Scientific Discoveries (`1–5`):**
  1. **Cross-Axis JPEG Edit Collapse:** Un-zigzagged ISO/IEC 10918-1 DQT tables + header-normalized DCT monotonicity + 3-tier hierarchical arbitration (`19 -> 2` clean false edits; JPEG Q30–Q80 `90.0%–91.7%`).
  2. **Low-Pass Frequency-Shortcut Illusion:** Blind 2D-FFT azimuthal cutoff guard (`LP_Det`, `96.7%` detection) + `0.25x` physical attenuation + leak-free `v4.0-multideg-224px` fine-tuning (`Resize 50%` & `Blur 1.5` up from `53.3%–58.3%` to `90.0%`).
  3. **Global Histogram Masking in Localized Splices:** 5-ROI Spatial Quadrant DCT divergence (`Splice Q55->PNG->Q92` jumped `0.0% -> 80.0%`; overall `N=100` manipulation recall `85.0%`, `0` false AI).
  4. **Artwork Domain Boundary (`N=293`):** Zero-shot held-out art boundary quantified at `61.8%` overall (`29.0%` strict human art authentic).
  5. **Bilateral PRNU Edge-Leakage & Bayer CFA Coupling:** Mihçak multi-window Wiener + smooth midtone masking + Cross-Channel Bayer CFA Coupling (`prnu` jumped `52.20% -> 59.80%`, `0.8000` HighRes Bayer AUC, `w/o DL` `50.00% -> 58.60%`, runtime `164.5 -> 92.5 ms`, full fusion reached **`95.00%` Binary / `95.09%` F1 / `94.20%` Strict** on `N=500`; all 9 stress channels `N=540` hit **`90.0%–95.0%`**; **`91 passed in 17.16s`** + **`19/19`** standalone aggregator checks).

---

## Remaining Gaps to Solve (One By One)

1. **Gap 1 — Screenshot Content Blindness & Abstention Trap:**
   - Currently, screenshot filenames trigger a `<= 0.30` neural confidence cap and `0.35x` physical scaling in `aggregator.py`, routing almost all screenshots straight to `inconclusive`, while UI status bars/borders corrupt naive Patch-TTA crops.
2. **Gap 2 — Out-of-Domain Non-Photographic Art & High-Level Style Shifts (`61.8%`):**
   - Brushstroke textures violate physical silicon/Bayer priors (`Discovery 4`), requiring a style-robust semantic representation head paired with `v5.0` compositor + art training.
3. **Gap 3 — Lossless Pure-PNG Splicing & C2PA Provenance Container Screening:**
   - `Q55->PNG->Q92` splices are caught (`80.0%`), whereas pure **lossless PNG-to-PNG** splices leave no JPEG quantization header; additionally, `metadata.py` does not yet scan JUMBF/C2PA boxes (`APP11` / `caBX` / `c2pa`).
4. **Gap 4 — Live In-The-Wild Social Platform Round-Trips:**
   - Current stress tests (`N=540`) use PIL/OpenCV simulations rather than genuine uploads downloaded from WhatsApp, Instagram, Telegram, and X servers.

---

## Step-by-Step Execution Queue

### Step 1: Screenshot Viewport Isolation & Compositor-Aware Detection (`DONE — 90.83% Strict / 95.00% Binary / 0.9303 AUC`)
- [x] **1.1 Environment & Dataset Inventory:** Verified local `.venv` packages (`torch 2.13.0`, `timm 1.0.28`, `torchvision 0.28.0`, `cv2`, `scipy`) and datasets (`multigen`, `highres`, `kaggle_ai_vs_real`, `cifake`).
- [x] **1.2 Viewport Content Cropper (`ai_model.py`):** Implemented `_isolate_content_viewport` with middle-slice horizontal detection, UI-widget row scanning, rectangle step-boundary guard, and `has_ui_chrome` classifier (`100.0%` isolation / `0.983` Mean IoU on framed train screenshots; `0.62%` border crop / `0.21%` UI-chrome flag on `N=480` unframed images).
- [x] **1.3 Screenshot Compositor Fusion Routing (`aggregator.py` + `ai_model.py`):** Muted camera physics (`prnu`, `frequency`, `noise_residual` skipped) and attenuated UI-chrome editing triggers (`copy_move`, `lighting`, `ela` `* 0.15`) on screenshots (`platform == "Screenshot"` OR `screenshot_viewport_isolated`), added compositor-scale multi-FOV TTA countering display DPI zooming, and calibrated screenshot confidence curves.
- [x] **1.4 Held-Out Screenshot Benchmark (`N=120`, `test` splits only) & Unit Tests:** Lifted full 11-detector **Strict 4-Regime Accuracy** from **`16.67%` -> `90.83%`** (`+74.16%`), **Binary AI-vs-NonAI** from **`50.00%` -> `95.00%`** (`AUC 0.6183 -> 0.9303`), `FalseAI` **`14 -> 1`**, `AI Recall` **`23.3% -> 91.7%`** (`tight_snip_dpi 100.0%`, `named:True 95.0%`, `named:False 86.7% Strict / 93.3% Binary`). Additional UI-compositor transform exposure will fold into Step 2's unified curriculum.

### Step 2: Dual-Stream Semantic / Art Generalization (`DONE — Art OOD 61.8% -> 73.4% | Screenshots 92.50% Strict`)
- [x] **2.1 Offline Dual-Stream Semantic Adapter (`ai_model.py` + `aggregator.py`):** Built `DualStreamForensicModel` combining fine-tuned forensic texture Stream A with frozen locally cached ImageNet `efficientnet_b0.ra_in1k` Stream B (`100%` offline, zero network calls, `565.1 ms/img` 4-worker wall time), plus calibrated `art_head` (`PhotoFPR = 1.59% @ tau=0.90`) routing `artwork_domain_detected` to Multi-FOV scale evaluation and attenuating camera silicon priors (`prnu`, `noise_residual`, `frequency` `* 0.20`).
- [x] **2.2 Curated Balanced Art + Compositor Curriculum (`v5.0-dualstream-224px`):** Trained strictly on leak-free train splits (`multigen/train`, `highres/train`, first-70% `kaggle_ai_vs_real`). Held-out `N=293` Art OOD rose **`61.8% -> 73.4%`** (`RealArt` strict `Auth` nearly doubled **`29.0% -> 55.7%`**, `NonAI` **`51.1% -> 78.6%`**, `AiArtData 69.1%`); `N=120` Screenshots improved further to **`92.50% Strict / 95.83% Binary / 0.9611 AUC / 0/60 FalseAI`**; `N=540` stress mean rose **`91.30% -> 92.04%`** (`blur_15 88.3%`); `N=500` clean reached higher AUC (`0.9614` vs `0.9602`) & lower FPR (`5.20%` vs `6.80%`, `94.78%` Prec, `94.60%` BinAcc).

### Step 3: C2PA JUMBF Container Screening & Pure-PNG Local Splice Detector (`DONE — C2PA Binary + Pure-PNG 55% Edited / 60% Seam-Tag | N=120 82.5%`)
- [x] **3.1 Zero-Dependency JUMBF / C2PA Scanner (`metadata.py`):** Implemented `_extract_c2pa_chunks` & `_scan_c2pa_jumbf` parsing JPEG `APP11` (`0xFF 0xEB`), PNG `caBX` / `iTXt`, and ISO/RIFF JUMBF containers for `trainedAlgorithmicMedia`, `digitalCapture`, and `c2pa.actions`/`edited` assertions (explicitly flagging `cryptographic_signature_verified: False` when offline without `c2pa-python`). Verified with synthetic binary PNG `caBX` & JPEG `APP11` unit tests.
- [x] **3.2 Pure-PNG Lossless Spatial Splice Detector (`noise_residual.py`):** Validated `PartnerConfirmed4` closed-rectangle 1px razor-seam boundary detector (`_detect_lossless_splice_seam`, `box_score >= 0.24`, matte-frame std guard) strictly on `N=300` clean vs `N=80` train splices (`0.33%` Train FP). On held-out `N=120` Manipulated Suite: `Pure-PNG Lossless Splice` hit **`55.0%` Edited (`60.0%` seam tags)**, original 5-suite `N=100` reached **`88.0%`** (`82.5%` overall `N=120`, `0` false AI), while `N=500` clean held `Ed = 3` (`0.6%`), `BinAcc = 94.40%`, `FPR = 5.20%`, **`AUC = 0.9614`**.

### Step 4: Final Full Verification, Paper Update & GitHub Sync (`DONE`)
- [x] **4.1 Full Benchmarks & Unit Tests:** Verified `102 passed in 16.17s` (`pytest` across `test_detectors.py`, `test_aggregator.py`, `test_database.py`) + `22/22` standalone `test_aggregator.py` checks, alongside held-out suites `N=500` clean (`94.40%` BinAcc / `0.9614` AUC / `93.80%` Strict), `N=540` stress (`92.04%` mean), `N=120` Manipulated/PNG (`82.5%`), `N=120` Screenshots (`92.50%` Strict / `95.83%` Bin / `0.9611` AUC), and `N=293` Art OOD (`73.4%`) = **`1,573` total held-out evaluations**.
- [x] **4.2 Update Artifacts:** Regenerated all 10 publication figures (`ieee_paper/figures/fig1..fig10.pdf`), updated `ieee_paper/main.tex` (compiled cleanly to `ieee_paper/main.pdf` via `tectonic.exe` across `13` IEEE pages; passing `audit_tex.py` with zero errors/buzzwords and `5-table` schema alignment), evaluated external SOTA baselines (`CNNDetection` & `UniversalFakeDetect` across `1,453` images), prepared `scratch/eval_social_live.py`, updated `understand.md`, `prnu_guide.pdf`, and `continue.md`; synced to `origin/main`.

### Step 5: Live Social-Platform Round-Trip Verification (`USER / FIELD PROTOCOL`)
- [ ] **5.1 Live Collect & Test:** Send `20 Real + 20 AI` test images through real WhatsApp (Standard & HD), Instagram, Telegram, and X/Twitter accounts, download them into `data/social_live/<platform>/`, and execute an evaluation pass to validate in-the-wild accuracy beyond simulated codecs.

---

## Execution Log
- `2026-12-10`: Completed **Step 1** (`_isolate_content_viewport` + compositor-scale multi-FOV TTA + UI-chrome routing). Full 11-detector Screenshot Benchmark (`N=120`) jumped **`16.67% -> 90.83% Strict`**, **`50.00% -> 95.00% Binary`**, **`AUC 0.6183 -> 0.9303`**, **`FalseAI 14/60 -> 1/60`**. Started **Step 2 (Art OOD Dual-Stream Generalization)**.
- `2026-12-10`: Completed **Step 2** (`v5.0-dualstream-224px` + `artwork_domain_detected` routing). Held-out `N=293` Art OOD rose **`61.8% -> 73.4%`** (`RealArt Auth 29.0% -> 55.7%`, `NonAI 51.1% -> 78.6%`), `N=120` Screenshots climbed to **`92.50% Strict / 95.83% Binary / 0.9611 AUC / 0/60 FalseAI`**, `N=540` stress mean rose to **`92.04%`**, `N=500` clean reached `0.9614 AUC / 5.20% FPR / 94.60% BinAcc` (`565.1 ms/img`). Started **Step 3 (C2PA JUMBF Scanner & Pure-PNG Local Splice Detector)**.
- `2026-12-10`: Completed **Step 3** (zero-dependency C2PA JUMBF scanner in `metadata.py` + `PartnerConfirmed4` pure-PNG lossless splice detector in `noise_residual.py`). Unit tests **`102 passed in 15.06s`**; Manipulated Suite `N=120` **`82.5%`** (`Pure-PNG 55% Edited / 60% seam-tag`, original 5-suite `N=100` `88.0%`); `N=500` clean **`94.40% BinAcc / 0.9614 AUC / 5.20% FPR / Ed=3 / 572.2 ms/img`**.
- `2026-12-10`: Completed **Step 4** (regenerated `fig1..fig9.pdf`, updated `understand.md`, `prnu_guide.pdf`, `ieee_paper/main.tex` covering all 8 discoveries across `1,573` held-out images; `102` pytest + `22` aggregator tests passing; `audit_tex.py` clean with `0` errors). Ready for optional live social round-trip field testing in Step 5.
- `2026-12-19`: Polished IEEE submission readiness (Items `1`, `2`, `4`): fixed `"six-table"` -> `"five-table"` schema count matching `backend/database.py` across `main.tex`, `fig1`, `fig2`, and `continue.md`; ran paired external SOTA baselines (**`Wang '20 CNNDetection`**: `50.20%` N=500, `49.81%` stress, `51.67%` screens, `45.39%` art; **`Ojha '23 UniversalFakeDetect`**: `50.60%` N=500, `49.44%` stress, `50.00%` screens, `54.95%` art; `0%` tampering); added ready Step 5 script `scratch/eval_social_live.py`; compiled **`ieee_paper/main.pdf`** (`13` pages, `820.1 KiB`) via Tectonic `0.17.0` and visually verified all equations and figures.
