# Everything You Need to Understand: Empirical Failure Repairs & Custom System Innovations (D1–D8)

This guide explains in plain, honest language **what was broken**, **which fixes use existing textbook physics vs. which mechanisms are genuinely original system innovations built in this project**, and **the verified before-vs.-after benchmark proof across 1,573 held-out images**.

---

## 1. The Big Picture in 60 Seconds

Think of this system as an **evidence-driven digital forensics team of 11 specialists**, not a single black-box AI classifier:
- **1 Deep Learning Specialist** (`EfficientNet-B0 DualStream v5.0-dualstream-224px` with Viewport Isolation, Native-Patch / Compositor Multi-FOV TTA, `Q=90` Guard, Stream B Art Domain Router, and Grad-CAM).
- **10 Classical Physics & Structure Specialists:** **Mihçak-Bayer `PRNU` sensor physics**, `2D-FFT` azimuthal spectrum & low-pass cutoff guard, `JPEG` header/DQT & 5-ROI quadrant splicing forensics, Error Level Analysis (`ELA`), spatial noise residual kurtosis/CV + `PartnerConfirmed4` pure-PNG razor-box seam engine, `16x16` block-DCT copy-move clustering, Sobel lighting gradients, `YuNet` facial boundary geometry, perceptual hashing (`pHash/dHash`), and `EXIF/PNG` + binary `C2PA JUMBF` provenance scanning.
- **1 Central Judge (`aggregator.py`):** Weighs all 11 reports with domain/channel routing (`Screenshot` physics mute + UI `0.15x`, `Artwork` `0.20x`, `Messaging` `0.60x`, `Low-Pass` `0.25x`) and decides cleanly among **4 forensic regimes**:
  1. `likely_ai_generated` (AI-synthesized)
  2. `likely_authentic` (Real camera photo, artwork, or clean capture — unedited)
  3. `likely_edited` (Modified, spliced, cloned, or editor-resaved image)
  4. `inconclusive` (Insufficient or conflicting reliable proof — refuses to guess)

### Honest Distinction: What Already Existed vs. What Is Original Engineered Work (`D1–D8`)
By stress-testing our multi-detector pipeline across **1,573 held-out images** ($500$ clean + $540$ social/blur/resize perturbations + $120$ manipulated/pure-PNG splices + $293$ non-photographic artworks + $120$ display-compositor screenshots), we resolved **eight empirical bottlenecks**—falling clearly into two honest categories:
- **Baseline Bug Repairs & Classical Theory Integrations (NOT world-first discoveries):** fixing zig-zag DQT order (`ISO/IEC 10918-1` + `Bianchi 2012` DCT) + Hierarchical Arbitration in `D1`, quantifying the known `N=293` art sensor gap in `D4`, curing OpenCV bilateral edge leakage via classical Mihçak Wiener (`1999`) + Chen PRNU (`2008`) + Bayer CFA coupling in `D5`, and parsing the open `C2PA JUMBF` spec (`APP11`/`caBX`) in `D8`.
- **Original System Control Mechanisms & Custom Heuristics (Built Specifically in This Project):** Blind 2D-FFT low-pass gating (`D2` `LP_Det`), lightweight 5-ROI quadrant DCT divergence (`D3`), filename-agnostic 3-stage screenshot viewport isolation + Multi-FOV routing (`D6`), Frozen Stream-B `DualStream v5.0` artwork router (`D7`), `PartnerConfirmed4` pure-PNG 1px razor-seam closure (`D8`), and context-aware hierarchical 4-regime arbitration (`aggregator.py`).

1. **D1 [Bug Repair + Hierarchical Arbitration] — Cross-Axis JPEG Edit Collapse:** Strong AI detectors collapsed to **50.0% binary accuracy (0.0%–3.3% strict authenticity)** on ordinary single-compressed JPEGs due to zig-zag DQT byte misalignment, raw DCT periodicity false alarms, duplicate `"editing_software"` tags, and uncalibrated edit overrides.
2. **D2 [Original Mechanism] — Low-Pass Frequency-Shortcut Illusion:** Even after fixing JPEG compression (Stage 1), **50% downscaled and Gaussian-blurred ($\sigma=1.5$) real camera photos collapsed to 16.7%–23.3% authentic recall** because clean-trained CNNs use missing high frequencies as a shortcut for "AI-generated," while silent FFT/PRNU/Noise detectors reinforce the mistake.
3. **D3 [Custom Heuristic] — Global Histogram Masking in Localized Splices:** Full-image double-JPEG forensics scored **0.0% (0/20)** on small re-saved foreground splices (`Q=55` object pasted into `PNG -> Q=92`), because the clean background drowned out localized double-compression teeth.
4. **D4 [Empirical OOD Boundary] — Non-Photographic Art Sensor Boundary:** Zero-shot evaluation on **293 held-out paintings/artworks** exposed a **61.8%** ceiling (`29.0%` strict human art accuracy), proving that camera PRNU & Bayer CFA physics break down on hand-painted brush strokes without explicit artwork domain routing.
5. **D5 [Bug Repair + Classic Hybrid] — Bilateral PRNU Edge-Leakage Collapse & Cross-Channel Bayer CFA Coupling:** When `PyWavelets` was missing on Windows `.venv`, `prnu.py` fell back to OpenCV bilateral filtering (`d=7`), leaking scene textures into residual `W` (`prnu_energy` exploded 50×–400× to **`0.144–0.207`**) and causing `prnu_presence` to fire **`toward_ai` 0 times out of 500** (`52.20%` Acc, `0.5246` AUC). Replacing bilateral smoothing with classical **Mihçak multi-window Wiener filtering** + adding **Cross-Channel Bayer CFA & Chromatic-Luminance Coupling** (`rho(W_R, W_G)`, `R_CFA`, `R_C/Y`) raised standalone PRNU to **`59.80%` Acc (`61.42%` F1, `0.8000` HighRes Bayer AUC)**, lifted non-neural ablation (`w/o Deep Learning`) from **`50.00% -> 58.40%` (`0.79% -> 46.94%` F1)**, and cut PRNU runtime nearly in half (`164.5 ms -> 91.95 ms`).
6. **D6 [Original System Mechanism] — OS/App UI Chrome Poisoning & Compositor DPI Distortion on Screenshots (`N=120`):** Relying on filenames (`Screenshot_...`) scored **`0.0%`** on adversarially renamed screenshots (`upload_...`), while browser bars triggered false `copy_move`/`lighting`/`ela` edits and `224x224` DPI smooth-upscaling collapsed overall screenshot triage to **`16.67%` Strict / `50.00%` Binary / `0.6183` AUC (`14/60` false AI, `46/60` missed AI)**. Blind UI-border & widget-row viewport isolation (`_isolate_content_viewport`, `60/60` framed screenshots @ `0.983` Mean IoU) + compositor Multi-FOV TTA + muting non-diagnostic silicon physics raised screenshots to **`92.50%` Strict, `95.83%` Binary, `0.9611` AUC, `0/60` false AI** (including **`90.0%` Strict / `93.3%` Binary** when filenames are adversarial!).
7. **D7 [Original Domain Architecture] — Frozen Semantic Dual-Stream Art Domain Router (`DualStream v5.0`):** Rather than blending immature semantic logits with forensic logits (which hurt blurred photos), freezing an ImageNet-pretrained `efficientnet_b0.ra_in1k` **Stream B** with a converged `art_head` (`1.59%` photo FPR / `70.00%` art TPR @ `tau_art = 0.90`) creates a clean **Semantic Artwork Router** (`artwork_domain_detected`) that switches TTA to Multi-FOV crops and attenuates camera-silicon physics (`0.20x`) while keeping un-damped **Stream A** at peak forensic sensitivity. Held-out Art OOD (`N=293`) jumped **`61.8% -> 73.4%` (`+11.6 pp`)**, pushing human art authentic routing **`29.0% -> 55.7%`** and non-AI exclusion **`51.1% -> 78.6%`**.
8. **D8 [Standard Parser + Custom Heuristic] — Binary C2PA JUMBF Provenance & Closed-Box Pure-PNG Razor-Seam Splicing (`N=120`):** Generative tools and camera workflows embed C2PA JUMBF manifests inside binary `APP11` (`0xFF 0xEB`), PNG `caBX`, and ISO/RIFF boxes invisible to standard EXIF, while pure-PNG lossless composites contain zero JPEG teeth or ELA signal (`0.0%` before Step 3). Adding a zero-dependency C2PA JUMBF parser plus our custom `PartnerConfirmed4` 1px rectangular razor-seam detector (`rect_edges >= 4 & box_score >= 0.24`) lifted sharp pure-PNG splice detection **`0.0% -> 55.0%` (`60.0%` seam tags)**, boosted Copy-Move Clone **`85.0% -> 100.0%`**, and lifted overall manipulation triage across 120 images to **`82.5%` (`88.0%` on the 5-type suite, `0/120` false AI)**.

---

## 2. Deep Dive Into All Eight Discoveries & How We Solved Them

### Discovery 1 & Cure: Cross-Axis JPEG Collapse -> Header-Normalized DQT & Hierarchical Fusion
**Where:** [`backend/detectors/jpeg_forensics.py`](file:///C:/Users/yonah/OneDrive/Desktop/PG/media-forensics/backend/detectors/jpeg_forensics.py) and [`backend/evidence/aggregator.py`](file:///C:/Users/yonah/OneDrive/Desktop/PG/media-forensics/backend/evidence/aggregator.py).
- **Root failure:** Un-aligned DQT bytes read in ISO zig-zag order + pixel DCT periodicity + duplicate `"editing_software"` tags + uncalibrated edit overrides collapsed JPEGs to `50.0%` binary (`0%–3.3%` strict) and triggered `19/500` clean false edits.
- **Cure:** ISO/IEC 10918-1 DQT un-zigzagging, header-normalized DCT monotonicity (`_dct_header_monotonicity`), no duplicate software tag, and 3-tier hierarchical origin-vs.-tamper arbitration (`_HARD_TAMPER_FINDINGS` vs `_SOFT_EDITING_FINDINGS` + `L_AI >= 65%` guard).
- **Result:** Clean false edits cut `19 -> 3 (-84.2%)`; compressed JPEG accuracy holds **`91.7%–93.3%`** across `Q=30..80`, WhatsApp, and Double-JPEG.

### Discovery 2 & Cure: The Low-Pass Frequency-Shortcut Illusion -> Blind Spectral Cutoff Guard + Multi-Degradation Backbone
**Where:** [`backend/detectors/frequency.py`](file:///C:/Users/yonah/OneDrive/Desktop/PG/media-forensics/backend/detectors/frequency.py), [`backend/evidence/aggregator.py`](file:///C:/Users/yonah/OneDrive/Desktop/PG/media-forensics/backend/evidence/aggregator.py), and [`backend/training/train_v4.py`](file:///C:/Users/yonah/OneDrive/Desktop/PG/media-forensics/backend/training/train_v4.py).
- **Root failure:** Blurred/downscaled camera images lose high-frequency energy, fooling Stage 1's clean-trained CNN (`Blur 1.5` = `55.0%`, `Resize 50%` = `60.0%`, authentic camera `16.7%–23.3%`).
- **Cure:** Blind azimuthal cutoff `_azimuthal_spectral_cutoff` catches `58/60 (96.7%)` of blurred/resized runs (`0/60` on clean/JPEG-Q30 channels, `2.2%` on clean `N=500`), triggering `0.25x` attenuation on `frequency`, `noise_residual`, and `prnu`, paired with leak-free multi-degradation fine-tuning (`3,673` train / `408` val -> inherited into `v5.0` Stream A).
- **Result:** `Resize 50%` jumped **`58.3% -> 91.7%`** and `Blur 1.5` jumped **`53.3% -> 88.3%`**, reaching a **`92.04%`** mean across all 9 stress conditions.

### Discovery 3 & Cure: Global Masking in Localized Splices -> 5-ROI Spatial Quadrant DCT Divergence
**Where:** [`backend/detectors/jpeg_forensics.py`](file:///C:/Users/yonah/OneDrive/Desktop/PG/media-forensics/backend/detectors/jpeg_forensics.py) (`_dct_spatial_splice_divergence`).
- **Root failure:** A small `Q=55` spliced patch pasted into an unedited `PNG -> Q=92` frame was masked by whole-image averaging (`0/20 = 0.0%` detection).
- **Cure:** Evaluates `_dct_header_monotonicity(..., min_hist_sum=20)` across 5 regions (full + 4 quadrants; fires high-severity `splicing_detected` when `q_max > 0.45 and q_spread > 0.28`).
- **Result:** `Splice (Q55->PNG->Q92)` surged `0.0% -> 80.0% (16/20)`, and `Splice (PNG->Q65->Q85)` holds `85.0% (17/20)`.

### Discovery 4 & Discovery 7: Non-Photographic Art Boundary (`N=293`) -> `DualStream v5.0` Semantic Art Router
**Where:** [`backend/detectors/ai_model.py`](file:///C:/Users/yonah/OneDrive/Desktop/PG/media-forensics/backend/detectors/ai_model.py) (`DualStreamForensicModel`, `_tta_predict_with_domain`) and [`backend/evidence/aggregator.py`](file:///C:/Users/yonah/OneDrive/Desktop/PG/media-forensics/backend/evidence/aggregator.py) (`is_artwork`).
- **Root failure (Discovery 4):** Zero-shot on held-out Kaggle Art (`131` human art vs. `162` AI art) hit a **`61.8%`** ceiling (`29.0%` strict authentic, `51.1%` non-AI exclusion) because hand paintings lack silicon PRNU and Bayer CFA correlations.
- **Cure (Discovery 7):** Built `v5.0-dualstream-224px`:
  1. **Stream A** initializes from `v4.0` multi-degradation forensic weights (`tex_head` kept un-damped for peak crisp-texture sensitivity).
  2. **Stream B** uses frozen ImageNet-pretrained `efficientnet_b0.ra_in1k` + a converged `art_head` (`PhotoFPR = 1.59%`, `ArtTPR = 70.00%` @ `tau_art = 0.90`).
  3. When `p_art >= 0.85`, inference switches to **Multi-FOV scaling** (`0.78x–0.88x` vs brittle 1:1 `224px` brushstroke patches); when `p_art >= 0.90`, `artwork_domain_detected` instructs `aggregator.py` to attenuate `frequency`, `noise_residual`, and `prnu` by **`0.20x`**.
- **Result:** Held-out Art OOD (`N=293`) jumped **`61.8% -> 73.4%` (`+11.6 pp`)**: human authentic routing nearly doubled **`29.0% -> 55.7%` (`73/131`)** and human non-AI exclusion rose **`51.1% -> 78.6%` (`103/131`)**, without hurting clean photo ROC-AUC (`0.9614`, up from `0.9602`).

### Discovery 5 & Cure: Bilateral PRNU Edge-Leakage & Cross-Channel Bayer CFA Coupling
**Where:** [`backend/detectors/prnu.py`](file:///C:/Users/yonah/OneDrive/Desktop/PG/media-forensics/backend/detectors/prnu.py) (`_mihcak_wiener_residual`, `_low_gradient_mask`, `_analyze_bayer_channel_coupling`).
- **Root failure:** Without `PyWavelets`, `_bilateral_denoise` left scene edges inside residual `W`, inflating `prnu_energy` to `0.144–0.207` vs `0.0005–0.003` wavelet bounds (`toward_ai = 0/500`, `52.20%` Acc) while discarding RGB color-channel physics.
- **Cure:** Replaced bilateral fallback with **Mihçak multi-window Wiener filtering** (`w in {3,5,7}` minimum local variance + Chen row/column zero-mean cleanup) restricted to low-gradient midtones (`gmag <= p45`, `15 <= I <= 240`), plus **Cross-Channel Bayer CFA & Chromatic-Luminance Coupling (`prnu_bayer_channel_coupling`)**: checks `rho(W_R, W_G)`, `R_CFA = std(W_G - 0.5*(W_R+W_B)) / std(W_gray)`, and non-JPEG `chroma_y = (std(W_Cr)+std(W_Cb))/(2*std(W_Y))`.
- **Result:** Standalone PRNU jumped **`52.20% -> 59.80%` Acc (`48.38% -> 61.42%` F1, `0.5246 -> 0.6169` AUC; continuous `p_bayer = 0.8000` HighRes AUC)**, PRNU CPU runtime fell **`164.5 ms -> 91.95 ms`**, and non-neural ablation (`w/o ai_model`) jumped **`50.00% -> 58.40%` (`0.79% -> 46.94%` F1, `0.6261` AUC)**.

### Discovery 6 & Cure: Blind Screenshot Viewport Isolation & Compositor-Scale Routing (`N=120`)
**Where:** [`backend/detectors/ai_model.py`](file:///C:/Users/yonah/OneDrive/Desktop/PG/media-forensics/backend/detectors/ai_model.py) (`_isolate_content_viewport`, `_find_ui_vertical_cut`, Multi-FOV TTA) and [`backend/evidence/aggregator.py`](file:///C:/Users/yonah/OneDrive/Desktop/PG/media-forensics/backend/evidence/aggregator.py) (`is_screenshot`).
- **Root failure:** Filename heuristics broke completely (`0.0%`) on adversarially renamed screenshots, OS/browser chrome borders triggered false editing alarms, and DPI compositor scaling broke `224x224` 1:1 patch statistics (`16.67%` Strict, `50.00%` Binary, `0.6183` AUC, `14/60` false AI).
- **Cure:**
  1. **Blind Viewport Isolation:** 3-stage pixel detector trims uniform OS margins, isolates dominant vertical split-pane app chrome (`ui_widget_rows >= 6`), and extracts the inner visual canvas (`60/60 = 100.0%` framed train screenshots isolated @ `0.983` Mean IoU, `<=0.62%` clean photo trims).
  2. **Compositor Multi-FOV TTA & Uncapped Screen Confidence:** Replaces brittle 1:1 `224px` crops with multi-scale FOV crops (`0.78x–0.88x` of min side) and removes the artificial `<= 0.30` confidence cap when visual chrome is isolated.
  3. **Physics Mute:** `aggregator.py` skips non-diagnostic camera silicon detectors (`frequency`, `noise_residual`, `prnu` skipped) and attenuates UI chrome editing artifacts (`copy_move`, `lighting`, `ela *= 0.15`).
- **Result:** Held-out `N=120` Screenshot Suite surged **`16.67% -> 92.50%` Strict, `50.00% -> 95.83%` Binary, `0.6183 -> 0.9611` AUC, `0/60` FalseAI** (`95.0%/98.3%` named; **`90.0%/93.3%`** when renamed adversarially).

### Discovery 8 & Cure: Binary C2PA JUMBF Scanning & `PartnerConfirmed4` Pure-PNG Seam Detection (`N=120`)
**Where:** [`backend/detectors/metadata.py`](file:///C:/Users/yonah/OneDrive/Desktop/PG/media-forensics/backend/detectors/metadata.py) (`_extract_c2pa_chunks`, `_scan_c2pa_jumbf`) and [`backend/detectors/noise_residual.py`](file:///C:/Users/yonah/OneDrive/Desktop/PG/media-forensics/backend/detectors/noise_residual.py) (`_best_bridged_span`, `_detect_lossless_splice_seam`).
- **Root failure:** Binary C2PA JUMBF boxes are invisible to standard EXIF parsers, while zero-JPEG lossless PNG pastes leave `0%` DCT comb or ELA trace (`0/20` sharp pure-PNG splices caught).
- **Cure:** Zero-dependency binary parser scans JPEG `APP11` (`0xFF 0xEB`), PNG `caBX`, and ISO/RIFF JUMBF containers (truthfully setting `cryptographic_signature_verified: False` offline), while `PartnerConfirmed4` hunts closed rectangular `1px` noise/gradient razor boundaries (`rect_edges >= 4 & box_score >= 0.24` with matte-border std guard `>= 3.0`) on lossless images.
- **Result:** Pure-PNG lossless splicing jumped **`0.0% -> 55.0%` (`60.0%` seam tags)**, `Copy-Move Clone` jumped **`85.0% -> 100.0%`**, and original 5-type tampering rose **`85.0% -> 88.0%`** (`82.5%` across all 120 samples, `0` false AI).

---

## 3. Complete Final Benchmark Summary (`N = 1,573` Held-Out Images)

All **102 unit and regression tests** (`pytest` across `test_detectors.py`, `test_aggregator.py`, `test_database.py`) and **standalone aggregator checks** verify every mechanism before release.

### A. Main Clean Held-Out Benchmark ($N = 500$: MultiGen 300 + HighRes 200)

| Metric ($N = 500$) | Baseline (Stage 0) | Final System (`v5.0` + Steps 1–3) | Gain / Highlight |
| :--- | :---: | :---: | :--- |
| **Multi-Modal Binary Accuracy / F1** | `92.80% / 92.71%` | **`94.40%` Acc / `94.38%` F1 (`0.9614` AUC)** | **`94.76%` Prec, `5.20%` FPR** (`-84.2%` false edits) |
| **Strict 4-Regime Accuracy** | `90.40%` (`19` Ed) | **`93.80%` (`3` Ed, `3` Inconcl.)** | **`+3.40 pp` overall (`19 -> 3` clean false edits)** |
| **Patch-TTA + Q90 Neural Baseline** | Single `94.00%` | **TTA `95.40%` (`0.9871` AUC)** / Single `94.60%` | Fusion trades `1%` clean margin for tamper + XAI + abstention |
| **External SOTA: `CNNDetection` [4] / `UniversalFakeDetect` [19]** | ProGAN checkpoints | **`50.20%` / `50.60%` (`0.5916` / `0.5550` AUC)** | GAN-trained SOTA under-detects modern diffusion (`0.4%–1.6%` Rec) |
| **MultiGen ($N=300$) Binary / AUC** | `89.00%` strict | **`95.33%` bin (`95.33%` F1, `0.9695` AUC)** | `DALL-E 3` **`100%`**, `SDXL` **`96.7%`**, `COCO Real` **`94.0%`** |
| **HighRes ($N=200$) Binary / AUC** | `92.5%` strict | **`93.00%` bin (`92.93%` F1, `0.9522` AUC)** | `PRNU p_bayer` alone = **`0.8000` AUC**! |
| **Non-Neural Physics Ablation (`w/o AI`)** | `50.00%` (`0.79%` F1) | **`58.40%` Acc (`46.94%` F1, `0.6261` AUC)** | Sensor ablation cuts Conf `74.4% -> 66.2%`, `3 -> 13` Inconcl |
| **Mean Serial Execution Latency** | `1185.33 ms` serial | **`566.16 ms` serial** (`PRNU: 91.95 ms`) | **`>2.0x` faster CPU runtime** (`4-wk: 572.21 ms`) |

### B. Nine-Condition Channel, Resize & Blur Stress Suite ($N = 60 \times 9 = 540$)

| Stress Condition ($N=60$) | Stage 0 Bin | Stage 1 Bin | **Final Bin (`92.04%` mean)** | Key Cure |
| :--- | :---: | :---: | :---: | :--- |
| **Clean PNG** | `90.0%` | `93.3%` | **`95.0%`** | Hierarchical + Mihçak-Bayer |
| **JPEG Q=80** | `50.0%` (`60` Ed) | `95.0%` | **`91.7%`** | Un-Zigzag + Header DCT + Bayer |
| **JPEG Q=60** | `50.0%` (`59` Ed) | `95.0%` | **`91.7%`** | Un-Zigzag + Header DCT |
| **JPEG Q=60 (WhatsApp)** | `50.0%` (`59` Ed) | `91.7%` | **`93.3%`** | Msg `0.60x` + Bayer |
| **JPEG Q=40 (WhatsApp)** | `51.7%` (`58` Ed) | `93.3%` | **`91.7%`** | Msg `0.60x` + Header DCT |
| **JPEG Q=30 (WhatsApp)** | `50.0%` (`59` Ed) | `93.3%` | **`91.7%`** | Msg `0.60x` + Header DCT |
| **Double JPEG ($85\rightarrow 50$)** | `50.0%` (`59` Ed) | `88.3%` | **`93.3%`** | AI Precedence Guard |
| **Bicubic Resize 50%** | `58.3%` | `60.0%` | **`91.7%`** (**+33.4 pp**) | **`v5.0` Stream A + `LP_Det` (`0.25x`)** |
| **Gaussian Blur $\sigma=1.5$** | `53.3%` | `55.0%` | **`88.3%`** (**+35.0 pp**) | **`v5.0` Stream A + `LP_Det` (`0.25x`)** |

### C. Screenshots ($N=120$), Manipulation / Pure-PNG ($N=120$) & Art OOD ($N=293$)

| Evaluation Suite ($N$) | Before (Stage 0) | Final System | Breakthrough Highlight |
| :--- | :---: | :---: | :--- |
| **Screenshots ($N=120$)** | `16.67%` Strict / `50.00%` Bin (`0.6183` AUC) | **`92.50%` Strict / `95.83%` Bin (`0.9611` AUC)** | **`0/60` FalseAI** (`90.0%/93.3%` even without screenshot filename!) |
| **Non-Photo Art OOD ($N=293$)** | `61.8%` Bin (`29.0%` Strict Auth) | **`73.4%` Bin (`55.7%` Auth, `78.6%` Non-AI)** | **`+26.7 pp`** human art authenticity via `DualStream v5.0` |
| **Manipulation Suite ($N=120$)** | `0.0%` Q55-Splice / `0.0%` PNG-Splice | **`82.5%` Overall (`88.0%` 5-suite, `0` FalseAI)** | **`100.0%` Clone, `80–85%` Splices, `55.0%` Pure-PNG Seam, `100%` EXIF** |

---

## 4. Viva / Presentation Quick Q&A Cheat Sheet

1. **Q: "What in this work is genuinely original vs. based on existing algorithms?"**
   - **A:** "We never claim to have invented EfficientNet, Mihçak Wiener filtering (`1999`), Chen PRNU normalization (`2008`), ISO DQT ordering, Bianchi's double-JPEG DCT combs, or C2PA specifications (`APP11`/`caBX`)—those foundational blocks are properly credited and cited (`[1]–[29]`). Our genuine engineering contributions are: (1) blind 3-stage UI/border viewport isolation + Multi-FOV TTA + physics muting for screenshots (`16.67% -> 92.50%` Strict, `0` false AI even without screenshot filenames); (2) blind 2D-FFT low-pass cutoff gating (`LP_Det`, `96.7%` hit) solving benign blur/resize false AI collapse (`Resize50: 91.7%`, `Blur1.5: 88.3%`); (3) repurposed frozen Stream-B `DualStream v5.0` artwork routing leaving Stream A un-damped (`Art OOD: 61.8% -> 73.4%`); (4) 5-ROI quadrant DCT divergence (`Q55->PNG->Q92: 0% -> 80%`) and `PartnerConfirmed4` pure-PNG 1px razor-box closure (`0% -> 55.0%` seam recall); and (5) confidence-gated hierarchical 4-regime arbitration separating origin synthesis from post-capture editing (`19 -> 3` clean false edits)."

2. **Q: "Can AI trick this detector if a picture is screenshot or sent via WhatsApp/Instagram?"**
   - **A:** "Blind screenshots (even with innocent upload filenames!) achieve **`92.50%` strict authenticity / `95.83%` binary (`0` false AI out of 60)** because `_isolate_content_viewport` strips OS/app UI borders without relying on filenames, switches to compositor Multi-FOV TTA, and mutes missing silicon physics. WhatsApp/JPEG channels (`Q=30..80`, Double-JPEG) maintain **`91.7%–93.3%`** accuracy. Only soft-feathered pure-PNG composites with zero corner seams, or live server-side WhatsApp/IG round-trips beyond our local simulations (protocol ready in Step 5 of `continue.md`), remain explicit physical bounds."

3. **Q: "Why did fixing PRNU make such a difference without deep learning?"**
   - **A:** "When deep learning is ablated (`w/o ai_model`), classical physics previously collapsed to random chance (`50.00%` accuracy, `0.79%` F1). With Mihçak-Bayer PRNU coupling, classical physics alone jumps to **`58.40%` accuracy (`46.94%` F1, `0.6261` AUC)** — and removing sensor/noise physics drops full system confidence from `74.4%` to `66.2%` while more than quadrupling `inconclusive` abstentions (`3 -> 13`)."
