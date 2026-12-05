# Everything You Need to Understand: Our 4 Genuine Scientific Discoveries & System Breakthroughs

This guide explains in plain, simple language **what was broken**, **the four genuine forensic discoveries we made through experiments**, **the exact algorithms & checkpoints we engineered to solve them**, and **the verified before-vs.-after benchmark proof**.

---

## 1. The Big Picture in 60 Seconds

Think of this system as an **evidence-driven digital forensics team of 11 specialists**, not a single black-box AI classifier:
- **1 Deep Learning Specialist** (`EfficientNet-B0 v4.0-multideg-224px` with Native-Patch TTA + `Q=90` Guard + Grad-CAM).
- **10 Classical Physics & Structure Specialists:** Photo-Response Non-Uniformity (`PRNU`) sensor noise, `2D-FFT` azimuthal spectrum & low-pass cutoff guard, `JPEG` header/DQT & spatial quadrant splicing forensics, Error Level Analysis (`ELA`), spatial noise residual kurtosis/CV, `16x16` block-DCT copy-move clustering, Sobel lighting gradients, `YuNet` facial boundary geometry, perceptual hashing (`pHash/dHash`), and `EXIF/PNG` metadata screening.
- **1 Central Judge (`aggregator.py`):** Weighs all 11 reports with context attenuation and decides cleanly among **4 forensic regimes**:
  1. `likely_ai_generated` (AI-synthesized)
  2. `likely_authentic` (Real camera photo, unedited)
  3. `likely_edited` (Modified, spliced, cloned, or editor-resaved image)
  4. `inconclusive` (Insufficient or conflicting reliable proof — refuses to guess)

### What makes this a genuine discovery paper instead of "just tuning weights"?
By stress-testing our multi-detector pipeline across 1,433 held-out images ($500$ clean + $540$ social/blur/resize perturbations + $100$ manipulated/spliced images + $293$ non-photographic artworks), we **uncovered and proved four fundamental failure modes** that affect real-world AI & forensic systems — and invented concrete algorithmic cures for each one:

1. **Discovery 1 — Cross-Axis JPEG Edit Collapse:** Strong AI detectors (93%–97%) collapse to **50.0% binary accuracy (0.0%–3.3% strict authenticity)** on ordinary single-compressed JPEGs due to zig-zag DQT byte misalignment, raw DCT periodicity false alarms, duplicate `"editing_software"` tags, and uncalibrated edit overrides.
2. **Discovery 2 — Low-Pass Frequency-Shortcut Illusion:** Even after fixing JPEG compression (Stage 1), **50% downscaled and Gaussian-blurred ($\sigma=1.5$) real camera photos collapsed to 16.7%–23.3% authentic recall** because clean-trained CNNs use missing high frequencies as a shortcut for "AI-generated," while silent FFT/PRNU/Noise detectors agree with the error!
3. **Discovery 3 — Global Histogram Masking in Localized Splices:** Full-image double-JPEG forensics scored **0.0% (0/20)** on small re-saved foreground splices (`Q=55` object pasted into `PNG -> Q=92`), because the clean background drowned out localized double-compression teeth.
4. **Discovery 4 — Non-Photographic Art Sensor Boundary:** Zero-shot evaluation on **293 held-out paintings/artworks** exposes a **66.2%** ceiling (vs. **94.60%** on camera photos vs. diffusion), proving that camera sensor physics breaks down on brush strokes without artistic domain adaptation.

---

## 2. Deep Dive Into the Four Discoveries & How We Solved Them

### Discovery 1 & Cure: Cross-Axis JPEG Collapse -> Header-Normalized DQT & Hierarchical Fusion
**Where:** [`backend/detectors/jpeg_forensics.py`](backend/detectors/jpeg_forensics.py) and [`backend/evidence/aggregator.py`](backend/evidence/aggregator.py).

**What failed in Stage 0:**
- JPEG DQT markers store 64 numbers in diagonal **ISO/IEC 10918-1 zig-zag order**, but `_extract_qtables_raw()` compared them directly against row-major `_IJG_LUMINANCE_Q50`, flagging standard JPEGs as tampered.
- Measuring raw DCT histogram autocorrelation flagged normal single-compressed JPEGs (`Q=30..80`) as `"double_compression_detected"` **and** emitted a duplicate `"editing_software"` finding — turning **58–60 out of 60 JPEGs** into `likely_edited`, and causing **19/500** clean photos with sky-vs-grass contrast to misfire as `likely_edited`.

**What we built to cure it:**
1. **Un-Zigzagged DQT & Header-Normalized DCT Monotonicity (`_dct_header_monotonicity`):** Permutes raw DQT tables into true $8\times 8$ raster order and divides 7 low-frequency AC coefficients directly by their own header step $q[r,c] \ge 2.0$. Single-compressed JPEGs decay smoothly (`M_rev <= 0.24`), whereas prior coarser compression leaves comb reversals (`max > 0.35 and avg > 0.22`), without emitting any duplicate `"editing_software"` tag.
2. **3-Tier Hierarchical Origin-vs.-Tamper Arbitration:** Separates `_HARD_TAMPER_FINDINGS` (cloning, splicing, face boundary, EXIF Photoshop), `_STRONG_EDIT_FINDINGS` (double JPEG), and `_SOFT_EDITING_FINDINGS` (regional contrast/noise variance). Soft variance requires corroboration (or `L_Edit >= 45%`), and global synthetic consensus (`ai_likelihood >= 65%` with `not has_hard_tamper`) protects `likely_ai_generated` verdicts from harmless JPEG/WhatsApp re-saving.

**Proven result:**
- Clean $N=500$ false edits cut from **19 down to 2 (-89.5%)**; strict 4-regime accuracy jumped from **90.40% -> 94.20%**.
- Compressed JPEG (`Q=30..80`, WhatsApp, Dbl-JPEG) verdict accuracy jumped from **50.0%–51.7% -> 88.3%–91.7%** (and authentic camera recall from **0.0%–3.3% -> 90.0%–100.0%**).

---

### Discovery 2 & Cure: The Low-Pass Frequency-Shortcut Illusion -> Blind Spectral Cutoff Guard + Multi-Degradation `v4.0`
**Where:** [`backend/detectors/frequency.py`](backend/detectors/frequency.py) (`_azimuthal_spectral_cutoff`), [`backend/evidence/aggregator.py`](backend/evidence/aggregator.py) (`is_low_pass`), and [`backend/training/train_v4.py`](backend/training/train_v4.py).

**What failed in Stage 1 (the crucial blind spot we discovered!):**
- Look at Stage 1 in our channel tests: JPEG compression was solved (`88.3%–95.0%`), **yet `Resize 50%` stayed at `60.0%` binary accuracy and `Blur 1.5` stayed at `55.0%`**, with authentic camera accuracy stuck at **`23.3%`** and **`16.7%`**!
- **Why?** A neural classifier trained only on sharp images learns a frequency shortcut ("smoothed textures without micro-detail = AI diffusion"), while `frequency`, `noise_residual`, and `prnu` physics detectors also lose high-frequency signal under blur/downscaling and vote `"toward_ai"` without knowing the image was blurred cleanly!

**What we built to cure it:**
1. **Blind Azimuthal Low-Pass Cutoff Guard (`_azimuthal_spectral_cutoff`):** Without checking filenames or metadata, `frequency.py` measures whether luminance detail `img_std > 5.0` and mid-band radial energy `e_mid > 0.015` coexist with collapsed high-frequency tail energy (`(e_hi / e_mid < 0.18 and e_hi < 0.030) or e_hi < 0.022`), emitting neutral `low_pass_degradation_detected`.
   - Verified accuracy: catches **58/60 (96.7%)** of blurred and resized runs with **0/60** false alarms on clean/JPEG-Q30 channels (and only **11/500 = 2.2%** on clean media).
2. **`0.25x` Low-Pass Physics De-Weighting:** In `aggregator.py`, whenever `low_pass_degradation_detected` fires, `frequency`, `noise_residual`, and `prnu` weights are attenuated by **`0.25x`** so erased camera micro-noise doesn't masquerade as synthetic proof.
3. **Leak-Free Multi-Degradation Fine-Tuning (`v4.0-multideg-224px`):** Trained EfficientNet-B0 for 3 epochs strictly on training partitions (`3,673` train / `408` val; `95.43%` train / `94.61%` val) with 25% clean, 25% JPEG (`Q=25..95`), 25% Gaussian blur (`0.6..2.0`), and 25% downscale-upscale (`0.35..0.75`) — **never touching any test images**.

**Proven result:**
- `Resize 50%` jumped from **58.3% (Stage 0) / 60.0% (Stage 1) -> `90.0%` (Stage 2)** (**+31.7 pp** over Stage 0, authentic camera recall **`23.3% -> 83.3%`**).
- `Blur 1.5` jumped from **53.3% (Stage 0) / 55.0% (Stage 1) -> `90.0%` (Stage 2)** (**+36.7 pp** over Stage 0, authentic camera recall **`16.7% -> 83.3%`**).

---

### Discovery 3 & Cure: Global Masking in Localized Splices -> 5-ROI Spatial Quadrant DCT Divergence
**Where:** [`backend/detectors/jpeg_forensics.py`](backend/detectors/jpeg_forensics.py) (`_dct_spatial_splice_divergence`).

**What failed:**
- When an image has a small re-compressed object (`Q=55`) pasted into an uncompressed canvas saved at `Q=92`, the clean background dominates whole-image DCT histograms (`max M_rev` gets diluted below `0.35`), giving **`0.0%` (0/20)** splice detection!

**What we built to cure it:**
- Evaluated `_dct_header_monotonicity(..., min_hist_sum=20)` across **5 regions**: the full frame plus Top-Left, Top-Right, Bottom-Left, and Bottom-Right quadrants (`min(h,w) >= 192`).
- Triggers high-severity `splicing_detected` when **`max_roi_rev > 0.45` AND `(max_roi_rev - min_roi_rev) > 0.28`**, isolating uneven localized compression history while keeping clean single-compressed photos silent (`spread` stays near zero).

**Proven result (verified over $N=100$ Manipulated/Spliced Suite):**
- `Splice (Q55->PNG->Q92)` jumped from **`0.0% (0/20) -> 80.0% (16/20)`** (with all 16 explicitly tagged by the new spatial quadrant detector!).
- Combined across Copy-Move (`85.0%`), Splice `Q55->PNG->Q92` (`80.0%`), Splice `PNG->Q65->Q85` (`85.0%`), Upward Double-JPEG `60->90` (`75.0%`), and Photoshop EXIF (`100.0%`), overall manipulation recall is **`85/100 (85.0%)`** with **0/100 false AI accusations**.

---

### Discovery 4: Cross-Domain Non-Photographic Art Boundary (`N=293`)
Testing **zero-shot** on the final held-out 30% of Kaggle Art (`N=293`: `131` human paintings vs. `162` AI artworks) quantifies an explicit scientific limit:
- Overall binary accuracy is **`66.2%`** (`69.1%` AI Art detected, `62.6%` Real Art excluded from AI, with `33.6%` strictly `likely_authentic`).
- **Why?** Hand-painted brushstrokes contain zero digital silicon sensor PRNU noise and non-camera spatial statistics, so physics detectors abstain or cautiously route paintings to `edited`/`inconclusive`. This proves why art authentication requires separate stylistic representation branches.

---

## 3. Complete Final Benchmark Summary (After Stage 2)

All **88 unit and regression tests** (`pytest` across `test_detectors.py`, `test_aggregator.py`, `test_database.py`) plus **19/19 standalone aggregator checks** pass with zero failures (`test_security.py` requires a live server).

### A. Main Clean Held-Out Benchmark ($N = 500$: MultiGen 300 + HighRes 200)

| Metric ($N = 500$) | Baseline (Stage 0) | Final System (Stage 2) | Gain / Highlight |
| :--- | :---: | :---: | :---: |
| **Fusion vs. Single-Pass CNN** | Fusion `92.80%` | **Fusion `94.60%`** vs. Single-Pass `94.00%` | **Fusion beats Single-Pass (+0.60 pp)** |
| **Binary Precision / Recall / F1 / AUC** | `93.85% / 91.60% / 92.71%` | **`93.39% / 96.00% / 94.67%` (`0.9647` AUC)** | **`+4.40 pp` Recall, `+1.96 pp` F1** |
| **Strict 4-Regime Accuracy** *(exact Auth/AI)* | `90.40%` | **`94.20%`** (Stage 1 was `93.60%`) | **`+3.80 pp` overall** |
| **False `likely_edited` Alarms** | `19 / 500` (`10 Real + 9 AI`) | **`2 / 500`** (`1 Real + 1 AI`) | **`-89.5%` fewer false edits** |
| **MultiGen ($N=300$) Binary / AUC** | `89.00%` strict | **`95.00%` binary (`0.9674` AUC)** | `DALL-E 3` & `SDXL` = **`100.0%`**, `SD 2.1` **`96.7%`**, `SD 3` **`93.3%`** |
| **HighRes ($N=200$) Binary / Strict / AUC** | `92.5%` strict | **`94.00%` bin & strict (`0.9588` AUC)** | `Real 92/100`, `AI 96/100` |
| **4-Worker Parallel CPU Latency** | `1185.33 ms` serial | **`634.72 ms/img`** | **`1.87x` CPU speedup** |

### B. Nine-Condition Channel, Resize & Blur Stress Suite ($N = 60 \times 9 = 540$)

| Stress Condition ($N=60$) | Stage 0 Bin | Stage 1 Bin | **Stage 2 (Final) Bin** | **Stage 2 RealCam (vs S0)** | Key Fix |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Clean PNG** | `90.0%` | `93.3%` | **`93.3%`** | `90.0% -> 90.0%` (FalseEd `5->1`) | Hier. Arbitration |
| **JPEG Q=80** | `50.0%` (`60` Ed) | `95.0%` | **`90.0%`** | `0.0% -> 93.3%` | Un-Zigzag + Header DCT |
| **JPEG Q=60** | `50.0%` (`59` Ed) | `95.0%` | **`90.0%`** | `3.3% -> 93.3%` | Un-Zigzag + Header DCT |
| **JPEG Q=60 (WhatsApp)** | `50.0%` (`59` Ed) | `91.7%` | **`88.3%`** | `3.3% -> 90.0%` | Msg `0.60x` + Header DCT |
| **JPEG Q=40 (WhatsApp)** | `51.7%` (`58` Ed) | `93.3%` | **`91.7%`** | `3.3% -> 96.7%` | Msg `0.60x` + Header DCT |
| **JPEG Q=30 (WhatsApp)** | `50.0%` (`59` Ed) | `93.3%` | **`90.0%`** | `3.3% -> 96.7%` | Msg `0.60x` + Header DCT |
| **Double JPEG ($85\rightarrow 50$)** | `50.0%` (`59` Ed) | `88.3%` | **`91.7%`** | `3.3% -> 100.0%` | AI Precedence Guard |
| **Bicubic Resize 50%** | `58.3%` | `60.0%` *(broken!)* | **`90.0%`** (**+31.7 pp**) | `23.3% -> 83.3%` | **`v4.0` + `LP_Det` (`0.25x`)** |
| **Gaussian Blur $\sigma=1.5$** | `53.3%` | `55.0%` *(broken!)* | **`90.0%`** (**+36.7 pp**) | `16.7% -> 83.3%` | **`v4.0` + `LP_Det` (`0.25x`)** |

---

## 4. Viva / Presentation Quick Q&A Cheat Sheet

1. **Q: "What genuine discoveries did you make in this research?"**
   - **A:** "We empirically discovered and resolved four mechanisms: (1) cross-axis JPEG edit collapse caused by unaligned DQT zig-zag tables and duplicate edit tags (fixing 50.0% JPEG accuracy up to 88.3%–91.7% and cutting clean false edits from 19 to 2); (2) the low-pass frequency-shortcut illusion where clean neural models misclassify blurred/resized real cameras as AI (fixed via blind azimuthal cutoff `LP_Det` catching 96.7% of blurred/resized images with `0.25x` physics discounting and leak-free `v4.0` fine-tuning, lifting Resize/Blur accuracy to `90.0%`); (3) global DCT histogram masking on small spliced objects (fixed via 5-ROI quadrant divergence, jumping $Q55\rightarrow\text{PNG}\rightarrow Q92$ splicing from `0.0%` to `80.0%`, `85.0%` overall edit recall); and (4) the physical PRNU domain boundary on held-out non-photographic art (`66.2%` across `N=293`)."

2. **Q: "Did your multi-modal fusion actually beat a standalone neural classifier?"**
   - **A:** "Yes — on $N=500$, our final 11-detector fusion reaches **`94.60%` binary accuracy and `94.67%` F1** (`96.00%` AI recall), outperforming single-pass EfficientNet-B0 (`94.00%` accuracy, `94.02%` F1) while also providing 4-regime tampering verdicts, `85.0%` multi-type manipulation recall, `inconclusive` abstention (`15.8%` mean confidence when neural inference is ablated, routing `426/500` safely), and $4\times 4$ Grad-CAM visual attribution."

3. **Q: "How do you prevent blurry photography from fooling physics detectors without metadata?"**
   - **A:** "`frequency.py` inspects the blind azimuthal radial spectrum (`e_hi` and `e_hi/e_mid` cutoff). When high-frequency roll-off triggers `low_pass_degradation_detected` (96.7% recall on blurred/resized shots, 0/60 false triggers on clean/JPEG-Q30 channels), `aggregator.py` automatically attenuates `frequency`, `noise_residual`, and `prnu` weights to `0.25x` so missing fine grain is not treated as synthetic proof."

4. **Q: "What remains future scope?"**
   - **A:** "Training style-conditioned encoders to close the `66.2%` non-photographic art gap, integrating C2PA hardware provenance verification in Phase 1, and extending spatial quadrant attribution to temporal video frame consistency."
