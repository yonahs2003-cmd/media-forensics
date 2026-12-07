# Everything You Need to Understand: Our 5 Genuine Scientific Discoveries & System Breakthroughs

This guide explains in plain, simple language **what was broken**, **the five genuine forensic discoveries we made through experiments**, **the exact algorithms & checkpoints we engineered to solve them**, and **the verified before-vs.-after benchmark proof**.

---

## 1. The Big Picture in 60 Seconds

Think of this system as an **evidence-driven digital forensics team of 11 specialists**, not a single black-box AI classifier:
- **1 Deep Learning Specialist** (`EfficientNet-B0 v4.0-multideg-224px` with Native-Patch TTA + `Q=90` Guard + Grad-CAM).
- **10 Classical Physics & Structure Specialists:** **Mihçak-Bayer `PRNU` sensor physics**, `2D-FFT` azimuthal spectrum & low-pass cutoff guard, `JPEG` header/DQT & spatial quadrant splicing forensics, Error Level Analysis (`ELA`), spatial noise residual kurtosis/CV, `16x16` block-DCT copy-move clustering, Sobel lighting gradients, `YuNet` facial boundary geometry, perceptual hashing (`pHash/dHash`), and `EXIF/PNG` metadata screening.
- **1 Central Judge (`aggregator.py`):** Weighs all 11 reports with context attenuation and decides cleanly among **4 forensic regimes**:
  1. `likely_ai_generated` (AI-synthesized)
  2. `likely_authentic` (Real camera photo, unedited)
  3. `likely_edited` (Modified, spliced, cloned, or editor-resaved image)
  4. `inconclusive` (Insufficient or conflicting reliable proof — refuses to guess)

### What are our 5 genuine scientific discoveries (instead of "just tuning weights")?
By stress-testing our multi-detector pipeline across **1,433 held-out images** ($500$ clean + $540$ social/blur/resize perturbations + $100$ manipulated/spliced images + $293$ non-photographic artworks), we uncovered and resolved **five fundamental forensic failure modes**:

1. **Discovery 1 — Cross-Axis JPEG Edit Collapse:** Strong AI detectors (93%–97%) collapse to **50.0% binary accuracy (0.0%–3.3% strict authenticity)** on ordinary single-compressed JPEGs due to zig-zag DQT byte misalignment, raw DCT periodicity false alarms, duplicate `"editing_software"` tags, and uncalibrated edit overrides.
2. **Discovery 2 — Low-Pass Frequency-Shortcut Illusion:** Even after fixing JPEG compression (Stage 1), **50% downscaled and Gaussian-blurred ($\sigma=1.5$) real camera photos collapsed to 16.7%–23.3% authentic recall** because clean-trained CNNs use missing high frequencies as a shortcut for "AI-generated," while silent FFT/PRNU/Noise detectors agree with the error!
3. **Discovery 3 — Global Histogram Masking in Localized Splices:** Full-image double-JPEG forensics scored **0.0% (0/20)** on small re-saved foreground splices (`Q=55` object pasted into `PNG -> Q=92`), because the clean background drowned out localized double-compression teeth.
4. **Discovery 4 — Non-Photographic Art Sensor Boundary:** Zero-shot evaluation on **293 held-out paintings/artworks** exposes a **61.8%** ceiling (vs. **95.00%** on camera photos vs. diffusion), proving that camera PRNU & Bayer CFA physics break down on hand-painted brush strokes without artistic domain adaptation.
5. **Discovery 5 — Bilateral PRNU Edge-Leakage Collapse & Cross-Channel Bayer CFA Coupling:** When `PyWavelets` was missing on Windows `.venv`, `prnu.py` fell back to OpenCV bilateral filtering (`d=7`), leaking scene textures into residual `W` (`prnu_energy` exploded 50×–400× to **`0.144–0.207`**) and causing `prnu_presence` to fire **`toward_ai` 0 times out of 500** (`52.20%` Acc, `0.5246` AUC). Replacing bilateral smoothing with **Mihçak multi-window Wiener filtering** over flat midtones + adding **Cross-Channel Bayer CFA & Chromatic-Luminance Coupling** (`rho(W_R, W_G)`, `CFA_ratio`, `chroma_y`) raised standalone PRNU to **`59.80%` Acc (`61.42%` F1, `0.8000` HighRes Bayer AUC)**, jumped non-neural ablation (`w/o Deep Learning`) from **`50.00% -> 58.60%` (`0.79% -> 47.33%` F1)**, nearly halved PRNU runtime (`164.5 ms -> 92.5 ms`), and pushed **full 11-detector fusion (`95.00%`) above BOTH `Single-Pass` (`94.00%`) AND `Patch-TTA + Guard` (`94.80%`)!**

---

## 2. Deep Dive Into the Five Discoveries & How We Solved Them

### Discovery 1 & Cure: Cross-Axis JPEG Collapse -> Header-Normalized DQT & Hierarchical Fusion
**Where:** [`backend/detectors/jpeg_forensics.py`](backend/detectors/jpeg_forensics.py) and [`backend/evidence/aggregator.py`](backend/evidence/aggregator.py).
- **Root failure:** Un-aligned DQT bytes read in ISO zig-zag order + pixel DCT periodicity + duplicate `"editing_software"` tags + uncalibrated edit overrides collapsed JPEGs to `50.0%` binary (`0%–3.3%` strict) and triggered `19/500` clean false edits.
- **Cure:** ISO/IEC 10918-1 DQT un-zigzagging, header-normalized DCT monotonicity (`_dct_header_monotonicity`), no duplicate software tag, and 3-tier hierarchical origin-vs.-tamper arbitration (`_HARD_TAMPER_FINDINGS` vs `_SOFT_EDITING_FINDINGS` + `L_AI >= 65%` guard).
- **Result:** Clean false edits cut `19 -> 2 (-89.5%)`; compressed JPEG accuracy holds `90.0%–91.7%` across `Q=30..80`, WhatsApp, and Double-JPEG.

### Discovery 2 & Cure: The Low-Pass Frequency-Shortcut Illusion -> Blind Spectral Cutoff Guard + Multi-Degradation `v4.0`
**Where:** [`backend/detectors/frequency.py`](backend/detectors/frequency.py), [`backend/evidence/aggregator.py`](backend/evidence/aggregator.py), and [`backend/training/train_v4.py`](backend/training/train_v4.py).
- **Root failure:** Blurred/downscaled camera images lose high-frequency energy, fooling Stage 1's clean-trained CNN (`Blur 1.5` = `55.0%`, `Resize 50%` = `60.0%`, authentic camera `16.7%–23.3%`).
- **Cure:** Blind azimuthal cutoff `_azimuthal_spectral_cutoff` catches `58/60 (96.7%)` of blurred/resized runs (`0/60` on clean/JPEG-Q30 channels, `2.2%` on clean `N=500`), triggering `0.25x` attenuation on `frequency`, `noise_residual`, and `prnu`, paired with leak-free `v4.0-multideg-224px` fine-tuning (`3,673` train / `408` val; `95.43%` train / `94.61%` val).
- **Result:** Both `Resize 50%` and `Blur 1.5` surged from `53.3%–58.3%` up to **`90.0%`** (`83.3%` authentic camera recall, `93.3%` AI recall).

### Discovery 3 & Cure: Global Masking in Localized Splices -> 5-ROI Spatial Quadrant DCT Divergence
**Where:** [`backend/detectors/jpeg_forensics.py`](backend/detectors/jpeg_forensics.py) (`_dct_spatial_splice_divergence`).
- **Root failure:** A small `Q=55` spliced patch pasted into an unedited `PNG -> Q=92` frame was masked by whole-image averaging (`0/20 = 0.0%` detection).
- **Cure:** Evaluates `_dct_header_monotonicity(..., min_hist_sum=20)` across 5 regions (full + 4 quadrants; fires high-severity `splicing_detected` when `q_max > 0.45 and q_spread > 0.28`).
- **Result:** `Splice (Q55->PNG->Q92)` surged `0.0% -> 80.0% (16/20)`, anchoring `85/100 (85.0%)` overall tampering recall with `0/100` false AI accusations.

### Discovery 4: Cross-Domain Non-Photographic Art Boundary (`N=293`)
**Where:** Zero-shot evaluation on the final 30% held-out split of Kaggle Art (`131` human art vs. `162` AI art).
- **Finding:** Overall binary accuracy drops to **`61.8%`** (`70.4%` AI detection, `51.1%` human non-AI exclusion, `29.0%` strict authentic routing), proving hand-painted brushstrokes lack camera silicon PRNU and Bayer demosaicing physics.

### Discovery 5 & Cure: Bilateral PRNU Edge-Leakage & Cross-Channel Bayer CFA Coupling
**Where:** [`backend/detectors/prnu.py`](backend/detectors/prnu.py) (`_mihcak_wiener_residual`, `_low_gradient_mask`, `_analyze_bayer_channel_coupling`).
- **Root failure:** Without `PyWavelets`, `_bilateral_denoise` left scene edges inside residual `W`, inflating `prnu_energy` to `0.144–0.207` vs `0.0005–0.003` wavelet thresholds (`toward_ai = 0/500`, `52.20%` Acc) while discarding RGB color-channel physics.
- **Cure:**
  1. Replaced bilateral fallback with **Mihçak multi-window Wiener filtering** (`w in {3,5,7}` minimum local variance + Chen row/column zero-mean cleanup) restricted to low-gradient midtones (`gmag <= p45`, `15 <= I <= 240`).
  2. Added **Cross-Channel Bayer CFA & Chromatic-Luminance Coupling (`prnu_bayer_channel_coupling`)**: checks `rho(W_R, W_G)` (`~0.86` camera vs `~0.49` HighRes AI), CFA difference-to-luma ratio (`std(W_G - 0.5*(W_R+W_B)) / std(W_gray)`), and non-JPEG `chroma_y = (std(W_Cr)+std(W_Cb))/(2*std(W_Y))` (`~0.127` real vs `0.152–0.357` AI). Skips cleanly on grayscale images and stays neutral on digital screenshots.
- **Result:** Standalone PRNU jumped **`52.20% -> 59.80%` Acc** (`48.38% -> 61.42%` F1, `0.5246 -> 0.6169` AUC; continuous `p_bayer` reached **`0.6584` overall / `0.8000` HighRes ROC-AUC**), PRNU runtime dropped **`164.5 ms -> 92.5 ms`**, classical physics ablation jumped `50.00% -> 58.60%`, and **11-detector fusion reached `95.00%` Acc (`95.09%` F1)!**

---

## 3. Complete Final Benchmark Summary (After Discovery 5)

All **91 unit and regression tests** (`pytest` across `test_detectors.py`, `test_aggregator.py`, `test_database.py`) pass in **17.16s** (`test_security.py` requires a live server), alongside **19/19 standalone aggregator checks**.

### A. Main Clean Held-Out Benchmark ($N = 500$: MultiGen 300 + HighRes 200)

| Metric ($N = 500$) | Baseline (Stage 0) | Final System (Discovery 5) | Gain / Highlight |
| :--- | :---: | :---: | :--- |
| **Fusion vs. Neural Baselines** | Fusion `92.80%` | **Fusion `95.00%`** vs. Single `94.00%` / TTA `94.80%` | **Beats BOTH Single-Pass & Patch-TTA!** |
| **Binary Precision / Recall / F1 / AUC** | `93.85% / 91.60% / 92.71%` | **`93.44% / 96.80% / 95.09%` (`0.9602` AUC)** | **`+5.20 pp` Recall, `+2.38 pp` F1** |
| **Strict 4-Regime Accuracy** | `90.40%` | **`94.20%`** | **`+3.80 pp` overall (`3` Inconcl.)** |
| **False `likely_edited` Alarms** | `19 / 500` (`10 Real + 9 AI`) | **`2 / 500`** (`1 Real + 1 AI`) | **`-89.5%` fewer false edits** |
| **MultiGen ($N=300$) Binary / AUC** | `89.00%` strict | **`95.67%` bin (`95.74%` F1, `0.9622` AUC)** | `DALL-E 3` & `SDXL` **`100%`**, `SD 2.1`/`SD 3` **`96.7%`**, `MJ6` **`93.3%`** |
| **HighRes ($N=200$) Binary / AUC** | `92.5%` strict | **`94.00%` bin (`94.12%` F1, `0.9603` AUC)** | `PRNU p_bayer` alone = **`0.8000` AUC**! |
| **Mean Serial Execution Latency** | `1185.33 ms` serial | **`506.97 ms` serial** (`PRNU: 92.50 ms`) | **`>2.3x` faster CPU runtime** |

### B. Nine-Condition Channel, Resize & Blur Stress Suite ($N = 60 \times 9 = 540$)

| Stress Condition ($N=60$) | Stage 0 Bin | Stage 1 Bin | **Final Bin** | **Final RealCam (vs S0)** | Key Fix |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Clean PNG** | `90.0%` | `93.3%` | **`95.0%`** | `90.0% -> 93.3%` (Ed `5->1`) | Hier. + Mihçak-Bayer |
| **JPEG Q=80** | `50.0%` (`60` Ed) | `95.0%` | **`91.7%`** | `0.0% -> 93.3%` | Un-Zigzag + Bayer |
| **JPEG Q=60** | `50.0%` (`59` Ed) | `95.0%` | **`90.0%`** | `3.3% -> 90.0%` | Un-Zigzag + Header DCT |
| **JPEG Q=60 (WhatsApp)** | `50.0%` (`59` Ed) | `91.7%` | **`90.0%`** | `3.3% -> 86.7%` | Msg `0.60x` + Bayer |
| **JPEG Q=40 (WhatsApp)** | `51.7%` (`58` Ed) | `93.3%` | **`91.7%`** | `3.3% -> 93.3%` | Msg `0.60x` + Header DCT |
| **JPEG Q=30 (WhatsApp)** | `50.0%` (`59` Ed) | `93.3%` | **`90.0%`** | `3.3% -> 93.3%` | Msg `0.60x` + Header DCT |
| **Double JPEG ($85\rightarrow 50$)** | `50.0%` (`59` Ed) | `88.3%` | **`91.7%`** | `3.3% -> 96.7%` | AI Precedence Guard |
| **Bicubic Resize 50%** | `58.3%` | `60.0%` | **`90.0%`** (**+31.7 pp**) | `23.3% -> 83.3%` | **`v4.0` + `LP_Det` (`0.25x`)** |
| **Gaussian Blur $\sigma=1.5$** | `53.3%` | `55.0%` | **`90.0%`** (**+36.7 pp**) | `16.7% -> 83.3%` | **`v4.0` + `LP_Det` (`0.25x`)** |

---

## 4. Viva / Presentation Quick Q&A Cheat Sheet

1. **Q: "What genuine discoveries did you make in this research?"**
   - **A:** "We uncovered and solved five mechanisms: (1) cross-axis JPEG edit collapse from unaligned DQT scan order & duplicate tags (lifting JPEGs from 50.0% to 90.0%–91.7% and cutting clean false edits from 19 to 2); (2) the low-pass frequency-shortcut illusion on blurred/downscaled real photos (fixed with blind `LP_Det` catching 96.7% of blurred/resized runs and `0.25x` attenuation + `v4.0`, lifting Resize/Blur to `90.0%`); (3) global DCT histogram masking on local splices (5-ROI quadrant spread raised $Q55\rightarrow\text{PNG}\rightarrow Q92$ recall `0.0% -> 80.0%`, `85.0%` overall manipulation recall); (4) non-photographic art boundaries (`61.8%` on `N=293`); and (5) bilateral PRNU edge-leakage collapse (`0.144–0.207` scale drift causing `0/500 toward_ai` emissions), cured with Mihçak multi-window Wiener + Cross-Channel Bayer CFA Coupling (`0.8000` HighRes Bayer AUC, boosting fusion to `95.00%`)."

2. **Q: "Did your 11-detector fusion beat standalone EfficientNet-B0?"**
   - **A:** "Yes — on $N=500$, our final 11-detector fusion achieves **`95.00%` binary accuracy and `95.09%` F1** (`96.80%` AI recall), beating BOTH Single-Pass EfficientNet-B0 (`94.00%`) AND Patch-TTA + Guard alone (`94.80%`), while also detecting tampering (`85.0%`), abstaining when uncertain, and generating $4\times 4$ Grad-CAM spatial maps."

3. **Q: "Why did fixing PRNU make such a difference without deep learning?"**
   - **A:** "When deep learning is removed in ablation (`w/o ai_model`), classical detectors previously scored `50.00%` accuracy (`0.79%` F1). With Mihçak-Bayer PRNU coupling, classical physics alone jumps to **`58.60%` accuracy (`47.33%` F1, `0.6261` AUC)** — and removing sensor/noise physics drops full system confidence by nearly 10 points (`75.0% -> 65.2%`) and quadruples `inconclusive` abstentions (`3 -> 12`)."
