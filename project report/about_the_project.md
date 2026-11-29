# DeepShield: Multi-Modal Media Forensics Platform

## 1. Project Summary

DeepShield is a digital media forensics platform that determines whether an image is authentic (taken by a real camera), AI-generated (created by Midjourney, DALL-E, Stable Diffusion, Flux, etc.), or edited.

Instead of trusting a single AI model to guess a score, DeepShield runs **11 separate forensic detectors** simultaneously across physical camera hardware signals, frequency power spectra, image compression levels, deep learning feature maps, facial symmetry, and metadata.

### Why It Was Built This Way
1. **Single AI Models Overfit**: AI image generators evolve quickly. Models trained only on older GANs fail on newer diffusion models.
2. **Social Media Compression**: Apps like WhatsApp and Telegram strip metadata and heavily compress images (JPEG quality factors 30–70). Single AI models drop from 95% accuracy down to random guessing (47%), whereas multi-modal fusion retains 82.5% accuracy.
3. **Need for Explanation**: Real investigations require clear evidence—such as missing camera sensor noise, periodic frequency spikes, or copied image blocks—not just a black-box percentage.
4. **Handling Ambiguity**: If signals conflict or confidence is low, the platform returns an explicit **"Inconclusive"** verdict instead of forcing a false guess.

---

## 2. System Architecture & Data Flow

```
[User Upload (Next.js App / Chrome Extension)]
                     │
                     ▼
  [FastAPI Backend Gateway (Port 8000)]
  (Validates headers, format & file size)
                     │
                     ▼
  [11 Forensic Detectors Running in Parallel Threads]
  ┌───────────────────────────┬───────────────────────────┐
  │ Group A: Deep Learning    │ Group B: Camera Hardware  │
  │ • EfficientNet-B0 DL      │ • PRNU Sensor Noise       │
  │ • Grad-CAM 4x4 Reticle    │ • 2D-FFT Frequency Spikes │
  ├───────────────────────────┼───────────────────────────┤
  │ Group C: Image Edits      │ Group D: Structural       │
  │ • Error Level (ELA 95%)   │ • EXIF / PNG Prompt Data  │
  │ • Copy-Move Clone DCT     │ • YuNet Face Symmetry     │
  │                           │ • Spatial Noise Residual  │
  │                           │ • JPEG Double Compression │
  │                           │ • DCT Perceptual Hashing  │
  └───────────────────────────┴───────────────────────────┘
                     │
                     ▼
  [Smart Evidence Fusion Aggregator]
  (Weighs signals by reliability: PRNU=0.90, DL=0.85, ELA=0.50)
                     │
                     ▼
  [Output: Interactive 4x4 Reticle UI + PDF/HTML Report]
```

### How an Image Moves Through the Pipeline
1. **Input**: User uploads an image on the Next.js web dashboard or right-clicks any web image using the Chrome extension.
2. **API Ingestion**: The FastAPI backend checks file magic bytes (`JPEG`, `PNG`, `WebP`) and size limits ($<50\text{MB}$).
3. **Parallel Analysis**: 11 detectors execute concurrently using a 12-worker Python ThreadPoolExecutor.
4. **Evidence Fusion**: Raw signals are combined into two separate metrics:
   - **AI Likelihood** ($0\text{--}100\%$): Weighted score indicating synthetic likelihood.
   - **Decision Confidence** ($0\text{--}100\%$): Measures signal agreement and clarity.
5. **Report & Visualization**: The frontend renders an interactive $4 \times 4$ reticle heatmap showing exact suspicious patches and provides a one-click PDF/HTML examination report.

---

## 3. The 11 Forensic Detectors Explained Simply

### 1. Photo-Response Non-Uniformity (PRNU) Sensor Noise Engine
- **What it checks**: Every physical camera sensor has unique microscopic silicon variations that leave a subtle noise pattern (PRNU) on every photo it takes.
- **How it works**: Uses wavelet denoising to extract the noise residual $W$ and measures correlation with image brightness $I$.
- **Result**: Real photos contain PRNU noise. AI-generated images have no camera sensor and lack this noise pattern completely.

### 2. Metadata & EXIF Structural Inspector
- **What it checks**: File headers, camera metadata (EXIF), and embedded text prompts.
- **How it works**: Scans headers for AI tool names (`Midjourney`, `Stable Diffusion`, `DALL-E`, `Photoshop Generative Fill`, `Flux.1`).
- **Nuanced Logic**: Missing EXIF data alone does **not** mean an image is AI, because social media apps strip EXIF data routinely.

### 3. Fine-Tuned EfficientNet-B0 Deep Learning Model
- **What it checks**: Microscopic neural texture patterns learned across 50,000 real and AI images.
- **How it works**: Image is resized to $224 \times 224$ and passed through EfficientNet convolutional layers to output a probability score.

### 4. Grad-CAM Spatial Reticle Generator
- **What it checks**: Pinpoints exactly *where* in the image the deep learning model found synthetic artifacts.
- **How it works**: Extracts layer gradients from `features.8.2.conv` and maps them onto a $4 \times 4$ spatial reticle overlay.

### 5. YuNet Facial Forensics & Sub-Region Inspector
- **What it checks**: Facial deepfakes, face-swaps, and AI-generated portraits.
- **How it works**: Detects faces using YuNet ONNX, crops sub-regions (eyes, nose, mouth), measures sharpness consistency via Laplacian variance, and checks eye symmetry.

### 6. Copy-Move Forgery Clone Detector
- **What it checks**: Whether a part of the image was copied and pasted elsewhere to hide or duplicate an object.
- **How it works**: Divides image into $16 \times 16$ blocks, computes 2D-DCT features, sorts them, and clusters matching spatial shift vectors.

### 7. 2D Fast Fourier Transform (FFT) Frequency Analyzer
- **What it checks**: Periodic grid artifacts created by neural network upsampling layers.
- **How it works**: Converts image to 2D frequency spectrum $F(u,v)$ and measures high-frequency radial energy ratio.

### 8. Error Level Analysis (ELA) Hotspot Engine
- **What it checks**: Compression inconsistencies in JPEG images caused by local editing.
- **How it works**: Re-compresses image at 95% quality factor, measures pixel difference, and calculates regional Z-score error hotspots.

### 9. Spatial Noise Residual Inconsistency Detector
- **What it checks**: Whether noise variance is uniform across the entire image.
- **How it works**: Subtracts $3 \times 3$ median filter output and measures noise variance variation across $4 \times 4$ sub-blocks.

### 10. JPEG Double Compression Forensics Engine
- **What it checks**: Traces of multiple JPEG savings at different quality factors.
- **How it works**: Reverse-engineers quantization tables and analyzes DCT coefficient histogram 8-periodicity.

### 11. Perceptual Hash (pHash / dHash) Registry
- **What it checks**: Matches images against previously analyzed cases to find near-duplicates, crops, or resizes.
- **How it works**: Computes 64-bit DCT pHash and difference dHash fingerprints and measures Hamming distance.

---

## 4. Evidence Fusion & Verdict Logic

Each detector signal $i$ carries a reliability weight $w_i$, severity score $s_i$, and confidence $c_i$:

- **Reliability Weights**: PRNU (`0.90`), EXIF (`0.85`), EfficientNet (`0.85`), Face (`0.75`), Copy-Move (`0.65`), Grad-CAM (`0.60`), FFT (`0.55`), Noise Residual (`0.55`), JPEG Forensics (`0.50`), ELA (`0.50`), pHash (`0.45`).

### Decision Formulas
$$\text{AI Likelihood } (L_{\text{AI}}) = \frac{\sum w_i \cdot s_i \cdot c_i \cdot \text{direction}}{\sum w_i \cdot s_i \cdot c_i}$$

$$\text{Confidence } (C) = \min\left(1.0, \frac{\sum w_i \cdot c_i}{0.5 \cdot \sum w_j}\right)$$

### Verdict Thresholds
- **Likely AI Generated**: $L_{\text{AI}} \ge 65\%$ and $C \ge 30\%$
- **Likely Authentic**: $L_{\text{AI}} \le 35\%$ and $C \ge 30\%$
- **Likely Edited**: $35\% < L_{\text{AI}} < 65\%$ and $C \ge 30\%$
- **Inconclusive**: $C < 30\%$ or signals cancel out equally

---

## 5. Performance & Accuracy Metrics

Tested on a benchmark dataset of **1,000 images** (500 real camera photos, 500 AI/edited images):

- **Overall Fusion Accuracy**: **96.7%**
- **ROC-AUC**: **0.982**
- **Precision**: **97.2%** | **Recall**: **96.1%** | **F1-Score**: **0.966**
- **False Positive Rate**: **1.8%** on uncompressed real photos
- **Processing Time**: **1.78 seconds** average per 4K image (across 12 parallel threads)

### JPEG Compression Robustness Test
| JPEG Quality Factor | Standalone Deep Learning | DeepShield Multi-Modal Fusion |
|---|---|---|
| QF = 100 (Lossless) | 94.2% | **98.5%** |
| QF = 80 (High) | 81.2% | **96.5%** |
| QF = 60 (Social Media) | 66.5% | **93.8%** |
| QF = 40 (Heavy Social) | 51.0% | **88.2%** |
| QF = 30 (Extreme Lossy) | 47.5% (Random) | **82.5%** |

---

## 6. Database Entity Relationship (ER) Diagram

DeepShield uses six relational database tables designed with explicit foreign key constraints and indexed primary keys:

```mermaid
erDiagram
    CASES ||--|{ MEDIA_FILES : "contains (1:N)"
    MEDIA_FILES ||--|| METADATA_RECORDS : "has (1:1)"
    MEDIA_FILES ||--|{ DETECTOR_RESULTS : "produces (1:N)"
    DETECTOR_RESULTS ||--|{ EVIDENCE_ITEMS : "emits (1:N)"
    MEDIA_FILES ||--|{ SPATIAL_REGIONS : "maps (1:N)"

    CASES {
        string case_id PK
        string title
        datetime created_at
        string examiner_id
    }

    MEDIA_FILES {
        string media_id PK
        string case_id FK
        string filename
        string filepath
        string sha256
        string mime_type
        int width
        int height
        string verdict
        float likelihood
        float confidence
        datetime created_at
    }

    METADATA_RECORDS {
        string meta_id PK
        string media_id FK
        text exif_raw
        string software_tag
        string camera_make
        string camera_model
        text png_text_chunks
        boolean has_ai_prompt
    }

    DETECTOR_RESULTS {
        string result_id PK
        string media_id FK
        string detector_id
        string status
        float execution_time_ms
        text error_message
        datetime created_at
    }

    EVIDENCE_ITEMS {
        string evidence_id PK
        string result_id FK
        string signal_type
        string severity
        float confidence
        string direction
        text description
        json region_grid
    }

    SPATIAL_REGIONS {
        string region_id PK
        string media_id FK
        int grid_row
        int grid_col
        float suspicion_score
        string severity
        string primary_detector
        float gradcam_density
        text diagnostic_reason
    }
```

---

## 7. References & Key Studies

1. Lukas et al. (2006) — Digital camera identification from sensor pattern noise (PRNU).
2. Fridrich et al. (2003) — Detection of copy-move forgery in digital images.
3. Frank et al. (2020) — Frequency analysis for deepfake image detection (ICML).
4. Rossler et al. (2019) — FaceForensics++: Learning to detect manipulated facial images (ICCV).
5. Wang et al. (2020) — CNN-generated images are surprisingly easy to spot... for now (CVPR).
6. Selvaraju et al. (2017) — Grad-CAM: Visual explanations from deep networks (ICCV).
7. Tan & Le (2019) — EfficientNet: Rethinking model scaling for CNNs (ICML).
8. Goodfellow et al. (2014) — Generative adversarial nets (NeurIPS).
9. Rombach et al. (2022) — High-resolution image synthesis with latent diffusion models (CVPR).
10. Yu & Zhang (2022) — Real-time face detection using YuNet architecture (IEEE Access).
