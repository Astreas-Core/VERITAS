<div align="center">

# VERITAS — Neural Image Forensics OS

### *Trust What You See. Verify What You Doubt.*

An AI-powered digital trust and synthetic-image forensics platform combining a **3-backbone deep learning ensemble** (`CLIP ViT-B/16` + `EfficientNet-B0` + `ViT-Tiny`), **14×14 spatial saliency heatmaps**, **IPTC/XMP/C2PA provenance inspection**, and an interactive **Flask Forensics Studio**.

[![PyTorch](https://img.shields.io/badge/PyTorch-2.11.0%2Bcu128-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CLIP ViT-B/16](https://img.shields.io/badge/Backbone-CLIP%20ViT--B%2F16-F59E0B?style=for-the-badge)](https://huggingface.co/timm)
[![Validation Accuracy](https://img.shields.io/badge/Val%20Accuracy-95.36%25-10B981?style=for-the-badge)](#benchmarks)
[![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.9887-3B82F6?style=for-the-badge)](#benchmarks)
[![Training Corpus](https://img.shields.io/badge/Corpus-42%2C731%20Images-141413?style=for-the-badge)](#dataset-evolution)

[**Architecture**](#-system-architecture) · [**Benchmarks**](#-benchmarks) · [**Forensics Studio**](#-forensics-studio-features) · [**Timeline**](#-development-timeline) · [**Quickstart**](#-quickstart)

</div>

---

## ⚡ Performance Evolution (`v1` → `v5`)

```mermaid
xychart-beta
    title "VERITAS Validation Accuracy Progression (%)"
    x-axis ["v1 Baseline (Frozen)", "v2 Full Fine-Tune", "v3 + CLIP + Modern", "v5 + Flux + GPT-Img-1"]
    y-axis "Accuracy (%)" 70 --> 100
    bar [77.86, 88.48, 95.22, 95.36]
    line [77.86, 88.48, 95.22, 95.36]
```

| Version | Key Upgrade | Val Accuracy | F1 Score | ROC-AUC | Unseen Screenshot FPR |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **v1** | Frozen backbones, 2 epochs, square resize | 77.86% | 78.50% | — | 79.43% |
| **v2** | Full-backbone fine-tune, cosine warmup, aspect-preserving crop | 88.48% | 88.08% | 0.9418 | 51.85% |
| **v2.5** | Leak-free screenshot domain adaptation (`644` train / `146` holdout) | 88.50% | 88.34% | 0.9419 | **0.68%** |
| **v3** | Added **CLIP ViT-B/16** + `13,999` modern AI-vs-Real images | 95.22% | 94.45% | 0.9846 | 2.05% |
| **v5 (Live)** | Added **Flux.1-dev**, **DALL·E 3**, **GPT-Image-1**, `RandomScreenshotSim`, 2-view TTA | **95.36%** | **94.76%** | **0.9887** | **1.37%** |

---

## 🧠 System Architecture

```mermaid
flowchart LR
    A["Input Image<br/>(Upload / Ctrl+V / URL)"] --> B["2-View TTA<br/>CenterCrop + Full-Frame"]
    A --> P["Metadata & Provenance<br/>IPTC · XMP · EXIF · C2PA"]

    B --> M1["CLIP ViT-B/16<br/>Weight: 0.65"]
    B --> M2["EfficientNet-B0<br/>Weight: 0.175"]
    B --> M3["ViT-Tiny<br/>Weight: 0.175"]

    M1 --> S["CLIP blocks[-2]<br/>14×14 Saliency Heatmap"]
    M1 --> E["Soft-Voting Ensemble<br/>Threshold: 0.36"]
    M2 --> E
    M3 --> E

    E --> F{"Provenance<br/>Fusion"}
    P --> F
    F --> O["Final Verdict + Per-Model Votes<br/>+ Heatmap + EXIF Report"]
```

---

## 📊 Benchmarks

### Unseen Holdout Evaluation (`v4` & `v5`)

| Holdout Set | Images | Accuracy / Pass Rate | Notes |
| :--- | :---: | :---: | :--- |
| **Flux.1-dev Portraits** (`v4` holdout) | 150 | **100.00%** | 99.33% even after 380px JPEG q55 degradation |
| **Real Human Faces** (`v5` holdout) | 150 | **100.00%** | 99.20% even after 380px JPEG q55 degradation |
| **DALL·E 3** (`v5` holdout) | 100 | **98.00%** | Completely unseen during training |
| **GPT-Image-1 (ChatGPT)** (`v5` holdout) | 100 | **93.00%** | Visual-only (100% when C2PA/IPTC intact) |
| **Modern AI-vs-Real** (`v3` holdout) | 1,400 | **99.36%** | 0.9993 ROC-AUC |
| **Real Desktop/Browser Screenshots** | 146 | **98.63%** | **1.37% false-positive rate** (down from 79.43%) |

<details>
<summary><b>📈 Click to expand full per-generator breakdown & dataset corpus</b></summary>

#### Dataset Evolution (`train_v5.csv`: 42,731 images · `validation_v5.csv`: 8,038 images)
- **Tiny-GenImage:** 28,000 images (`Real`, `ADM`, `BigGAN`, `GLIDE`, `Midjourney`, `SD 1.5`, `VQDM`, `Wukong`)
- **Personal & Browser Screenshots:** 928 images (70/15/15 leak-free split)
- **Modern AI-vs-Real (`Parveshiiii/AI-vs-Real`):** 13,999 images
- **Human Portraits (`gaunernst/flux-dev-portrait` + `TheKernel01/140k-Real-and-Fake-Faces`):** 5,500 images
- **OpenAI Modern (`Tungtom2004/Output_dataset_gptImage1` + `ehristoforu/dalle-3-images`):** 3,500 images

</details>

---

## 🖥️ Forensics Studio Features

- **01 · Neural Studio:**
  - **Holographic HUD Scanner** with live cycling backbone telemetry.
  - **Interactive Forensics Lenses:** `Original` · `Heatmap` (CLIP `blocks[-2]` 14×14 spatial saliency) · `Edges` (Sobel) · `Noise` (High-Pass).
  - **Hover Split-Slider Compare:** Move your cursor across the image to compare Original vs. any active lens without clicking.
  - **2.4× Pixel Loupe**, **`Ctrl + V` Clipboard Paste**, **Direct Image URL Scanner** (`/api/analyze-url`), and **Session History Strip**.
  - **Provenance & EXIF Inspector:** Parses IPTC, XMP, EXIF, and C2PA/JUMBF markers (`OpenAI / DALL-E`, `Made with Google AI`, `trainedAlgorithmicMedia`, `Midjourney`, `Stable Diffusion`, `Adobe Firefly`) and fuses confirmed AI provenance into the verdict.
- **02 · Threshold Lab:** Live decision-threshold simulator (`20%–80%`), preset modes, dynamic confusion matrix, and per-generator accuracy bars.
- **03 · Neural Core:** Interactive inspector for `CLIP ViT-B/16`, `EfficientNet-B0`, and `ViT-Tiny` specs and `v1 → v5` training progression.
- **04 · Timeline:** Animated alternating vertical spine timeline covering **Phases 01–13** with click-to-expand deliverables.
- **Dark Carbon-Amber & Light Editorial Themes** with persistent toggle.

---

## 🗺️ Development Timeline

<details>
<summary><b>🕒 Click to expand Phases 01 – 13</b></summary>

1. **PHASE 01 — Project Foundation** (`COMPLETED`) — Uncertainty-aware digital trust concept & architecture.
2. **PHASE 02 — Environment & Infrastructure** (`COMPLETED`) — PyTorch + CUDA GPU setup and modular repo structure.
3. **PHASE 03 — Dataset Engineering** (`COMPLETED`) — Tiny-GenImage 28K dataset preparation and manifests.
4. **PHASE 04 — Initial DL Baselines** (`COMPLETED`) — EfficientNet-B0 and ViT-Tiny baseline training.
5. **PHASE 05 — Ensemble Intelligence** (`COMPLETED`) — Soft-voting ensemble and Genetic Algorithm weight tuning.
6. **PHASE 06 — Experimental Evaluation & Audits** (`COMPLETED`) — 33+ experiments including calibration and SHA-256 leakage audits.
7. **PHASE 07 — Unseen-Generator Research** (`COMPLETED`) — Leave-one-generator-out (`Midjourney`) generalization splits.
8. **PHASE 08 — Full-Backbone Retraining (`v2`)** (`COMPLETED`) — Unfroze all layers, cosine warmup, AMP FP16 → `88.48%` Acc.
9. **PHASE 09 — Screenshot Domain Fix** (`COMPLETED`) — Eliminated UI false positives (`79.43%` → `1.37%` FPR).
10. **PHASE 10 — CLIP ViT-B/16 Integration (`v3`)** (`COMPLETED`) — 3-model ensemble + modern AI-vs-Real → `95.22%` Acc.
11. **PHASE 11 — Flux, GPT-Image-1 & TTA (`v4`–`v5`)** (`COMPLETED`) — Portrait & OpenAI datasets + `RandomScreenshotSim` → `0.9887` AUC.
12. **PHASE 12 — VERITAS Forensics OS Web App** (`COMPLETED`) — 4-tab interactive Studio, Heatmap, Split-Slider, URL Scanner & Themes.
13. **PHASE 13 — Provenance & Frontier Research** (`IN PROGRESS`) — Live IPTC/XMP/C2PA fusion; ongoing research on stripped-metadata casual AI selfies and proprietary SynthID watermarks.

</details>

---

## 🚀 Quickstart

<details>
<summary><b>⚙️ Run locally or retrain</b></summary>

```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Launch the VERITAS Forensics Studio web app
python web\app.py
# Open http://127.0.0.1:5000
```

### Training Scripts
- `src/ai/train_finetune.py` — Full-backbone EfficientNet-B0 training
- `src/ai/train_vit_finetune.py` — Full-backbone ViT-Tiny training
- `src/ai/train_clip.py` — CLIP ViT-B/16 training (`--epochs 2 --resume`)
- `src/ai/optimize_ensemble_v4.py` — 3-model ensemble weight & threshold optimization
- `src/ai/evaluate_gpt_holdout.py` — Unseen GPT-Image-1 & DALL·E 3 holdout evaluation

</details>

---

<div align="center">

*VERITAS provides evidence-based authenticity indicators, not absolute guarantees. Built for transparent digital trust research.*

</div>
