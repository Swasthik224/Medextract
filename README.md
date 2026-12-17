# MedExtract — Intelligent Clinical & Insurance OCR

**MedExtract** is a local-first document classification and structured information extraction system built with **PyTorch**, **PaddleOCR**, **OpenCV**, **RapidFuzz**, and **FastAPI**. It processes scanned or photographed medical bills, patient account statements, discharge summaries, and insurance cards—returning structured key-value fields, ICD-10 and CPT/HCPCS codes, confidence scores, and annotated bounding-box images without relying on external cloud APIs.

---



## Problem Statement

Healthcare billing and insurance workflows rely heavily on unstructured, scanned, or photographed paper documents—such as itemized hospital bills, patient account statements, discharge summaries, and insurance cards. Extracting critical fields (Member ID, Group Number, Policy Number, RxBIN, Payer/Insurer, Total Charges, and Insurance Adjustments) and medical codes (ICD-10 and CPT/HCPCS) manually is slow, repetitive, and prone to human error.

Standard off-the-shelf OCR tools only output raw, unstructured text dumps and struggle with:
- Varied document layouts across hospitals, clinics, and insurance providers.
- Real-world scan artifacts such as skew, uneven lighting, shadows, and background noise.
- Distinguishing between document types (`hospital_bill`, `discharge_summary`, `insurance_card`, `unknown`).
- Mapping extracted text accurately to its semantic field without confusing diagnoses or medical codes (for example, mistaking an ICD-10 code like `E11.9` or a diagnosis like `Acute Bronchitis` for a payer name).

---

## Why This Project?

MedExtract bridges the gap between raw OCR text and reliable, structured healthcare data extraction—while operating **100% locally** without sending sensitive medical records to third-party cloud APIs.

- **End-to-End Local Privacy:** Pairs local PaddleOCR inference with self-hosted PyTorch vision classifiers so patient and insurance documents never leave the local workstation.
- **Hybrid Classification Accuracy:** Combines keyword-based heuristics with a fine-tuned multi-class PyTorch image classifier (`ResNet-18` / `EfficientNet-B0`) using fused confidence scoring (`keyword_high_conf` / `fused_keyword_pytorch`).
- **Preprocessing + Spatial Key-Value Verification:** Uses OpenCV preprocessing (deskewing, denoising, illumination normalization) alongside spatial anchor matching (inline `Label: Value` and right/below neighbor bounds), fuzzy matching, regex rules, and clinical blocklists to reduce false positives.
- **Human-in-the-Loop Transparency:** Outputs per-field confidence scores, flags low-confidence extractions (`review_required`), and provides visual bounding-box overlays through an interactive FastAPI web dashboard.

---

## Who Are the Users and Why?

| User Group | Role / Context | Why They Use MedExtract |
| :--- | :--- | :--- |
| **Hospital Billing & Revenue Cycle Teams** | Medical billers, coders, and claims processors | Speeds up data entry from scanned bills and statements, extracts ICD-10/CPT codes automatically, and flags low-confidence fields for quick verification. |
| **Insurance Claims Analysts** | Health insurers and TPAs (Third-Party Administrators) | Classifies incoming documents (bills, discharge summaries, insurance cards) automatically and validates member IDs, group numbers, adjustments, and charges before adjudication. |
| **Clinic Front-Desk & Intake Staff** | Patient registration and administrative coordinators | Quickly captures policy details (Member ID, Group Number, RxBIN, Payer) from photographed insurance cards during patient check-in. |
| **Developers & Healthcare AI Engineers** | Technical teams building clinical document pipelines | Serves as a modular, local-first baseline (FastAPI + PyTorch + PaddleOCR) that can be trained on custom multi-class datasets and integrated into downstream EHR or underwriting systems. |
| **Patients & Caregivers** | Individuals reviewing personal medical bills | Helps break down confusing itemized hospital statements into structured charges, codes, and coverage details with clear visual highlighting. |

---

## Key Features

- **Document Preprocessing:** Automatic deskewing, color denoising, and morphological illumination normalization via OpenCV.
- **Multi-Class PyTorch Classifier:** Supports `ResNet-18` and `EfficientNet-B0` backbones with stratified train/validation splitting, `AdamW` + `CosineAnnealingLR`, temperature calibration, confusion matrix, and per-class Precision/Recall/F1 metrics.
- **Fused Decision Logic:** Uses high-confidence keyword signals directly (`> 0.90`) and fuses keyword + PyTorch softmax probabilities otherwise.
- **Structured Field & Code Extraction:** Extracts `member_id`, `group_number`, `policy_number`, `rx_bin`, `payer`, `total_amount`, `insurance_adjustment`, plus deduplicated **ICD-10** and **CPT/HCPCS** codes with bounding boxes.
- **Modern Web Dashboard (`static/index.html`):**
  - 40% / 60% desktop split layout (responsive single-column mobile layout)
  - Light/Dark mode toggle
  - Drag-and-drop upload with scan animation & image preview
  - Skeleton loaders, loading spinner, and inline error banners
  - Confidence-coded field cards (`≥80%` green, `60–79%` amber, `<60%` red)
  - Interactive ICD-10 (blue) and CPT (orange) chips with hover confidence
  - Toggleable annotated bounding-box overlay with legend
  - One-click **Download JSON** and **Download Annotated Image**

---

## Tech Stack

- **Backend & API:** Python 3.10+, FastAPI, Uvicorn
- **OCR & Vision:** PaddleOCR, PyTorch (`torch`, `torchvision`: `ResNet-18`, `EfficientNet-B0`), OpenCV (`opencv-python`), Pillow
- **Matching & Data:** RapidFuzz, NumPy, Pandas
- **Frontend:** HTML5, CSS3, Vanilla JavaScript (`static/index.html`)

---

## Project Structure

```text
medextract-ocr/
├── app.py                         # FastAPI server & REST endpoints (/api/health, /api/extract)
├── insurance_ocr_pipeline.py      # Hybrid PyTorch + PaddleOCR pipeline, training & eval CLI
├── prepare_multiclass_dataset.py  # Helper script to generate multi-class training manifests
├── static/
│   └── index.html                 # MedExtract web UI
├── checkpoints/                   # Saved PyTorch classifier checkpoints (.pt)
└── README.md
```

---

## Getting Started

### 1. Install Dependencies

```bash
pip install fastapi uvicorn python-multipart torch torchvision opencv-python pillow numpy pandas rapidfuzz paddleocr paddlepaddle
```

### 2. Run the Web Application

```bash
python app.py
```

Open your browser at **`http://127.0.0.1:8000`**. Upload a document image (`JPG`, `PNG`, `TIFF`, `WEBP` • max 15 MB) and click **Extract Data**.

### 3. Run from the CLI

**Train the multi-class PyTorch classifier (20 epochs, 80/20 split):**
```bash
python insurance_ocr_pipeline.py \
  --dataset-dir "path/to/archive1/Data" \
  --train-pt \
  --backbone resnet18 \
  --epochs 20 \
  --lr 1e-4 \
  --min-lr 3e-5 \
  --val-split 0.2 \
  --weights "checkpoints/doc_classifier_4class.pt"
```

**Evaluate saved weights & print confusion matrix:**
```bash
python insurance_ocr_pipeline.py \
  --dataset-dir "path/to/archive1/Data" \
  --eval-pt \
  --weights "checkpoints/doc_classifier_4class.pt"
```

**Extract a single image and save annotated bounding-box visualization:**
```bash
python insurance_ocr_pipeline.py \
  --image "path/to/document.jpg" \
  --weights "checkpoints/doc_classifier_4class.pt" \
  --save-vis "annotated_output.jpg"
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the MedExtract web dashboard (`static/index.html`) |
| `GET` | `/api/health` | Returns API status, active engine, and whether a PyTorch checkpoint is loaded |
| `POST` | `/api/extract` | Accepts multipart image upload (`file`) and returns structured JSON + base64 original & annotated images |

---

