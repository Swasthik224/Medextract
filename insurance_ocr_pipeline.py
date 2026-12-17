import os

# Must be set before importing paddle / paddleocr to avoid oneDNN PIR attribute errors on CPU
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("FLAGS_enable_pir_api", "0")
os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from paddleocr import PaddleOCR
from PIL import Image
from rapidfuzz import fuzz
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights, ResNet18_Weights

DOC_CLASSES: List[str] = ["hospital_bill", "discharge_summary", "insurance_card", "unknown"]
CLASS_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(DOC_CLASSES)}


# ==========================================
# 1. PYTORCH BACKBONE & DATASET
# ==========================================
def build_backbone(backbone_name: str, num_classes: int = len(DOC_CLASSES), pretrained: bool = True) -> Tuple[nn.Module, Any]:
    name = backbone_name.lower().strip()
    if name == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        transform = EfficientNet_B0_Weights.DEFAULT.transforms()
        return model, transform

    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    transform = ResNet18_Weights.DEFAULT.transforms()
    return model, transform


class MultiDocDataset(Dataset):
    """Loads multi-class document samples from bills, discharge_summaries, and optional manifest/cards."""

    def __init__(self, samples: List[Tuple[Path, int]], transform: Any = None) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        tensor = self.transform(rgb) if self.transform else torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float() / 255.0
        return tensor, label


def collect_dataset_samples(dataset_dir: str) -> List[Tuple[Path, int]]:
    root = Path(dataset_dir)
    samples: List[Tuple[Path, int]] = []

    # 1. Hospital Bills
    bills_csv = root / "medical_bills_ground_truth.csv"
    bills_dir = root / "bills"
    if bills_csv.exists() and bills_dir.exists():
        df_bills = pd.read_csv(bills_csv)
        for _, row in df_bills.iterrows():
            fname = str(row.get("filename", "")).strip()
            p = bills_dir / fname
            if fname and p.exists():
                samples.append((p, CLASS_TO_IDX["hospital_bill"]))

    # 2. Discharge Summaries
    disc_csv = root / "discharge_summaries_ground_truth.csv"
    disc_dir = root / "discharge_summaries"
    if disc_csv.exists() and disc_dir.exists():
        df_disc = pd.read_csv(disc_csv)
        for _, row in df_disc.iterrows():
            fname = str(row.get("filename", "")).strip()
            p = disc_dir / fname
            if fname and p.exists():
                samples.append((p, CLASS_TO_IDX["discharge_summary"]))

    # 3. Optional extra labeled CSV if present (columns: image_path, label)
    extra_csv = root / "extra_doc_labels.csv"
    if extra_csv.exists():
        df_extra = pd.read_csv(extra_csv)
        for _, row in df_extra.iterrows():
            lbl = str(row.get("label", "unknown")).strip()
            if lbl in CLASS_TO_IDX:
                p = Path(str(row.get("image_path", "")))
                if not p.is_absolute():
                    p = root / p
                if p.exists():
                    samples.append((p, CLASS_TO_IDX[lbl]))

    if not samples:
        raise FileNotFoundError(f"No valid labeled document images found under: {dataset_dir}")

    return samples


def compute_confusion_matrix(y_true: List[int], y_pred: List[int], num_classes: int = len(DOC_CLASSES)) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def print_classification_report(cm: np.ndarray) -> float:
    total = int(cm.sum())
    correct = int(np.trace(cm))
    acc = correct / max(total, 1)

    print(f"\nOverall Accuracy: {acc:.2%} ({correct}/{total})")
    print("\nConfusion Matrix (Rows = Actual, Cols = Predicted):")
    header = "Actual \\ Pred".ljust(20) + " ".join(c[:12].rjust(13) for c in DOC_CLASSES)
    print(header)
    for i, cname in enumerate(DOC_CLASSES):
        row_str = cname[:19].ljust(20) + " ".join(f"{int(cm[i, j]):13d}" for j in range(len(DOC_CLASSES)))
        print(row_str)

    print("\nPer-Class Metrics:")
    for i, cname in enumerate(DOC_CLASSES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec) / max(prec + rec, 1e-8)
        support = int(cm[i, :].sum())
        print(f"  {cname:<18} | Precision: {prec:.2%} | Recall: {rec:.2%} | F1: {f1:.2%} | Support: {support}")

    return acc


def train_pytorch_classifier(
    dataset_dir: str,
    out_weights: str,
    backbone: str = "resnet18",
    epochs: int = 20,
    lr: float = 1e-4,
    min_lr: float = 3e-5,
    val_split: float = 0.2,
    batch_size: int = 16,
    seed: int = 42,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_samples = collect_dataset_samples(dataset_dir)

    by_class: Dict[int, List[Tuple[Path, int]]] = {}
    for sample in all_samples:
        by_class.setdefault(sample[1], []).append(sample)

    train_samples: List[Tuple[Path, int]] = []
    val_samples: List[Tuple[Path, int]] = []

    for _, items in by_class.items():
        perm = np.random.permutation(len(items))
        n_val = max(1, int(round(len(items) * val_split))) if len(items) > 1 else 0
        val_idx = set(perm[:n_val].tolist())
        for i, item in enumerate(items):
            if i in val_idx:
                val_samples.append(item)
            else:
                train_samples.append(item)

    model, transform = build_backbone(backbone, num_classes=len(DOC_CLASSES), pretrained=True)
    model.to(device)

    train_ds = MultiDocDataset(train_samples, transform=transform)
    val_ds = MultiDocDataset(val_samples, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=min_lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    out_path = Path(out_weights)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Training {backbone} on {device} | Train: {len(train_ds)} | Val: {len(val_ds)} | Epochs: {epochs}")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for imgs, targets in train_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)

        scheduler.step()
        avg_loss = train_loss / max(len(train_ds), 1)
        cur_lr = optimizer.param_groups[0]["lr"]

        model.eval()
        val_correct = 0
        val_total = 0
        with torch.inference_mode():
            for imgs, targets in val_loader:
                imgs, targets = imgs.to(device), targets.to(device)
                preds = torch.argmax(model(imgs), dim=1)
                val_correct += int((preds == targets).sum().item())
                val_total += int(targets.size(0))

        val_acc = val_correct / max(val_total, 1)
        print(f"Epoch {epoch:02d}/{epochs:02d} | LR: {cur_lr:.2e} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.2%}")

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "backbone": backbone,
                    "classes": DOC_CLASSES,
                    "state_dict": model.state_dict(),
                    "val_acc": best_val_acc,
                },
                str(out_path),
            )

    print(f"\nSaved best checkpoint ({best_val_acc:.2%} val acc) to {out_path}")
    evaluate_pytorch_classifier(dataset_dir=dataset_dir, weights_path=str(out_path), val_split=val_split, seed=seed)


def evaluate_pytorch_classifier(
    dataset_dir: str,
    weights_path: str,
    val_split: float = 0.2,
    batch_size: int = 16,
    seed: int = 42,
) -> None:
    if not Path(weights_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(weights_path, map_location=device)
    backbone = ckpt.get("backbone", "resnet18") if isinstance(ckpt, dict) else "resnet18"
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

    model, transform = build_backbone(backbone, num_classes=len(DOC_CLASSES), pretrained=False)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    all_samples = collect_dataset_samples(dataset_dir)
    by_class: Dict[int, List[Tuple[Path, int]]] = {}
    for sample in all_samples:
        by_class.setdefault(sample[1], []).append(sample)

    val_samples: List[Tuple[Path, int]] = []
    for _, items in by_class.items():
        perm = np.random.permutation(len(items))
        n_val = max(1, int(round(len(items) * val_split))) if len(items) > 1 else 0
        for idx in perm[:n_val].tolist():
            val_samples.append(items[idx])

    loader = DataLoader(MultiDocDataset(val_samples, transform=transform), batch_size=batch_size, shuffle=False, num_workers=0)
    y_true: List[int] = []
    y_pred: List[int] = []

    with torch.inference_mode():
        for imgs, targets in loader:
            imgs = imgs.to(device)
            preds = torch.argmax(model(imgs), dim=1).cpu().numpy().tolist()
            y_pred.extend(preds)
            y_true.extend(targets.numpy().tolist())

    cm = compute_confusion_matrix(y_true, y_pred, num_classes=len(DOC_CLASSES))
    print_classification_report(cm)


class PyTorchDocumentClassifier:
    """Inference wrapper with temperature-calibrated probabilities."""

    def __init__(
        self,
        weights_path: Optional[str] = None,
        backbone: str = "resnet18",
        temperature: float = 1.0,
        device: Optional[str] = None,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.temperature = max(float(temperature), 1e-3)
        chosen_backbone = backbone

        ckpt_obj = None
        if weights_path and Path(weights_path).exists():
            ckpt_obj = torch.load(weights_path, map_location=self.device)
            if isinstance(ckpt_obj, dict) and "backbone" in ckpt_obj:
                chosen_backbone = ckpt_obj["backbone"]

        model, transform = build_backbone(chosen_backbone, num_classes=len(DOC_CLASSES), pretrained=True)
        self.transform = transform

        if ckpt_obj is not None:
            state_dict = ckpt_obj["state_dict"] if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj else ckpt_obj
            model.load_state_dict(state_dict)

        self.model = model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict_distribution(self, image_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        logits = self.model(tensor) / self.temperature
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy().astype(np.float64)
        return probs


# ==========================================
# 2. IMAGE PREPROCESSING
# ==========================================
class DocumentPreprocessor:
    @staticmethod
    def normalize_illumination(gray: np.ndarray) -> np.ndarray:
        dilated = cv2.dilate(gray, np.ones((15, 15), np.uint8))
        bg = cv2.medianBlur(dilated, 31)
        diff = 255 - cv2.absdiff(gray, bg)
        return cv2.normalize(diff, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    @staticmethod
    def deskew(image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        coords = np.column_stack(np.where(thresh > 0))
        if len(coords) < 100:
            return image

        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle

        if 0.5 < abs(angle) < 15.0:
            h, w = image.shape[:2]
            center = (w // 2, h // 2)
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            image = cv2.warpAffine(
                image, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )
        return image

    def process(self, image_path: str) -> np.ndarray:
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        img = self.deskew(img)
        denoised = cv2.fastNlMeansDenoisingColored(img, None, 7, 7, 7, 21)
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        l_norm = self.normalize_illumination(l_channel)
        return cv2.cvtColor(cv2.merge([l_norm, a_channel, b_channel]), cv2.COLOR_LAB2BGR)


# ==========================================
# 3. HYBRID EXTRACTOR + FUSED DECISION LOGIC
# ==========================================
class InsuranceDocumentExtractor:
    PAYER_BLOCKLIST_TERMS: Tuple[str, ...] = (
        "group no", "group #", "group id", "grp", "policy no", "policy #",
        "member id", "subscriber id", "patient id", "account no", "acct",
        "diagnosis", "diagnoses", "primary diagnosis", "final diagnosis",
        "chief complaint", "hospital course", "discharge summary", "medications",
        "statement", "itemized", "balance due", "total charges", "icd-10", "icd10", "cpt",
        "acute", "chronic", "bronchitis", "pneumonia", "hypertension", "diabetes",
        "asthma", "infection", "fracture", "syndrome", "disorder", "disease",
        "inflammation", "pain", "fever", "cough", "injury", "unspecified",
    )

    def __init__(
        self,
        pytorch_weights_path: Optional[str] = None,
        backbone: str = "resnet18",
        temperature: float = 1.0,
        keyword_high_conf_threshold: float = 0.90,
        keyword_fusion_weight: float = 0.55,
    ) -> None:
        self.ocr = PaddleOCR(use_textline_orientation=True, lang="en")
        self.preprocessor = DocumentPreprocessor()
        self.classifier = PyTorchDocumentClassifier(
            weights_path=pytorch_weights_path,
            backbone=backbone,
            temperature=temperature,
        )
        self.keyword_high_conf_threshold = keyword_high_conf_threshold
        self.keyword_fusion_weight = float(np.clip(keyword_fusion_weight, 0.0, 1.0))

        self.doc_keywords: Dict[str, List[str]] = {
            "discharge_summary": [
                "discharge summary", "hospital course", "chief complaint",
                "discharge instructions", "admission diagnosis", "medications",
            ],
            "hospital_bill": [
                "patient account statement", "itemized", "balance due",
                "total charges", "cpt", "insurance adjustment", "amount due",
            ],
            "insurance_card": [
                "member id", "subscriber id", "rxbin", "rxpcn", "copay", "deductible", "group no",
            ],
        }

        self.patterns: Dict[str, re.Pattern] = {
            "icd10": re.compile(r"\b([A-TV-Z][0-9][0-9AB](?:\.[0-9A-TV-Z]{1,4})?)\b"),
            "cpt": re.compile(r"\b(\d{5}|[A-V]\d{4})\b"),
            "member_id": re.compile(r"\b([A-Z]{2,4}[-_]?[0-9]{6,12}|[0-9]{9,12})\b"),
            "group_number": re.compile(r"\b((?:GRP|GROUP)[-_]?[A-Z0-9]{3,12}|[A-Z0-9]{5,10})\b", re.IGNORECASE),
            "rx_bin": re.compile(r"\b([0-9]{6})\b"),
            "currency": re.compile(r"\$\s?([0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]{2})?)|(?<!\w)([0-9]{1,4}\.[0-9]{2})(?!\w)"),
        }

        self.id_like_token = re.compile(
            r"^(?:GRP|GROUP|POL|POLICY|MEM|SUB|ID|RX|ACCT|MRN)[-_]?[A-Z0-9]*$", re.IGNORECASE
        )

        self.anchors: Dict[str, List[str]] = {
            "member_id": [
                "member id", "subscriber id", "id#", "patient id",
                "account no", "account #", "acct", "acct no", "mrn", "chart no", "member",
            ],
            "group_number": [
                "group", "grp", "group no", "group #", "group id", "grp no", "grp #",
            ],
            "policy_number": [
                "policy", "policy no", "policy #", "plan id", "policy id", "contract no",
            ],
            "rx_bin": [
                "bin", "rxbin", "rx bin", "rx bin #", "bin #",
            ],
            "payer": [
                "insurance", "payer", "carrier", "plan name", "insurer",
                "insurance company", "health plan", "primary insurer", "benefit plan",
            ],
            "total_amount": [
                "total charges", "total due", "balance due", "amount due",
                "total", "net charges", "total billed", "amount owed", "statement total",
            ],
            "insurance_adjustment": [
                "insurance adjustment", "plan paid", "insurance paid", "adjustments",
                "adjustment", "adj", "plan discount", "contractual adjustment",
                "write-off", "write off", "discount", "credit",
            ],
        }

    def _compute_keyword_distribution(self, full_text: str) -> Tuple[np.ndarray, str, float]:
        text_lower = full_text.lower()
        scores = np.zeros(len(DOC_CLASSES), dtype=np.float64)

        for label, phrases in self.doc_keywords.items():
            idx = CLASS_TO_IDX[label]
            hits = sum(1 for kw in phrases if kw in text_lower)
            fuzzy_best = max((fuzz.partial_ratio(text_lower, kw) / 100.0 for kw in phrases), default=0.0)
            raw_score = min(1.0, hits * 0.45 + (0.35 if fuzzy_best >= 0.90 else 0.0))
            scores[idx] = raw_score

        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])

        if best_score <= 0.0:
            probs = np.array([0.1, 0.1, 0.1, 0.7], dtype=np.float64)
            return probs, "unknown", 0.0

        exp_s = np.exp((scores - np.max(scores)) * 4.0)
        probs = exp_s / np.sum(exp_s)
        return probs, DOC_CLASSES[best_idx], round(min(1.0, best_score), 4)

    def _classify_document(self, full_text: str, image_bgr: np.ndarray) -> Tuple[str, float, str]:
        kw_probs, kw_label, kw_conf = self._compute_keyword_distribution(full_text)

        if kw_conf > self.keyword_high_conf_threshold:
            return kw_label, round(kw_conf, 4), "keyword_high_conf"

        pt_probs = self.classifier.predict_distribution(image_bgr)
        w_kw = self.keyword_fusion_weight
        w_pt = 1.0 - w_kw
        fused_probs = w_kw * kw_probs + w_pt * pt_probs

        fused_idx = int(np.argmax(fused_probs))
        fused_conf = float(fused_probs[fused_idx])
        return DOC_CLASSES[fused_idx], round(fused_conf, 4), "fused_keyword_pytorch"

    def _is_valid_candidate(self, field_name: str, text: str) -> bool:
        cleaned = text.strip()
        if not cleaned:
            return False

        if field_name == "payer":
            lower = cleaned.lower()
            tokens = set(re.findall(r"[a-z0-9\-]+", lower))
            if (
                self.id_like_token.match(cleaned)
                or cleaned.isdigit()
                or cleaned.endswith(":")
                or len(cleaned) < 2
                or any(term in lower for term in self.PAYER_BLOCKLIST_TERMS)
                or bool(tokens.intersection({
                    "acute", "chronic", "bronchitis", "pneumonia", "diagnosis",
                    "icd", "icd10", "cpt", "statement", "patient", "discharge", "medications",
                }))
            ):
                return False

        return True

    @staticmethod
    def _extract_regex_value(pattern: Optional[re.Pattern], text: str) -> Optional[str]:
        if not pattern:
            return text
        match = pattern.search(text)
        if not match:
            return None
        for grp in match.groups():
            if grp is not None:
                return grp
        return match.group(0)

    def _find_value_near_anchor(
        self,
        field_name: str,
        ocr_items: List[Dict[str, Any]],
        anchor_keywords: List[str],
        used_indices: Set[int],
        value_regex: Optional[re.Pattern] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[int]]:
        best_match: Optional[Dict[str, Any]] = None
        best_score = 0.0
        best_cand_idx: Optional[int] = None

        for idx, item in enumerate(ocr_items):
            text_clean = item["text"].lower().strip(":")
            label_sim = max(fuzz.partial_ratio(text_clean, kw) for kw in anchor_keywords)
            if label_sim < 82:
                continue

            # Case A: Inline "Label: Value" inside a single OCR box
            if ":" in item["text"] and idx not in used_indices:
                candidate_val = item["text"].split(":", 1)[1].strip()
                if self._is_valid_candidate(field_name, candidate_val):
                    extracted = self._extract_regex_value(value_regex, candidate_val)
                    if extracted is not None:
                        score = item["confidence"] * (label_sim / 100.0)
                        if score > best_score:
                            best_score = score
                            best_cand_idx = idx
                            best_match = {
                                "value": extracted,
                                "confidence": round(score, 4),
                                "bbox": item["bbox"],
                            }

            # Case B: Neighboring OCR box to the right or immediately below
            ax1, ay1, ax2, ay2 = item["rect"]
            a_center_y = (ay1 + ay2) / 2
            a_height = max(ay2 - ay1, 10)

            for j, cand in enumerate(ocr_items):
                if idx == j or j in used_indices:
                    continue
                cx1, cy1, cx2, cy2 = cand["rect"]
                c_center_y = (cy1 + cy2) / 2

                is_right = (
                    (cx1 >= ax2 - 15)
                    and (cx1 - ax2 < 420)
                    and (abs(c_center_y - a_center_y) < a_height * 0.9)
                )
                is_below = (
                    (cy1 >= ay2 - 5)
                    and (cy1 - ay2 < a_height * 1.9)
                    and (abs(cx1 - ax1) < 150)
                )

                if is_right or is_below:
                    cand_text = cand["text"].strip()
                    if not self._is_valid_candidate(field_name, cand_text):
                        continue

                    extracted = self._extract_regex_value(value_regex, cand_text)
                    if extracted is None:
                        continue

                    score = cand["confidence"] * (label_sim / 100.0)
                    if score > best_score:
                        best_score = score
                        best_cand_idx = j
                        best_match = {
                            "value": extracted,
                            "confidence": round(score, 4),
                            "bbox": cand["bbox"],
                        }

        return best_match, best_cand_idx

    @staticmethod
    def _normalize_ocr_output(raw_ocr: Any) -> List[Any]:
        normalized = []
        if not raw_ocr:
            return normalized

        items = raw_ocr if isinstance(raw_ocr, list) else [raw_ocr]
        for entry in items:
            if hasattr(entry, "json") and isinstance(entry.json, dict):
                entry = entry.json.get("res", entry.json)

            if isinstance(entry, dict) and "rec_texts" in entry:
                texts = entry.get("rec_texts", [])
                scores = entry.get("rec_scores", [1.0] * len(texts))
                polys = entry.get("rec_polys", entry.get("dt_polys", []))
                for poly, text, conf in zip(polys, texts, scores):
                    bbox = poly.tolist() if hasattr(poly, "tolist") else poly
                    normalized.append((bbox, (text, conf)))
            elif isinstance(entry, list):
                for line in entry:
                    if isinstance(line, (list, tuple)) and len(line) >= 2:
                        bbox, rec = line[0], line[1]
                        if isinstance(rec, (list, tuple)) and len(rec) >= 2:
                            normalized.append((bbox, (rec[0], rec[1])))
        return normalized

    def extract(self, image_path: str, vis_output_path: Optional[str] = None) -> Dict[str, Any]:
        clean_img = self.preprocessor.process(image_path)
        try:
            raw_ocr = self.ocr.predict(clean_img) if hasattr(self.ocr, "predict") else self.ocr.ocr(clean_img)
            raw_results = self._normalize_ocr_output(raw_ocr)
        except Exception as exc:
            print(f"[WARN] OCR fallback triggered for {image_path}: {exc}")
            raw_results = []

        ocr_items: List[Dict[str, Any]] = []
        full_text_lines: List[str] = []

        for bbox, (text, conf) in raw_results:
            xs = [pt[0] for pt in bbox]
            ys = [pt[1] for pt in bbox]
            ocr_items.append({
                "text": str(text),
                "confidence": float(conf),
                "bbox": [[int(x), int(y)] for x, y in bbox],
                "rect": [min(xs), min(ys), max(xs), max(ys)],
            })
            full_text_lines.append(str(text))

        full_text = "\n".join(full_text_lines)
        doc_type, doc_type_conf, decision_mode = self._classify_document(full_text, clean_img)

        icd_codes: List[Dict[str, Any]] = []
        cpt_codes: List[Dict[str, Any]] = []
        seen_icd: Set[str] = set()
        seen_cpt: Set[str] = set()

        for item in ocr_items:
            for match in self.patterns["icd10"].finditer(item["text"]):
                code = match.group(1)
                if len(code) >= 3 and not code.startswith(("P0", "B0")) and code not in seen_icd:
                    seen_icd.add(code)
                    icd_codes.append({
                        "code": code,
                        "confidence": round(item["confidence"], 4),
                        "bbox": item["bbox"],
                    })

            if not any(w in item["text"].lower() for w in ["street", "ave", "blvd", "road", "zip", "ny", "ca", "tx"]):
                for match in self.patterns["cpt"].finditer(item["text"]):
                    code = match.group(1)
                    if code.isdigit() and 100 <= int(code) <= 99499 and code not in seen_cpt:
                        seen_cpt.add(code)
                        cpt_codes.append({
                            "code": code,
                            "confidence": round(item["confidence"], 4),
                            "bbox": item["bbox"],
                        })

        used_indices: Set[int] = set()
        extracted_fields: Dict[str, Optional[Dict[str, Any]]] = {}

        field_specs: List[Tuple[str, Optional[re.Pattern]]] = [
            ("group_number", self.patterns["group_number"]),
            ("member_id", self.patterns["member_id"]),
            ("policy_number", None),
            ("rx_bin", self.patterns["rx_bin"]),
            ("payer", None),
            ("total_amount", self.patterns["currency"]),
            ("insurance_adjustment", self.patterns["currency"]),
        ]

        for field_name, regex_pat in field_specs:
            val_obj, used_idx = self._find_value_near_anchor(
                field_name=field_name,
                ocr_items=ocr_items,
                anchor_keywords=self.anchors[field_name],
                used_indices=used_indices,
                value_regex=regex_pat,
            )
            extracted_fields[field_name] = val_obj
            if used_idx is not None:
                used_indices.add(used_idx)

        if vis_output_path:
            self._save_visualization(clean_img, extracted_fields, icd_codes, cpt_codes, vis_output_path)

        return {
            "source_file": Path(image_path).name,
            "document_type": doc_type,
            "document_type_confidence": doc_type_conf,
            "classification_decision": decision_mode,
            "backend": "PyTorch + PaddleOCR",
            "fields": extracted_fields,
            "medical_codes": {
                "icd10_codes": icd_codes,
                "cpt_hcpcs_codes": cpt_codes,
            },
            "review_required": any(
                v is not None and v["confidence"] < 0.80 for v in extracted_fields.values()
            ),
        }

    @staticmethod
    def _save_visualization(
        image: np.ndarray,
        fields: Dict[str, Optional[Dict[str, Any]]],
        icd_codes: List[Dict[str, Any]],
        cpt_codes: List[Dict[str, Any]],
        output_path: str,
    ) -> None:
        vis = image.copy()

        for name, obj in fields.items():
            if obj and obj.get("bbox"):
                pts = np.array(obj["bbox"], dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(vis, [pts], isClosed=True, color=(0, 180, 0), thickness=2)
                x, y = obj["bbox"][0]
                cv2.putText(
                    vis, f"{name}: {obj['value']}", (x, max(y - 6, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 0), 2,
                )

        for item in cpt_codes + icd_codes:
            if item.get("bbox"):
                pts = np.array(item["bbox"], dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(vis, [pts], isClosed=True, color=(220, 80, 0), thickness=2)
                x, y = item["bbox"][0]
                cv2.putText(
                    vis, item["code"], (x, max(y - 6, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 80, 0), 2,
                )

        cv2.imwrite(output_path, vis)


# ==========================================
# 4. CLI ENTRYPOINT
# ==========================================
def main() -> None:
    parser = argparse.ArgumentParser(description="PyTorch + PaddleOCR Insurance Document Extractor")
    parser.add_argument("--image", type=str, help="Path to a single document image")
    parser.add_argument("--dataset-dir", type=str, help="Path to dataset root")
    parser.add_argument("--weights", type=str, default="checkpoints/doc_classifier.pt", help="Path to PyTorch .pt checkpoint")
    parser.add_argument("--backbone", type=str, default="resnet18", choices=["resnet18", "efficientnet_b0"])
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs (15-30 recommended)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Initial AdamW learning rate")
    parser.add_argument("--min-lr", type=float, default=3e-5, help="Final scheduler learning rate")
    parser.add_argument("--val-split", type=float, default=0.2, help="Validation split ratio (default: 0.2)")
    parser.add_argument("--temperature", type=float, default=1.0, help="Softmax temperature for calibration")
    parser.add_argument("--train-pt", action="store_true", help="Train multi-class PyTorch classifier with validation & confusion matrix")
    parser.add_argument("--eval-pt", action="store_true", help="Evaluate saved PyTorch classifier on validation split")
    parser.add_argument("--save-vis", type=str, help="Optional output path for annotated image")
    args = parser.parse_args()

    if args.train_pt:
        if not args.dataset_dir:
            raise ValueError("--dataset-dir is required with --train-pt")
        train_pytorch_classifier(
            dataset_dir=args.dataset_dir,
            out_weights=args.weights,
            backbone=args.backbone,
            epochs=args.epochs,
            lr=args.lr,
            min_lr=args.min_lr,
            val_split=args.val_split,
        )
        return

    if args.eval_pt:
        if not args.dataset_dir:
            raise ValueError("--dataset-dir is required with --eval-pt")
        evaluate_pytorch_classifier(
            dataset_dir=args.dataset_dir,
            weights_path=args.weights,
            val_split=args.val_split,
        )
        return

    extractor = InsuranceDocumentExtractor(
        pytorch_weights_path=args.weights,
        backbone=args.backbone,
        temperature=args.temperature,
    )

    if args.image:
        result = extractor.extract(args.image, vis_output_path=args.save_vis)
        print(json.dumps(result, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()