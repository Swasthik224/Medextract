import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd


def generate_synthetic_cards(out_dir: Path, count: int = 80, seed: int = 42) -> list[dict]:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    payers = [
        ("BLUECROSS CLINICAL CARE", "MEM-88492011", "GRP-40291", "004336", "RXADV"),
        ("AETNA HEALTH NETWORK", "SUB-73910482", "GRP-11820", "610014", "MEDD"),
        ("UNITEDHEALTHCARE PLAN", "UHC-55291830", "GRP-90832", "015905", "PRT"),
        ("CIGNA CARE COVERAGE", "CIG-19283746", "GRP-33419", "003585", "CIGNA"),
    ]

    for i in range(count):
        payer, mem_id, grp_no, rx_bin, rx_pcn = payers[i % len(payers)]
        card = np.full((540, 860, 3), 248, dtype=np.uint8)

        # Subtle header bar & accent strip
        c1 = int(rng.integers(20, 120))
        c2 = int(rng.integers(110, 190))
        cv2.rectangle(card, (0, 0), (860, 92), (c2, c1, 30), -1)
        cv2.rectangle(card, (36, 130), (824, 480), (255, 255, 255), -1)
        cv2.rectangle(card, (36, 130), (824, 480), (200, 210, 220), 2)

        cv2.putText(card, payer, (56, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2)
        cv2.putText(card, f"Member ID: {mem_id}-{100 + i}", (64, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (15, 23, 42), 2)
        cv2.putText(card, f"Group No: {grp_no}", (64, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (15, 23, 42), 2)
        cv2.putText(card, f"RxBIN: {rx_bin}   RxPCN: {rx_pcn}", (64, 305), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 41, 59), 2)
        cv2.putText(card, "Copay: $25 PCP / $50 Specialist", (64, 365), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (71, 85, 105), 2)

        # Light noise + slight rotation for robustness
        noise = rng.normal(0, 8.0, card.shape).astype(np.float32)
        noisy_card = np.clip(card.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        angle = float(rng.uniform(-4.0, 4.0))
        m = cv2.getRotationMatrix2D((430, 270), angle, 1.0)
        noisy_card = cv2.warpAffine(noisy_card, m, (860, 540), borderMode=cv2.BORDER_REPLICATE)

        fname = f"synth_card_{i:04d}.jpg"
        fpath = out_dir / fname
        cv2.imwrite(str(fpath), noisy_card)
        rows.append({"image_path": f"synthetic_cards/{fname}", "label": "insurance_card"})

    return rows


def generate_unknown_samples(out_dir: Path, source_images: list[Path], count: int = 80, seed: int = 42) -> list[dict]:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for i in range(count):
        mode = i % 3
        if mode == 0 or not source_images:
            # Pure static / texture noise
            img = rng.integers(0, 256, size=(600, 800, 3), dtype=np.uint8)
            img = cv2.GaussianBlur(img, (9, 9), 0)
        elif mode == 1:
            # Heavily blurred / low-contrast gradient page with no readable structure
            base = np.linspace(40, 210, 800, dtype=np.uint8)
            img = np.tile(base, (600, 1))
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            img = cv2.GaussianBlur(img, (31, 31), 0)
        else:
            # Tight random non-text background patch from an existing document
            src = cv2.imread(str(source_images[i % len(source_images)]))
            if src is None or src.shape[0] < 120 or src.shape[1] < 120:
                img = rng.integers(0, 256, size=(400, 400, 3), dtype=np.uint8)
            else:
                h, w = src.shape[:2]
                ch, cw = max(80, h // 8), max(80, w // 8)
                y0 = int(rng.integers(0, max(1, h - ch)))
                x0 = int(rng.integers(0, max(1, w - cw)))
                img = cv2.resize(src[y0 : y0 + ch, x0 : x0 + cw], (600, 600))

        fname = f"unknown_{i:04d}.jpg"
        fpath = out_dir / fname
        cv2.imwrite(str(fpath), img)
        rows.append({"image_path": f"unknown_samples/{fname}", "label": "unknown"})

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build multi-class training manifest for PyTorch classifier")
    parser.add_argument("--dataset-dir", type=str, required=True, help="Path to archive1/Data")
    parser.add_argument("--per-extra-class", type=int, default=80, help="Samples to generate for insurance_card and unknown")
    args = parser.parse_args()

    root = Path(args.dataset_dir)
    existing_imgs = list((root / "bills").glob("*.jpg")) + list((root / "discharge_summaries").glob("*.jpg"))

    card_rows = generate_synthetic_cards(root / "synthetic_cards", count=args.per_extra_class)
    unk_rows = generate_unknown_samples(root / "unknown_samples", existing_imgs, count=args.per_extra_class)

    manifest_path = root / "extra_doc_labels.csv"
    pd.DataFrame(card_rows + unk_rows).to_csv(manifest_path, index=False)
    print(f"Wrote {len(card_rows) + len(unk_rows)} extra labeled rows to {manifest_path}")


if __name__ == "__main__":
    main()