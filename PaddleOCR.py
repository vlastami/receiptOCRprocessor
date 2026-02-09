#!/usr/bin/env python3
# ocr_receipt.py
# Python 3.11+

from pathlib import Path
import sys
from paddleocr import PaddleOCR
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ========== RELATIVE PATHS ==========
SCRIPT_DIR = Path(__file__).resolve().parent.parent

# Local trained models (detection and recognition)
DET_DIR = SCRIPT_DIR / "det_PaddleOCR"   # must contain inference.pdmodel + inference.pdiparams
REC_DIR = SCRIPT_DIR / "rec_PaddleOCR"   # must contain inference.pdmodel + inference.pdiparams

# Optional: custom dictionary for recognition
# REC_CHAR_DICT = SCRIPT_DIR / "rec_PaddleOCR" / "ppocr_keys_v1.txt"

# Example input image
IMG_PATH = SCRIPT_DIR / "images" / "receipt_M2E3YzU1NjgwNjgxNDIxZmE4OGM2NTc3NmVmY2RhMDYK.png"


def check_models():
    """Verify that local model folders exist and are complete."""
    missing = []
    for d in (DET_DIR, REC_DIR):
        if not d.exists():
            missing.append(f"Model folder not found: {d}")
            continue
        if not (d / "inference.pdmodel").exists():
            missing.append(f"Missing inference.pdmodel in: {d}")
        if not (d / "inference.pdiparams").exists():
            missing.append(f"Missing inference.pdiparams in: {d}")
    if missing:
        print("Local model errors:")
        for m in missing:
            print(f" - {m}")
        sys.exit(1)


def build_ocr():
    """
    Instantiate PaddleOCR using ONLY local weights.
    'lang' is removed to avoid downloading default models.
    """
    kwargs = dict(
        text_detection_model_dir=str(DET_DIR),
        text_recognition_model_dir=str(REC_DIR),
        use_textline_orientation=False,
    )

    # If you have a custom dictionary for recognition, uncomment:
    # kwargs["rec_char_dict_path"] = str(REC_CHAR_DICT)

    return PaddleOCR(**kwargs)


def run_ocr(image_path: Path) -> list[tuple[float, float, str, float]]:
    """
    Run OCR and return a list of tuples:
    (y_mean, x_mean, text, confidence).
    """
    ocr = build_ocr()
    result = ocr.ocr(str(image_path), cls=False)

    lines: list[tuple[float, float, str, float]] = []
    for page in result or []:
        if page is None:
            continue
        for (box, (text, conf)) in page:
            # Average coordinates for stable row/column sorting
            y_mean = sum(pt[1] for pt in box) / 4.0
            x_mean = sum(pt[0] for pt in box) / 4.0
            lines.append((y_mean, x_mean, text.strip(), float(conf)))

    # Sort by row then by column
    lines.sort(key=lambda t: (round(t[0], 1), t[1]))
    return lines


def save_text(image_path: Path, lines: list[tuple[float, float, str, float]]) -> Path:
    """Save extracted text next to the script, using the image name."""
    image_name = image_path.stem
    txt_output_path = SCRIPT_DIR / f"{image_name}_extracted.txt"
    extracted_text = "\n".join([t for _, __, t, ___ in lines])
    txt_output_path.write_text(extracted_text, encoding="utf-8")
    return txt_output_path


def main():
    # Check local models
    check_models()

    # Check image path
    if not IMG_PATH.exists():
        print(f"Image not found: {IMG_PATH}")
        sys.exit(1)

    # Run OCR
    lines = run_ocr(IMG_PATH)

    # Print simple output
    print("=== EXTRACTED TEXT ===")
    for _, __, text, ___ in lines:
        print(text)

    # Print detailed output with confidence
    print("\n=== DETAILS WITH CONFIDENCE ===")
    for _, __, text, conf in lines:
        print(f"{conf:0.3f}  {text}")

    # Save text to file
    txt_path = save_text(IMG_PATH, lines)
    print(f"\nText saved to: {txt_path}")


if __name__ == "__main__":
    main()
