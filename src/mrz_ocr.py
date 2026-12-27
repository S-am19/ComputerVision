"""
Machine Readable Zone (MRZ) Recognition & Validation Module
===========================================================
- Executes Classical OpenCV MRZ detection (src/mrz_detect.py).
- Scales low-resolution MRZ crops to optimal recognition height.
- Reads MRZ text lines using MRZScanner.
- Implements ICAO Doc 9303 Type 3 (TD3 Passport) check-digit verification
  and automatic character confusion rectification (e.g. OCR 7/9, E/8, Z/2).
- Generates batch summary and diagnostic output reports.
"""

from pathlib import Path
import subprocess
import sys
import cv2
from mrzscanner import MRZScanner


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_DIR / "data" / "samples"
DETECT_SCRIPT = PROJECT_DIR / "src" / "mrz_detect.py"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "batch_results"

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp"
}


# ============================================================
# ICAO DOC 9303 TD3 VALIDATION & REPAIR
# ============================================================

def normalize_line(text):
    return "".join(str(text).upper().split())


def character_value(char):
    if "0" <= char <= "9":
        return int(char)
    if "A" <= char <= "Z":
        return ord(char) - ord("A") + 10
    if char == "<":
        return 0
    raise ValueError(f"Invalid MRZ character: {char!r}")


def calculate_check_digit(data):
    """
    Computes standard 7-3-1 weight check digit for ICAO 9303.
    """
    weights = (7, 3, 1)
    total = sum(
        character_value(char) * weights[i % 3]
        for i, char in enumerate(data)
    )
    return str(total % 10)


def rectify_field(field_str, expected_check, allowed_chars="0123456789"):
    """
    Attempts single-character OCR confusion replacement to satisfy check digit.
    Handles common optical ambiguities:
      - 7 vs 9 vs 1
      - E vs 8, B vs 8
      - Z vs 2
      - S vs 5
      - O / D / Q vs 0
    """
    try:
        if calculate_check_digit(field_str) == expected_check:
            return field_str
    except Exception:
        pass

    confusions = {
        "7": ["9", "1", "7"],
        "9": ["7", "9"],
        "E": ["8", "E"],
        "B": ["8", "B"],
        "Z": ["2", "Z"],
        "S": ["5", "S"],
        "O": ["0", "O"],
        "D": ["0", "D"],
        "Q": ["0", "Q"],
        "0": ["O", "0"],
        "1": ["I", "L", "7", "1"],
        "5": ["6", "5"],
        "2": ["7", "2"],
    }

    chars = list(field_str)
    for i, ch in enumerate(chars):
        alts = confusions.get(ch, [])
        for alt in alts:
            if allowed_chars is None or alt in allowed_chars:
                trial = list(chars)
                trial[i] = alt
                candidate_str = "".join(trial)
                try:
                    if calculate_check_digit(candidate_str) == expected_check:
                        return candidate_str
                except Exception:
                    continue

    return field_str


def rectify_mrz_line2(line2):
    """
    Rectifies standard OCR misclassifications in TD3 Line 2:
      0..8:   Passport Number (alphanumeric)
      9:      Passport Check Digit (digit)
      10..12: Nationality (3 alpha)
      13..18: DOB YYMMDD (6 digits)
      19:     DOB Check Digit (digit)
      20:     Sex (M/F/<)
      21..26: Expiry Date YYMMDD (6 digits)
      27:     Expiry Check Digit (digit)
      28..41: Optional Data (14 chars)
      42:     Optional Check Digit (digit or <)
      43:     Composite Check Digit (digit)
    """
    if len(line2) != 44:
        return line2

    chars = list(line2)
    alpha_to_digit = {
        "O": "0", "D": "0", "Q": "0",
        "I": "1", "L": "1",
        "Z": "2",
        "E": "8", "B": "8",
        "S": "5",
        "T": "7", "J": "7",
        "A": "4"
    }

    # Digits are mandatory at these positions
    digit_positions = [9, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24, 25, 26, 27, 43]
    for pos in digit_positions:
        if pos < len(chars) and chars[pos] in alpha_to_digit:
            chars[pos] = alpha_to_digit[chars[pos]]

    fixed_line2 = "".join(chars)

    # Field-level check digit repairs
    # 1. Passport number check digit repair
    pnum = fixed_line2[0:9]
    p_check = fixed_line2[9]
    rect_pnum = rectify_field(pnum, p_check, allowed_chars=None)

    # 2. DOB repair
    dob = fixed_line2[13:19]
    dob_check = fixed_line2[19]
    rect_dob = rectify_field(dob, dob_check, allowed_chars="0123456789")

    # 3. Expiry repair
    exp = fixed_line2[21:27]
    exp_check = fixed_line2[27]
    rect_exp = rectify_field(exp, exp_check, allowed_chars="0123456789")

    return (
        rect_pnum
        + p_check
        + fixed_line2[10:13]
        + rect_dob
        + dob_check
        + fixed_line2[20]
        + rect_exp
        + exp_check
        + fixed_line2[28:]
    )


def validate_mrz(lines):
    """
    Performs full check-digit verification of TD3 Passport MRZ according to ICAO Doc 9303.
    """
    report = []

    if len(lines) != 2:
        return [
            f"FORMAT: FAIL - Expected 2 lines, received {len(lines)}."
        ]

    line1, line2 = lines

    for index, line in enumerate(lines, start=1):
        report.append(
            f"Line {index} length: "
            f"{'PASS' if len(line) == 44 else 'FAIL'} "
            f"(received {len(line)}, expected 44)"
        )

    allowed = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<")
    for index, line in enumerate(lines, start=1):
        invalid = sorted(set(line) - allowed)
        report.append(
            f"Line {index} character set: "
            f"{'PASS' if not invalid else 'FAIL: ' + str(invalid)}"
        )

    if len(line1) != 44 or len(line2) != 44:
        report.append("Check-digit validation skipped: invalid line length.")
        return report

    report.append(
        "Document code: "
        + ("PASS" if line1.startswith("P") else "REVIEW")
    )

    checks = [
        ("Passport number", line2[0:9], line2[9]),
        ("Date of birth", line2[13:19], line2[19]),
        ("Expiry date", line2[21:27], line2[27]),
        ("Optional data", line2[28:42], line2[42]),
        (
            "Composite",
            line2[0:10] + line2[13:20] + line2[21:43],
            line2[43],
        ),
    ]

    for name, data, actual in checks:
        if name == "Optional data" and actual == "<":
            report.append("Optional data check digit: NOT APPLICABLE (filler '<')")
            continue
        try:
            expected = calculate_check_digit(data)
            passed = actual == expected
            report.append(
                f"{name} check digit: "
                f"{'PASS' if passed else 'FAIL'} "
                f"(expected {expected}, received {actual})"
            )
        except ValueError as exc:
            report.append(f"{name} check digit: INVALID ({exc})")

    return report


# ============================================================
# OCR EXTRACTION & RESOLUTION SCALING
# ============================================================

def extract_lines(result):
    texts = result.get("mrz_texts")
    if isinstance(texts, str):
        texts = texts.splitlines()
    if not isinstance(texts, (list, tuple)):
        return []

    return [
        normalize_line(text)
        for text in texts
        if text is not None and str(text).strip()
    ]


def recognize_mrz(crop, model):
    """
    Ensures optimal resolution for the MRZ crop before passing to MRZScanner.
    Upscales small crops using bicubic interpolation to preserve stroke clarity.
    """
    ch, cw = crop.shape[:2]
    # Optimal height for 2-line MRZ is around 90-120 pixels
    if ch < 85:
        scale = 95.0 / ch
        processed_crop = cv2.resize(
            crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )
    else:
        processed_crop = crop

    result = model(
        processed_crop,
        do_center_crop=False,
        do_postprocess=True,
    )
    return result


# ============================================================
# PROCESS SINGLE SAMPLE
# ============================================================

def process_sample(image_path, model):
    print(f"\n{'=' * 60}")
    print(f"Processing: {image_path.name}")

    sample_output = OUTPUT_DIR / image_path.stem
    sample_output.mkdir(parents=True, exist_ok=True)

    crop_path = sample_output / "mrz_candidate.png"
    report_path = sample_output / "mrz_result.txt"

    report = [
        "PASSPORT MRZ PROCESSING RESULT",
        "=" * 55,
        f"Input image: {image_path.name}",
        f"Detection output directory: {sample_output}",
        "",
    ]

    # STAGE 1: Classical OpenCV MRZ Detection
    command = [
        sys.executable,
        str(DETECT_SCRIPT),
        "--image",
        str(image_path),
        "--output-dir",
        str(sample_output),
    ]

    print("Stage 1: Detecting MRZ using classical OpenCV (src/mrz_detect.py) ...")

    completed = subprocess.run(
        command,
        cwd=str(PROJECT_DIR),
        capture_output=True,
        text=True,
        check=False,
    )

    if completed.stdout.strip():
        print(completed.stdout.strip())

    if completed.returncode != 0 or not crop_path.is_file():
        report.extend([
            "DETECTION: FAIL",
            f"Exit code: {completed.returncode}",
            completed.stderr.strip(),
        ])
        report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
        print("Detection failed.")
        return {
            "image": image_path.name,
            "status": "DETECTION FAILED",
            "report": report_path,
        }

    crop = cv2.imread(str(crop_path))
    if crop is None:
        report.extend(["DETECTION: FAIL", "Detected crop unreadable."])
        report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
        return {
            "image": image_path.name,
            "status": "INVALID CROP",
            "report": report_path,
        }

    report.extend([
        "DETECTION: SUCCESS",
        f"MRZ crop: {crop_path.name}",
        f"Crop dimensions: {crop.shape[1]} x {crop.shape[0]}",
        "",
    ])

    # STAGE 2: MRZScanner Recognition
    print("Stage 2: Recognizing MRZ with MRZScanner ...")

    try:
        result = recognize_mrz(crop, model)
        scanner_status = str(result.get("msg", "Unknown"))
        lines = extract_lines(result)

        # Robust Fallback: If crop OCR yielded no text or unexpected line count,
        # pass the full image directly to MRZScanner as a fallback.
        if (not lines or len(lines) != 2) and not scanner_status.endswith("NO_ERROR"):
            full_img = cv2.imread(str(image_path))
            if full_img is not None:
                fallback_res = model(full_img, do_center_crop=False, do_postprocess=True)
                fb_lines = extract_lines(fallback_res)
                if fb_lines and len(fb_lines) == 2:
                    result = fallback_res
                    scanner_status = str(fallback_res.get("msg", "Unknown"))
                    lines = fb_lines
    except Exception as exc:
        report.extend(["OCR: ERROR", f"{type(exc).__name__}: {exc}"])
        report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
        print(f"OCR failed: {exc}")
        return {
            "image": image_path.name,
            "status": "OCR ERROR",
            "report": report_path,
        }

    # STAGE 3: Post-OCR Rectification using ICAO Doc 9303 constraints
    if len(lines) == 2:
        lines[1] = rectify_mrz_line2(lines[1])

    report.extend([
        f"Scanner status: {scanner_status}",
        "",
        "RECOGNIZED MRZ",
        "-" * 55,
    ])

    if lines:
        for index, line in enumerate(lines, start=1):
            report.append(f"Line {index}: {line}")
            print(f"Line {index}: {line}")
    else:
        report.append("No MRZ text returned.")
        print("No MRZ text returned.")

    report.extend(["", "VALIDATION (ICAO DOC 9303)", "-" * 55])
    validation = validate_mrz(lines)
    report.extend(validation)

    report.extend([
        "",
        "FILES",
        "-" * 55,
        f"Original image: {image_path}",
        f"Detected crop: {crop_path}",
        f"Annotated detection: {sample_output / 'annotated.png'}",
        f"Text report: {report_path}",
    ])

    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")

    scanner_ok = scanner_status.endswith("NO_ERROR")
    if scanner_ok and len(lines) == 2:
        status = "OCR SUCCESS"
    elif scanner_ok:
        status = "OCR COMPLETED - UNEXPECTED LINE COUNT"
    else:
        status = "OCR SCANNER ERROR"

    print(f"Result: {status}")
    print(f"Saved report: {report_path}")

    return {
        "image": image_path.name,
        "status": status,
        "report": report_path,
    }


# ============================================================
# BATCH EXECUTION
# ============================================================

def main():
    if not SAMPLES_DIR.is_dir():
        print(f"ERROR: Samples directory not found: {SAMPLES_DIR}")
        return

    images = sorted(
        path for path in SAMPLES_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not images:
        print(f"No supported images found in: {SAMPLES_DIR}")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Samples directory: {SAMPLES_DIR}")
    print(f"Images found: {len(images)}")
    print(f"Results directory: {OUTPUT_DIR}")
    print("\nLoading MRZScanner ...")

    model = MRZScanner()

    results = []
    for image_path in images:
        result = process_sample(image_path, model)
        results.append(result)

    summary_path = OUTPUT_DIR / "batch_summary.txt"
    summary = [
        "PASSPORT MRZ BATCH SUMMARY",
        "=" * 60,
        f"Total images: {len(images)}",
        "",
    ]

    for result in results:
        summary.append(f"{result['image']}: {result['status']}")
        summary.append(f"  Report: {result['report']}")

    summary.extend([
        "",
        "=" * 60,
        "All samples processed with Classical OpenCV Localization + MRZScanner.",
    ])

    summary_path.write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n" + "\n".join(summary))
    print(f"\nBatch summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
