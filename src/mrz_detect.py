"""
Machine Readable Zone (MRZ) Detection Module
============================================
Developed adhering strictly to Classical Computer Vision techniques
(Foundations of Computer Vision CSE 3176 - Labs 1 to 5):
  - Lab 1: Image loading, color conversion (BGR to Grayscale).
  - Lab 2: Spatial Enhancement, Contrast manipulation (CLAHE & Gamma).
  - Lab 3: Image Filtering & Edge Detection (Gaussian Blur & Sobel Operator).
  - Lab 4: Image Segmentation & Thresholding (Otsu's thresholding, Morphological Operations).
  - Lab 5: Geometric feature extraction, shape descriptors & candidate scoring.
"""

import argparse
from pathlib import Path
import cv2
import numpy as np


# ============================================================
# 1. IMAGE ACQUISITION & PREPROCESSING (Labs 1, 2, 3)
# ============================================================

def load_image(path):
    """Lab 1: Load image using OpenCV and validate existence."""
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return image


def resize_image(image, max_width=1800):
    """Resize high-resolution input while maintaining aspect ratio."""
    height, width = image.shape[:2]
    if width <= max_width:
        return image

    scale = max_width / float(width)
    return cv2.resize(
        image, None, fx=scale, fy=scale,
        interpolation=cv2.INTER_AREA
    )


def preprocess(image):
    """
    Labs 1, 2, 3: Grayscale conversion, CLAHE enhancement,
    Gamma correction, and Gaussian denoising.
    """
    # Lab 1: Grayscale conversion
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Lab 2: CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Lab 2: Power-law (Gamma) intensity transformation
    gamma = 1.15
    lookup = np.array([
        np.clip(((i / 255.0) ** (1.0 / gamma)) * 255, 0, 255)
        for i in range(256)
    ], dtype=np.uint8)
    gamma_corrected = cv2.LUT(enhanced, lookup)

    # Lab 3: Gaussian smoothing filter to suppress high-frequency noise
    denoised = cv2.GaussianBlur(gray, (3, 3), 0)

    return gray, enhanced, gamma_corrected, denoised


# ============================================================
# 2. MORPHOLOGICAL FILTERING & GRADIENT (Labs 3, 4, 5)
# ============================================================

def compute_mrz_gradient(denoised, w, h, kw_factor=0.018, kh_factor=0.007):
    """
    Labs 3 & 4:
    - Morphological Blackhat transform to highlight dark text on lighter background.
    - Horizontal Sobel gradient operator to detect vertical strokes of characters.
    - Normalization and Gaussian blur.
    """
    # Morphological rectangular kernel (wider horizontally to capture character groups)
    kw = max(9, int(w * kw_factor))
    kh = max(3, int(h * kh_factor))
    rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))

    # Blackhat morphological operation: difference between closing and original
    blackhat = cv2.morphologyEx(denoised, cv2.MORPH_BLACKHAT, rect_kernel)

    # Lab 3: Sobel operator (horizontal gradient dx=1, dy=0)
    grad_x = cv2.Sobel(blackhat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
    grad_x = np.absolute(grad_x)

    val_min, val_max = np.min(grad_x), np.max(grad_x)
    if val_max > val_min:
        grad_norm = (255 * ((grad_x - val_min) / (val_max - val_min))).astype(np.uint8)
    else:
        grad_norm = np.zeros_like(denoised)

    # Smooth the gradient
    grad_norm = cv2.GaussianBlur(grad_norm, (3, 3), 0)
    return blackhat, grad_norm


def segment_mrz_lines(grad_norm, w, h):
    """
    Lab 4:
    - Otsu's optimal global thresholding.
    - Morphological closing to bridge individual character strokes into solid lines.
    - Morphological erosion & dilation (opening/closing cleanup).
    """
    # Lab 4: Otsu thresholding
    _, thresh = cv2.threshold(grad_norm, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    # Morphological closing kernel: horizontally wide
    close_kw = max(15, int(w * 0.035))
    close_kh = max(3, int(h * 0.008))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_kw, close_kh))

    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel)

    # Morphological opening/cleaning: erode then dilate
    closed = cv2.erode(closed, None, iterations=2)
    closed = cv2.dilate(closed, None, iterations=2)

    return thresh, closed


# ============================================================
# 3. FEATURE EXTRACTION & CANDIDATE LOCALIZATION (Lab 5)
# ============================================================

def find_mrz_candidate(image, unrestricted=False):
    """
    Detects the MRZ candidate region in any passport image using classical CV.
    Returns:
      - crop_box: (x, y, w, h)
      - stages: dict of diagnostic intermediate images
      - candidates: ranked list of candidate boxes
    """
    gray, enhanced, gamma_corrected, denoised = preprocess(image)
    image_height, image_width = gray.shape[:2]

    # Multiscale kernel search to handle diverse passport aspect ratios and resolutions
    scales = [(0.018, 0.007), (0.025, 0.010), (0.015, 0.005)]
    all_scored_candidates = []
    selected_mask = None
    selected_grad = None
    selected_blackhat = None
    scale_diagnostics = {}

    for kw_factor, kh_factor in scales:
        blackhat, grad_norm = compute_mrz_gradient(
            denoised, image_width, image_height, kw_factor, kh_factor
        )
        thresh, closed = segment_mrz_lines(grad_norm, image_width, image_height)

        if selected_mask is None:
            selected_blackhat = blackhat
            selected_grad = grad_norm
            selected_mask = closed

        # Find external contours
        contours, _ = cv2.findContours(
            closed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        lines = []
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            if cw <= 0 or ch <= 0:
                continue

            ar = cw / float(ch)
            rel_w = cw / float(image_width)
            rel_y = y / float(image_height)

            # MRZ line criteria:
            # - Spans a significant horizontal portion (> 35% of page width)
            # - Has high aspect ratio (> 4.0)
            # - Positioned in the middle or bottom half (> 40% page height)
            if rel_w >= (0.08 if unrestricted else 0.35) and ar >= 4.0 and (unrestricted or rel_y >= 0.40):
                lines.append((x, y, cw, ch, rel_w, ar, rel_y))

        # Sort lines top-to-bottom
        lines.sort(key=lambda item: item[1])

        if len(lines) >= 2:
            # Pair aligned, similarly sized nearby lines rather than unrelated bottom contours.
            pairs = []
            for i, a in enumerate(lines):
                for b in lines[i + 1:]:
                    width_ratio = min(a[2], b[2]) / max(a[2], b[2])
                    height_ratio = min(a[3], b[3]) / max(a[3], b[3])
                    overlap = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])) / min(a[2], b[2])
                    gap = b[1] - (a[1] + a[3])
                    if width_ratio >= 0.7 and height_ratio >= 0.45 and overlap >= 0.8 and -0.3 * min(a[3], b[3]) <= gap <= 3 * max(a[3], b[3]):
                        pairs.append((width_ratio + overlap + height_ratio + 4 * min(a[2], b[2]) / image_width, a, b))
            if not pairs:
                continue
            _, l1, l2 = max(pairs, key=lambda pair: pair[0])
            x_min = min(l1[0], l2[0])
            y_min = min(l1[1], l2[1])
            x_max = max(l1[0] + l1[2], l2[0] + l2[2])
            y_max = max(l1[1] + l1[3], l2[1] + l2[3])

            cand_box = (x_min, y_min, x_max - x_min, y_max - y_min)
            cand_score = 2.0 + (x_max - x_min) / float(image_width) + 0.1 * (y_min / float(image_height))
            all_scored_candidates.append({
                "box": cand_box,
                "score": cand_score,
                "lines_count": 2,
                "source": "paired_mrz_lines"
            })
            scale_diagnostics[cand_box] = (blackhat, grad_norm, closed)
            selected_blackhat = blackhat
            selected_grad = grad_norm
            selected_mask = closed

        elif len(lines) == 1:
            l = lines[0]
            cand_box = (l[0], l[1], l[2], l[3])
            cand_score = 0.80 + 0.05 * (l[1] / float(image_height))
            all_scored_candidates.append({
                "box": cand_box,
                "score": cand_score,
                "lines_count": 1,
                "source": "single_mrz_line"
            })
            scale_diagnostics[cand_box] = (blackhat, grad_norm, closed)

    # If no line pair met the strict criteria, evaluate fallback to the bottom region
    if not all_scored_candidates:
        default_box = (
            int(image_width * 0.05),
            int(image_height * 0.75),
            int(image_width * 0.90),
            int(image_height * 0.22)
        )
        all_scored_candidates.append({
            "box": default_box,
            "score": 0.50,
            "lines_count": 0,
            "source": "geometric_bottom_fallback"
        })

    all_scored_candidates.sort(key=lambda candidate: candidate['score'], reverse=True)
    best = all_scored_candidates[0]
    if best['box'] in scale_diagnostics:
        selected_blackhat, selected_grad, selected_mask = scale_diagnostics[best['box']]
    bx, by, bw, bh = best["box"]

    # Compute adaptive margins/padding so characters are never clipped
    pad_x = max(4, int(bw * 0.03))
    pad_y = max(4, int(bh * 0.22))

    x1 = max(0, bx - pad_x)
    y1 = max(0, by - pad_y)
    x2 = min(image_width, bx + bw + pad_x)
    y2 = min(image_height, by + bh + pad_y)

    crop_box = (x1, y1, x2 - x1, y2 - y1)

    candidate_gray = gray[y1:y2, x1:x2]
    candidate_enhanced = enhanced[y1:y2, x1:x2]

    # Thresholded candidate
    _, candidate_binary = cv2.threshold(
        candidate_gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )

    # Diagnostic stages dictionary
    stages = {
        "gray": gray,
        "enhanced": enhanced,
        "gamma_corrected": gamma_corrected,
        "denoised": denoised,
        "blackhat": selected_blackhat if selected_blackhat is not None else gray,
        "gradient": selected_grad if selected_grad is not None else gray,
        "gradient_joined": selected_mask if selected_mask is not None else gray,
        "candidate_gray": candidate_gray,
        "candidate_enhanced": candidate_enhanced,
        "candidate_binary": candidate_binary,
    }

    return crop_box, stages, all_scored_candidates


def detect_passport_page(image):
    """Locate the physical page using only edges and geometry, without OCR/MRZ.

    A quadrilateral is a document candidate, not proof of passport authenticity.
    Returns a rectified page and a polygon in the input coordinate system.
    """
    height, width = image.shape[:2]
    scale = min(1.0, 1000.0 / max(height, width))
    preview = cv2.resize(image, None, fx=scale, fy=scale)
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    joined = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(joined, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    quads = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(contour) / (preview.shape[0] * preview.shape[1])
        if not 0.025 <= area <= 0.98:
            continue
        perimeter = cv2.arcLength(contour, True)
        for epsilon in (0.015, 0.025, 0.04):
            approx = cv2.approxPolyDP(contour, epsilon * perimeter, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            points = approx.reshape(4, 2).astype(np.float32) / scale
            # Cyclic ordering avoids duplicate corners for diamond-shaped pages.
            center = points.mean(axis=0)
            points = points[np.argsort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))]
            points = np.roll(points, -np.argmin(points.sum(axis=1)), axis=0)
            if any(np.mean(np.linalg.norm(points - old, axis=1)) < 12 / scale for old in quads):
                break
            quads.append(points)
            break
        if len(quads) >= 8:
            break

    best = None
    for points in quads:
        tl, tr, br, bl = points
        page_w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
        page_h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
        if min(page_w, page_h) < 80 or max(page_w, page_h) / min(page_w, page_h) > 2.3:
            continue
        destination = np.float32([[0, 0], [page_w - 1, 0], [page_w - 1, page_h - 1], [0, page_h - 1]])
        transform = cv2.getPerspectiveTransform(points, destination)
        page = cv2.warpPerspective(image, transform, (page_w, page_h))
        area_fraction = cv2.contourArea(points) / (width * height)
        aspect = max(page_w, page_h) / min(page_w, page_h)
        # Prefer page-sized regions with a passport-page-like aspect ratio.
        # Text, names and MRZ recognition never enter this boundary score.
        aspect_score = np.exp(-((aspect - 1.42) / 0.6) ** 2)
        score = 0.75 * area_fraction + 0.25 * aspect_score
        if best is None or score > best['score']:
            if page_h > page_w:
                page = cv2.rotate(page, cv2.ROTATE_90_CLOCKWISE)
            best = dict(image=page, polygon=points, score=float(score), mode='document')

    if best is None:
        best = dict(image=image, polygon=None, mode='full_image')
    overlay = image.copy()
    if best['polygon'] is not None:
        cv2.polylines(overlay, [best['polygon'].astype(np.int32)], True, (0, 200, 255), 3)
    best['source_overlay'] = overlay
    best['document_edges'] = edges
    return best


def detect_passport_mrz(image):
    """Detect the page first, then run MRZ localization on the selected page.

    MRZ evidence may resolve a 180-degree orientation ambiguity, but cannot
    select, reject, or change the physical page boundary.
    """
    result = detect_passport_page(image)
    page = result['image']
    alternatives = []
    rotations = (0, 2) if result['mode'] == 'document' else (0,)
    for turns in rotations:
        upright = np.ascontiguousarray(np.rot90(page, turns))
        box, stages, candidates = find_mrz_candidate(
            upright, unrestricted=result['mode'] == 'full_image')
        alternatives.append((candidates[0]['score'], upright, box, stages, candidates))
    _, result['image'], result['box'], result['stages'], result['candidates'] = max(
        alternatives, key=lambda item: item[0])
    return result


# ============================================================
# 4. CLI INTERFACE & MAIN ENTRYPOINT
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Classical OpenCV MRZ candidate localization (Labs 1-5)"
    )
    parser.add_argument("--image", required=True, help="Input passport image path")
    parser.add_argument(
        "--output-dir", default="outputs", help="Output directory"
    )
    args = parser.parse_args()

    image = resize_image(load_image(args.image))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    result = detect_passport_mrz(image)
    cv2.imwrite(str(output_dir / 'document_boundary.png'), result['source_overlay'])
    image = result['image']
    cv2.imwrite(str(output_dir / 'normalized_document.png'), image)
    box, stages, candidates = result['box'], result['stages'], result['candidates']

    for name, stage in stages.items():
        cv2.imwrite(str(output_dir / f"{name}.png"), stage)

    x, y, w, h = box
    annotated = image.copy()

    for index, candidate in enumerate(candidates, start=1):
        cx, cy, cw, ch = candidate["box"]
        cv2.rectangle(
            annotated, (cx, cy), (cx + cw, cy + ch),
            (0, 255, 255), 1
        )

    # Draw the final chosen MRZ crop box
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 3)
    cv2.putText(
        annotated, f"Detected MRZ: {w}x{h}",
        (x, max(25, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65,
        (0, 255, 0), 2
    )

    cv2.imwrite(str(output_dir / "annotated.png"), annotated)
    cv2.imwrite(
        str(output_dir / "mrz_candidate.png"),
        image[y:y + h, x:x + w]
    )

    candidates_dir = output_dir / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)

    for index, candidate in enumerate(candidates, start=1):
        cx, cy, cw, ch = candidate["box"]
        cv2.imwrite(
            str(candidates_dir / f"candidate_{index:02d}.png"),
            image[cy:cy + ch, cx:cx + cw]
        )

    print("\nClassical OpenCV MRZ candidate localization completed.")
    print(f"Input image: {args.image}")
    print(f"Selected bounding box: x={x}, y={y}, w={w}, h={h}")
    print(f"Candidate score: {candidates[0]['score']:.3f}")
    print(f"Selected crop: {output_dir / 'mrz_candidate.png'}")
    print(f"Annotated image: {output_dir / 'annotated.png'}")


if __name__ == "__main__":
    main()
