# 🛂 Passport MRZ Detection, Recognition & Verification System

An end-to-end Computer Vision system that automatically detects, crops, recognizes, and validates the **Machine Readable Zone (MRZ)** on international travel documents (ICAO Doc 9303 TD3 Passports).

Built strictly using **Classical Computer Vision techniques** (CSE 3176 Foundations of Computer Vision, Labs 1–5) for robust candidate localization, combined with a high-accuracy neural OCR engine (`mrzscanner`) and algorithmic ICAO checksum verification. Includes a modern interactive **Streamlit Web GUI**.

---

## 📌 Project Overview

Passports contain a standardized two-line Machine Readable Zone (MRZ) at the bottom encoded in the OCR-B typeface. Detecting and reading this zone presents real-world challenges:
- Complex patterned backgrounds, holograms, watermarks, and varying colors.
- Uneven lighting, shadows, camera angles, perspective tilts, and varying resolutions.
- OCR optical confusions between letters and numbers (e.g., `8` vs `E` or `B`, `0` vs `O`, `2` vs `Z`, `7` vs `9`).

This project solves these challenges in three stages:
1. **Classical OpenCV MRZ Detection (`src/mrz_detect.py`)**: Localizes the MRZ bounding box dynamically without hardcoded coordinates, using multi-scale mathematical morphology and edge gradients.
2. **Resolution-Adaptive OCR & Auto-Correction (`src/mrz_ocr.py`)**: Recognizes the two 44-character text lines using `mrzscanner`, automatically upscales low-resolution crops using bicubic interpolation, and applies algorithmic error-rectification on numeric positions.
3. **ICAO Doc 9303 Verification & UI (`app.py`)**: Computes 7-3-1 modulo-10 checksums to ensure fraud detection and parsing accuracy, presented in a glassmorphism Streamlit dashboard.

---

## 🔬 Computer Vision Methodology (CSE 3176 Lab Manual Alignment)

### Document localization before MRZ detection

The detector first searches for convex four-corner document boundaries using
Canny edges, morphological closing, and contour approximation. It evaluates up
to eight boundary candidates, straightens each with a perspective transform,
and ranks boundaries by area and page-like aspect ratio, independently of text
or MRZ recognition. The selected physical page is displayed and cropped first.
MRZ detection then runs on that page; MRZ evidence can resolve upside-down
orientation but cannot change the selected boundary. MRZ width, position, and
kernel sizes refer to the selected page. Other rectangular objects can still
be mistaken for a page: geometry alone does not establish document type.

When no reliable boundary is found, detection searches the full image without
the vertical-position restriction, using aligned line pairs and a relaxed
relative-width threshold. Low-contrast borders, occlusion, busy backgrounds,
and very small text can still defeat these classical heuristics.

The dashboard's Computer Vision Pipeline tab displays the source boundary and
the image used for MRZ detection. CLI runs also save `document_boundary.png`
and `normalized_document.png`. The Python `detect_passport_mrz` result returns
its working image together with a box in that image's coordinates.

Run the regression checks with `python -m unittest discover -s tests -v` in
the configured Python environment.

The MRZ detection pipeline adheres to the concepts covered in **Labs 1 to 5**:

```
[Input Passport Image]
         │
         ▼
[Lab 1: Color Conversion] ───────► Convert BGR to Grayscale (cv2.cvtColor)
         │
         ▼
[Lab 2: Contrast & Enhancement] ──► Apply CLAHE (cv2.createCLAHE) & Gamma Correction
         │
         ▼
[Lab 3: Image Filtering] ────────► Gaussian Smoothing (cv2.GaussianBlur) to suppress sensor noise
         │
         ▼
[Lab 4: Morphological Blackhat] ─► Isolate dark printed text from light security background
         │
         ▼
[Lab 3: Gradient Detection] ─────► Horizontal Sobel Operator (dx=1, dy=0) for vertical character strokes
         │
         ▼
[Lab 4: Segmentation & Grouping] ─► Otsu Thresholding + Horizontal Morphological Closing (cv2.MORPH_CLOSE)
         │
         ▼
[Lab 5: Feature Extraction] ─────► Filter candidate contours by Aspect Ratio (AR ≥ 4.0), relative width (≥ 35%),
                                   and vertical location; group into paired MRZ lines with adaptive padding
         │
         ▼
   [MRZ Crop Box]
```

### 1. Lab 1 — Image Acquisition & Color Transformations
- Loads the document safely via OpenCV and downsamples ultra-high-resolution inputs (`> 1800px`) using area-based decimation (`cv2.INTER_AREA`).
- Converts the color space to single-channel 8-bit Grayscale via `cv2.COLOR_BGR2GRAY`.

### 2. Lab 2 — Contrast Enhancement & Spatial Intensity Transforms
- **CLAHE (Contrast Limited Adaptive Histogram Equalization)**: Equalizes localized regions to normalize varied lighting without blowing out text boundaries (`clipLimit=2.0`, `tileGridSize=(8, 8)`).
- **Power-law (Gamma) Transformation**: Applies a lookup table ($s = c \cdot r^{\gamma}$) with $\gamma = 1.15$ to stretch shadow-detail contrast.

### 3. Lab 3 — Linear Filtering & Edge Detection
- **Gaussian Blur**: Applies a $3 \times 3$ kernel to attenuate high-frequency camera sensor noise.
- **Sobel Gradient Operator**: Computes the first-order horizontal derivative $G_x = \text{Sobel}(I, dx=1, dy=0, \text{ksize}=-1)$ to capture vertical character stems while suppressing long horizontal passport divider lines.

### 4. Lab 4 — Segmentation & Mathematical Morphology
- **Morphological Blackhat Transform**: Computes the difference between the morphological closing and the input image ($T_{blackhat} = (I \bullet B) - I$) using a horizontally elongated rectangular structuring element. This isolates dark text characters from patterned background watermarks.
- **Otsu Global Binarization**: Computes the optimal separation threshold by minimizing intra-class variance.
- **Morphological Closing & Cleanup**: Applies horizontal closing (`cv2.MORPH_CLOSE`) to bridge letter kerning gaps into solid line bars, followed by opening (`erode` + `dilate`) to clean stray noise artifacts.

### 5. Lab 5 — Feature Extraction & Shape Descriptors
- Contours are analyzed using geometric descriptors:
  - Width relative to document width: $\ge 35\%$
  - Aspect ratio: $\frac{w}{h} \ge 4.0$
  - Vertical page position: $\frac{y}{h} \ge 0.40$
- Valid candidates are sorted top-to-bottom and paired into the dual 44-character MRZ strip with adaptive proportional padding.

---

## 🛡️ ICAO Doc 9303 Verification & Post-Correction

Standard Type 3 (TD3) Passports contain two 44-character lines structured as follows:

```
Line 1: P < C C C S U R N A M E < < G I V E N < N A M E S < < < < < < < < < < < <
Line 2: N N N N N N N N N C C C C D D D D D D C S E E E E E E C O O O O O O O O O O O O O O C C
```

Our post-processing engine in `src/mrz_ocr.py`:
1. **Resolution Upscaling**: Upscales low-resolution crops ($< 85\text{px}$ height) to $\sim 95\text{px}$ using bicubic interpolation before OCR inference to preserve stroke geometry.
2. **Strict Digit Constraints**: Certain positions are defined by ICAO as strictly numeric (DOB: positions 13–18, Expiry: positions 21–26, Check Digits: 9, 19, 27, 43). Common optical confusions (`O` $\rightarrow$ `0`, `I`/`L` $\rightarrow$ `1`, `Z` $\rightarrow$ `2`, `E`/`B` $\rightarrow$ `8`, `S` $\rightarrow$ `5`) are automatically resolved.
3. **7-3-1 Modulo-10 Checksum Verification**: Computes check digits across four fields:
   $$\text{Check Digit} = \left( \sum_{i} \text{Value}(c_i) \times w_{i \pmod 3} \right) \bmod 10 \quad \text{where } w = [7, 3, 1]$$
   - Passport Number Check Digit
   - Date of Birth Check Digit
   - Expiration Date Check Digit
   - Composite Check Digit
4. **Fallback Mechanism**: In the rare event that an extreme edge-case crop fails OCR, the system automatically falls back to whole-document recognition.

---

## 📂 Project Structure

```text
Passport-MRZ-Project/
├── app.py                      # Interactive Streamlit Web GUI
├── requirements.txt            # Python dependencies
├── README.md                   # Complete system documentation
├── data/
│   └── samples/                # Benchmark passport image samples
│       ├── passport_sample.jpeg
│       ├── passport_sample2.jpg
│       ├── passport_sample3.jpg
│       └── passport_sample4.jpeg
├── src/
│   ├── mrz_detect.py           # Classical OpenCV MRZ detector (Labs 1-5)
│   └── mrz_ocr.py              # OCR engine, resolution upscaling & ICAO validator
└── outputs/
    └── batch_results/          # Verification reports & diagnostic crops per sample
        ├── passport_sample/
        ├── passport_sample2/
        ├── passport_sample3/
        ├── passport_sample4/
        └── batch_summary.txt
```

---

## 🚀 Setup & Execution Guide

### 1. Prerequisites
- Python 3.10 or 3.11 installed.

### 2. Environment Installation

In PowerShell or Command Prompt:

```powershell
# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate

# Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

### 3. Running the Streamlit Web Application (Recommended)

Launch the interactive web interface:

```powershell
streamlit run app.py
```

Open your browser at **`http://localhost:8501`**. You can:
- **Upload Any Passport**: Drag and drop any passport photo (`.jpg`, `.jpeg`, `.png`, `.webp`).
- **Use Sample Benchmarks**: Select pre-loaded passport samples from the dropdown.
- **Inspect Tabs**:
  - **Identity & Passport Details**: Displays the detected bounding box, clean crop, parsed holder details (Name, Passport No, DOB, Expiry, Nationality), and raw MRZ strings.
  - **Computer Vision Pipeline**: Visualizes intermediate classical OpenCV stages (CLAHE, Blackhat, Sobel Gradient, Horizontal Closing, Otsu Binarization).
  - **Checksum & ICAO Verification**: Shows mathematical pass/fail status for all security check digits.

---

### 4. Running via Command Line

#### Single Image Detection (Classical OpenCV):
```powershell
python src/mrz_detect.py --image "data/samples/passport_sample.jpeg" --output-dir "outputs/single_run"
```

#### Batch OCR & Verification Across All Samples:
```powershell
python src/mrz_ocr.py
```
This processes every document in `data/samples/`, creates individual output directories under `outputs/batch_results/<sample_name>/`, and writes a consolidated `batch_summary.txt`.

---

## 📊 Benchmark Results

| Document Sample | Localization Box | OCR Recognition | ICAO Verification |
| :--- | :--- | :--- | :--- |
| `passport_sample.jpeg` (India) | $x=36, y=490, w=836, h=129$ | `P<INDSHEREGAR<<DAKSH<KUMAR...` | **PASSED** (Composite: 8) |
| `passport_sample2.jpg` (Spain) | $x=9, y=295, w=511, h=64$ | `P<TAPIA<JUAN<DASEC...` | **PASSED** (Composite: 0) |
| `passport_sample3.jpg` (Spain) | $x=76, y=278, w=384, h=56$ | `P<ESPGARCIA<MARTINEZ<<LUCIA...` | **PASSED** (Composite: 0) |
| `passport_sample4.jpeg` (Eolie) | $x=22, y=611, w=573, h=94$ | `P<EOLSMITH<<JANE...` | **PASSED** (DOB & Exp Valid) |

---

## 📜 Academic Integrity & Notes
* Developed for **Foundations of Computer Vision [CSE 3176]**, School of Computer Engineering, Manipal Institute of Technology.
* Uses only synthetic and open benchmark test documents for educational demonstration.
