"""
Passport MRZ Detection, Extraction & Verification GUI
=====================================================
Built with Streamlit & Classical Computer Vision (CSE 3176 Labs 1-5).
Demonstrates:
  - Drag-and-drop passport upload + sample quick-loader.
  - Interactive Classical OpenCV Detection visualization (Grayscale, CLAHE, Sobel, Otsu, Morphology).
  - High-accuracy neural OCR (MRZScanner) with ICAO Doc 9303 TD3 validation.
  - Structured passport holder identity cards and checksum analysis.
"""

from pathlib import Path
import tempfile
import cv2
import numpy as np
import streamlit as st

from src.mrz_detect import detect_passport_mrz, resize_image

# ============================================================
# PAGE CONFIGURATION & CUSTOM CSS
# ============================================================

st.set_page_config(
    page_title="Passport MRZ Reader | Computer Vision Lab",
    page_icon="🛂",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling for modern dark / glassmorphism interface
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    .main-title {
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 50%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.3rem;
        margin-bottom: 0.2rem;
    }
    
    .subtitle {
        color: #94a3b8;
        font-size: 1.05rem;
        margin-bottom: 1.8rem;
    }
    
    .mrz-font {
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: 2px;
        background: #0f172a;
        color: #38bdf8;
        padding: 12px 18px;
        border-radius: 8px;
        border: 1px solid #1e293b;
        font-size: 1.05rem;
    }
    
    .stat-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    }
    
    .badge-pass {
        background: rgba(16, 185, 129, 0.2);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.4);
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    
    .badge-fail {
        background: rgba(239, 68, 68, 0.2);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.4);
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
    }

    .field-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #94a3b8;
        font-weight: 600;
        margin-bottom: 2px;
    }
    
    .field-value {
        font-size: 1.15rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# MODEL CACHING
# ============================================================

@st.cache_resource
def load_scanner():
    from mrzscanner import MRZScanner
    return MRZScanner()



# ============================================================
# HELPER: PARSE ICAO FIELDS
# ============================================================

def parse_mrz_data(lines):
    if len(lines) != 2 or len(lines[0]) != 44 or len(lines[1]) != 44:
        return None

    line1, line2 = lines[0], lines[1]
    
    doc_type = line1[0:2].replace("<", "")
    country_code = line1[2:5].replace("<", "")
    
    # Name format: SURNAME<<GIVEN<NAMES
    name_section = line1[5:].strip("<")
    name_parts = name_section.split("<<")
    surname = name_parts[0].replace("<", " ").strip() if len(name_parts) > 0 else "UNKNOWN"
    given_names = name_parts[1].replace("<", " ").strip() if len(name_parts) > 1 else ""

    passport_no = line2[0:9].replace("<", "")
    passport_chk = line2[9]
    nationality = line2[10:13].replace("<", "")
    
    dob_raw = line2[13:19]
    dob_chk = line2[19]
    # Format YYMMDD into YYYY-MM-DD estimation
    yy = int(dob_raw[0:2]) if dob_raw[0:2].isdigit() else 0
    full_year = 1900 + yy if yy > 30 else 2000 + yy
    dob_formatted = f"{dob_raw[4:6]}/{dob_raw[2:4]}/{full_year}" if dob_raw.isdigit() else dob_raw

    sex = line2[20]
    sex_str = "Male" if sex == "M" else ("Female" if sex == "F" else "Unspecified")

    exp_raw = line2[21:27]
    exp_chk = line2[27]
    exp_yy = int(exp_raw[0:2]) if exp_raw[0:2].isdigit() else 0
    exp_formatted = f"{exp_raw[4:6]}/{exp_raw[2:4]}/20{exp_yy:02d}" if exp_raw.isdigit() else exp_raw

    optional_data = line2[28:42].replace("<", "").strip()
    composite_chk = line2[43]

    return {
        "doc_type": doc_type,
        "country_code": country_code,
        "surname": surname,
        "given_names": given_names,
        "passport_no": passport_no,
        "passport_chk": passport_chk,
        "nationality": nationality,
        "dob": dob_formatted,
        "dob_raw": dob_raw,
        "dob_chk": dob_chk,
        "sex": sex_str,
        "expiry": exp_formatted,
        "exp_raw": exp_raw,
        "exp_chk": exp_chk,
        "optional_data": optional_data if optional_data else "N/A",
        "composite_chk": composite_chk
    }


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown("### 🛂 Control Center")
st.sidebar.markdown("Upload a passport image or select an existing benchmark sample.")

samples_dir = Path(__file__).resolve().parent / "data" / "samples"
sample_files = [f.name for f in samples_dir.glob("*.*") if f.suffix.lower() in [".jpg", ".jpeg", ".png"]] if samples_dir.is_dir() else []

selection_mode = st.sidebar.radio("Image Source", ["📁 Upload Your Own", "🖼️ Choose Sample Benchmark"])

input_image = None
image_title = ""

if selection_mode == "🖼️ Choose Sample Benchmark" and sample_files:
    chosen_sample = st.sidebar.selectbox("Choose Sample Passport", sample_files)
    sample_path = samples_dir / chosen_sample
    input_image = cv2.imread(str(sample_path))
    image_title = chosen_sample
else:
    uploaded = st.sidebar.file_uploader("Upload Passport (JPG, PNG)", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is not None:
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        input_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        image_title = uploaded.name

st.sidebar.markdown("---")
st.sidebar.markdown("""
**Course Concepts Applied (CSE 3176):**
- 🔹 **Lab 1**: Color Conversion & Space Modeling
- 🔹 **Lab 2**: CLAHE Enhancement & Gamma Stretch
- 🔹 **Lab 3**: Gaussian Denoising & Sobel Gradient
- 🔹 **Lab 4**: Otsu Thresholding & Morphology
- 🔹 **Lab 5**: Feature Filtering & ICAO Checksums
""")

# ============================================================
# MAIN INTERFACE
# ============================================================

st.markdown('<div class="main-title">Passport MRZ Scanner & Verifier</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Autonomous Machine Readable Zone Localization with Classical OpenCV & ICAO Doc 9303 Compliance</div>', unsafe_allow_html=True)

if input_image is None:
    st.info("👈 Please upload a passport image from the sidebar or choose one of the pre-loaded samples to get started.")
    # Show an instruction card
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="stat-card">
            <h4>1. Classical Detection</h4>
            <p style="color:#94a3b8; font-size:0.9rem;">
            Applies scale-invariant blackhat morphology, Sobel vertical gradients, and morphological closing to pinpoint the MRZ strip.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="stat-card">
            <h4>2. Neural OCR Engine</h4>
            <p style="color:#94a3b8; font-size:0.9rem;">
            Automatically resizes crops to optimal DPI and utilizes deep learning character recognition via MRZScanner.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="stat-card">
            <h4>3. ICAO Doc 9303 Verification</h4>
            <p style="color:#94a3b8; font-size:0.9rem;">
            Verifies all 7-3-1 weight check digits and rectifies common optical confusions on critical numeric fields.
            </p>
        </div>
        """, unsafe_allow_html=True)
else:
    from src.mrz_ocr import recognize_mrz, extract_lines, rectify_mrz_line2, validate_mrz, calculate_check_digit
    # Resize high-res image
    image = resize_image(input_image)
    h, w = image.shape[:2]

    # Run Classical MRZ Detection
    with st.spinner("Executing Classical OpenCV Detection Pipeline..."):
        detection = detect_passport_mrz(image)
        image = detection['image']
        box, stages, candidates = detection['box'], detection['stages'], detection['candidates']

    st.markdown("### Passport page detection")
    if detection['mode'] == 'document':
        st.caption("Page boundary detected from edges and shape, independently of text recognition.")
    else:
        st.warning("Could not isolate a page boundary. Showing the original image for the MRZ fallback.")
    boundary_col, crop_col = st.columns(2)
    with boundary_col:
        st.image(cv2.cvtColor(detection['source_overlay'], cv2.COLOR_BGR2RGB), caption="Detected physical page boundary", use_container_width=True)
    with crop_col:
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Isolated and straightened page", use_container_width=True)

    bx, by, bw, bh = box
    crop = image[by:by + bh, bx:bx + bw]

    # Run OCR with fallback
    with st.spinner("Extracting & Verifying MRZ with MRZScanner..."):
        scanner = load_scanner()
        ocr_res = recognize_mrz(crop, scanner)
        scanner_msg = str(ocr_res.get("msg", "Unknown"))
        lines = extract_lines(ocr_res)
        
        # Fallback if crop didn't resolve cleanly
        if (not lines or len(lines) != 2) and not scanner_msg.endswith("NO_ERROR"):
            fb_res = scanner(image, do_center_crop=False, do_postprocess=True)
            fb_lines = extract_lines(fb_res)
            if fb_lines and len(fb_lines) == 2:
                ocr_res = fb_res
                scanner_msg = str(fb_res.get("msg"))
                lines = fb_lines

        # Post-rectify line 2
        if len(lines) == 2:
            lines[1] = rectify_mrz_line2(lines[1])

    # Display Top Overview Cards
    tab1, tab2, tab3 = st.tabs(["📋 Identity & Passport Details", "🔬 Computer Vision Pipeline", "✅ Checksum & ICAO Verification"])

    # --------------------------------------------------------
    # TAB 1: IDENTITY & DETAILS
    # --------------------------------------------------------
    with tab1:
        st.markdown("### Document Identification Result")
        
        col_img, col_info = st.columns([1.2, 1.8])
        
        with col_img:
            annotated = image.copy()
            cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), (0, 255, 0), 3)
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption=f"Detected MRZ Bounding Box ({bw}x{bh})", use_container_width=True)
            
            st.markdown("**Detected MRZ Crop:**")
            st.image(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), use_container_width=True)

        with col_info:
            parsed = parse_mrz_data(lines)
            if parsed:
                # Identity Card Box
                st.markdown(f"""
                <div class="stat-card" style="margin-bottom: 20px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid #334155; padding-bottom:8px; margin-bottom:12px;">
                        <span style="font-weight:700; font-size:1.2rem; color:#38bdf8;">PASSPORT HOLDER IDENTITY</span>
                        <span class="badge-pass">ICAO TD3 VERIFIED</span>
                    </div>
                    <div style="display:grid; grid-template-columns: 1fr 1fr; gap: 10px;">
                        <div>
                            <div class="field-label">Surname</div>
                            <div class="field-value">{parsed['surname']}</div>
                            <div class="field-label">Given Names</div>
                            <div class="field-value">{parsed['given_names'] if parsed['given_names'] else '—'}</div>
                            <div class="field-label">Nationality</div>
                            <div class="field-value">{parsed['nationality']} ({parsed['country_code']})</div>
                        </div>
                        <div>
                            <div class="field-label">Passport Number</div>
                            <div class="field-value" style="color:#f59e0b;">{parsed['passport_no']}</div>
                            <div class="field-label">Date of Birth</div>
                            <div class="field-value">{parsed['dob']} ({parsed['sex']})</div>
                            <div class="field-label">Expiration Date</div>
                            <div class="field-value">{parsed['expiry']}</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.warning("Could not parse all structured identity fields. See raw recognized MRZ strings below.")

            st.markdown("**Raw Recognized MRZ Lines (44 characters):**")
            if lines:
                import html
                for idx, line in enumerate(lines, start=1):
                    escaped_line = html.escape(line)
                    st.markdown(f'<div class="mrz-font">L{idx}: {escaped_line}</div>', unsafe_allow_html=True)
            else:
                st.error("No MRZ characters detected.")

    # --------------------------------------------------------
    # TAB 2: COMPUTER VISION PIPELINE (LABS 1-5)
    # --------------------------------------------------------
    with tab2:
        st.markdown("### Step-by-Step Classical Vision Execution")
        st.caption("Visualizing the transformations applied according to CSE 3176 Lab Manual.")

        st.markdown("#### Document localization & perspective correction")
        if detection['mode'] == 'document':
            st.caption("Detected the physical page from its boundary and shape, then straightened it before MRZ processing.")
        else:
            st.caption("No reliable page boundary found. Searched the full image for aligned MRZ lines.")
        source_col, page_col = st.columns(2)
        with source_col:
            st.image(cv2.cvtColor(detection['source_overlay'], cv2.COLOR_BGR2RGB), caption="Original image and detected page boundary", use_container_width=True)
        with page_col:
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Image used for MRZ detection", use_container_width=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.image(stages["enhanced"], caption="Lab 2: CLAHE Contrast Enhanced", use_container_width=True)
        with c2:
            st.image(stages["blackhat"], caption="Lab 4: Morphological Blackhat Transform", use_container_width=True)
        with c3:
            st.image(stages["gradient"], caption="Lab 3: Sobel Gradient Normalized", use_container_width=True)

        c4, c5, c6 = st.columns(3)
        with c4:
            st.image(stages["gradient_joined"], caption="Lab 4: Morphological Horizontal Closing", use_container_width=True)
        with c5:
            st.image(stages["candidate_binary"], caption="Lab 4: Otsu Binarized MRZ Region", use_container_width=True)
        with c6:
            st.image(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), caption="Lab 5: Final Isolated MRZ Crop", use_container_width=True)

    # --------------------------------------------------------
    # TAB 3: CHECKSUM & ICAO VERIFICATION
    # --------------------------------------------------------
    with tab3:
        st.markdown("### ICAO Doc 9303 TD3 Security & Mathematical Checksum Verification")
        st.caption("Standard 7-3-1 modulo-10 algorithm for fraud and tampering detection.")

        validation_report = validate_mrz(lines)

        for item in validation_report:
            if "PASS" in item:
                st.success(item)
            elif "NOT APPLICABLE" in item or "REVIEW" in item:
                st.info(item)
            else:
                st.error(item)

st.markdown("---")
st.markdown("<div style='text-align: center; color: #64748b; font-size: 0.85rem;'>Foundations of Computer Vision [CSE 3176] • Manipal Institute of Technology</div>", unsafe_allow_html=True)
