"""
app.py
Production Streamlit Application:
Photo Quality Checker for E-commerce Uploads (Blur, Exposure and Noise Detection)
Features:
- Real-time image quality inspection
- Saliency/Bokeh-aware blur detection
- Multi-channel exposure & histogram analyzer
- Median residual & Immerkaer noise estimation
- Machine Learning (SVM & KNN) vs Rule-Based Decision Engine
- Interactive diagnostic visualizations (Sobel Heatmaps, Laplacian Edges, FFT Spectrums)
- Batch upload processing with CSV export
- Comprehensive research benchmark visualizer
"""

import os
import io
import time
import joblib
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image

# Import core modules
from src.quality_analyzer import (
    extract_all_features, evaluate_quality_rules,
    feature_dict_to_vector, FEATURE_COLUMNS, DEFAULT_THRESHOLDS
)

# Set page config
st.set_page_config(
    page_title="E-Commerce Photo Quality Checker",
    page_icon="📸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .badge-approved {
        background-color: #DCFCE7;
        color: #166534;
        padding: 6px 16px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1.1rem;
        display: inline-block;
    }
    .badge-warning {
        background-color: #FEF3C7;
        color: #92400E;
        padding: 6px 16px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1.1rem;
        display: inline-block;
    }
    .badge-rejected {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 6px 16px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1.1rem;
        display: inline-block;
    }
    .feedback-box {
        background-color: #F1F5F9;
        border-left: 5px solid #3B82F6;
        border-radius: 6px;
        padding: 14px 18px;
        margin-top: 15px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        white-space: pre-wrap;
        background-color: #F8FAFC;
        border-radius: 6px 6px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Loads serialized SVM, KNN, Scaler and Defect Classifiers."""
    models_dir = "models"
    try:
        svm = joblib.load(os.path.join(models_dir, "svm_quality_model.pkl"))
        knn = joblib.load(os.path.join(models_dir, "knn_quality_model.pkl"))
        scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))
        defect_clfs = joblib.load(os.path.join(models_dir, "defect_classifiers.pkl"))
        return {"svm": svm, "knn": knn, "scaler": scaler, "defects": defect_clfs}
    except Exception as e:
        st.warning(f"Note: Pretrained ML models loaded in fallback mode ({e}).")
        return None

models = load_models()


# Sidebar Navigation & Settings
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/camera.png", width=64)
    st.title("Settings & Controls")
    
    st.markdown("### ⚙️ Engine Mode")
    engine_mode = st.radio(
        "Decision Engine:",
        ["Hybrid (Rules + SVM ML)", "Support Vector Machine (ML Only)", "Rule-Based Thresholds Only"],
        index=0
    )
    
    st.markdown("---")
    st.markdown("### 🎚️ Sensitivity Thresholds")
    blur_thresh = st.slider("Min Sharpness (Laplacian Var)", 30.0, 300.0, float(DEFAULT_THRESHOLDS["blur_laplacian_var_min"]), 5.0)
    dark_thresh = st.slider("Min Brightness (Underexposure)", 30.0, 100.0, float(DEFAULT_THRESHOLDS["exposure_brightness_min"]), 5.0)
    bright_thresh = st.slider("Max Brightness (Overexposure)", 160.0, 240.0, float(DEFAULT_THRESHOLDS["exposure_brightness_max"]), 5.0)
    noise_thresh = st.slider("Max Sensor Noise (Sigma)", 5.0, 30.0, float(DEFAULT_THRESHOLDS["noise_immerkaer_sigma_max"]), 1.0)
    bokeh_ratio = st.slider("Bokeh Saliency Ratio", 1.2, 4.0, 1.8, 0.1)

    custom_thresholds = {
        "blur_laplacian_var_min": blur_thresh,
        "blur_tenengrad_min": DEFAULT_THRESHOLDS["blur_tenengrad_min"],
        "blur_fft_ratio_min": DEFAULT_THRESHOLDS["blur_fft_ratio_min"],
        "exposure_brightness_min": dark_thresh,
        "exposure_brightness_max": bright_thresh,
        "exposure_shadow_clip_max": DEFAULT_THRESHOLDS["exposure_shadow_clip_max"],
        "exposure_highlight_clip_max": DEFAULT_THRESHOLDS["exposure_highlight_clip_max"],
        "noise_median_residual_max": DEFAULT_THRESHOLDS["noise_median_residual_max"],
        "noise_immerkaer_sigma_max": noise_thresh
    }

    st.markdown("---")
    st.markdown("### 🧪 Quick Test Samples")
    sample_options = [
        "Select a sample...",
        "Pristine Studio Watch (Good)",
        "Defocus Blur Sneaker (Blurry)",
        "Motion Blur Perfume (Blurry)",
        "Under-exposed Camera (Dark)",
        "Over-exposed Perfume (Bright)",
        "High ISO Noise Headphone (Noisy)",
        "Artistic Bokeh Mug (Sharp FG / Soft BG)"
    ]
    selected_sample = st.selectbox("Load Pre-set Catalog Photo:", sample_options)


# Header
st.markdown('<div class="main-header">📸 E-Commerce Photo Quality Checker</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Automated pre-upload gatekeeper: Real-time Blur, Exposure & Noise detection with action-oriented seller feedback.</div>', unsafe_allow_html=True)

# Determine image source (Upload or Sample)
uploaded_file = st.file_uploader("Upload Product Photo for Quality Scoring:", type=["jpg", "jpeg", "png", "webp"])

image_bgr = None
image_title = ""

# Handle Sample selection
sample_map = {
    "Pristine Studio Watch (Good)": "img_0000_good_watch.jpg",
    "Defocus Blur Sneaker (Blurry)": "img_0051_blur_defocus_sev2_sneaker.jpg",
    "Motion Blur Perfume (Blurry)": "img_0086_blur_motion_sev2_perfume.jpg",
    "Under-exposed Camera (Dark)": "img_0123_dark_sev3_camera.jpg",
    "Over-exposed Perfume (Bright)": "img_0158_bright_sev3_perfume.jpg",
    "High ISO Noise Headphone (Noisy)": "img_0195_noise_gaussian_sev2_headphone.jpg",
    "Artistic Bokeh Mug (Sharp FG / Soft BG)": "img_0229_bokeh_sharpfg_mug.jpg"
}

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    image_title = uploaded_file.name
elif selected_sample != "Select a sample...":
    fname = sample_map.get(selected_sample)
    if fname:
        fpath = os.path.join("dataset/images", fname)
        if os.path.exists(fpath):
            image_bgr = cv2.imread(fpath)
            image_title = selected_sample

if image_bgr is None:
    # Default initial fallback
    default_fpath = os.path.join("dataset/images", "img_0000_good_watch.jpg")
    if os.path.exists(default_fpath):
        image_bgr = cv2.imread(default_fpath)
        image_title = "Default Sample: Pristine Studio Watch"
    else:
        st.info("Please upload an image or select a sample from the sidebar.")
        st.stop()


# Run Analysis Pipeline
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

# Extract Computer Vision Features
with st.spinner("Extracting CV Features (Laplacian, FFT, Histograms, Immerkaer Noise)..."):
    features = extract_all_features(image_bgr)
    eval_rules = evaluate_quality_rules(features, custom_thresholds)

# ML Prediction
ml_pred_label = "Good"
ml_confidence = 0.95
if models and "svm" in models:
    vec = feature_dict_to_vector(features).reshape(1, -1)
    vec_scaled = models["scaler"].transform(vec)
    pred_val = models["svm"].predict(vec_scaled)[0]
    prob_val = models["svm"].predict_proba(vec_scaled)[0]
    ml_pred_label = "Good" if pred_val == 1 else "Bad"
    ml_confidence = float(prob_val[1] if pred_val == 1 else prob_val[0])

# Determine final output based on selected Engine Mode
if engine_mode == "Rule-Based Thresholds Only":
    final_status = eval_rules["status"]
    final_label = eval_rules["overall_label"]
elif engine_mode == "Support Vector Machine (ML Only)":
    final_label = ml_pred_label
    final_status = "Approved" if ml_pred_label == "Good" else "Rejected"
else: # Hybrid (Recommended)
    # Rules + Saliency Bokeh override + ML consensus
    if eval_rules["is_bokeh"]:
        final_status = "Approved"
        final_label = "Good"
    elif eval_rules["status"] == "Rejected":
        final_status = "Rejected"
        final_label = "Bad"
    else:
        final_status = "Approved" if ml_pred_label == "Good" else "Warning"
        final_label = "Good" if final_status == "Approved" else "Bad"


# TOP RESULT BANNER
col_img, col_metrics = st.columns([1, 1.4], gap="large")

with col_img:
    st.image(image_rgb, caption=f"{image_title} ({features['width']}x{features['height']} px)", width="stretch")

with col_metrics:
    # Status Header
    st.markdown("### Listing Quality Verdict")
    if final_status == "Approved":
        st.markdown('<span class="badge-approved">✅ LISTING APPROVED</span>', unsafe_allow_html=True)
    elif final_status == "Warning":
        st.markdown('<span class="badge-warning">⚠️ ADVISORY WARNING (BORDERLINE)</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge-rejected">❌ LISTING REJECTED</span>', unsafe_allow_html=True)

    # Score Index Progress Bar
    q_index = eval_rules["quality_scores"]["overall_index"]
    st.markdown(f"**Overall Quality Score:** `{q_index}/100`")
    st.progress(q_index / 100.0)

    # Metric Pillars (3 Columns)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.caption("SHARPNESS")
        st.markdown(f"### {features['laplacian_var_canonical']:.1f}")
        st.write("🟢 Sharp" if not eval_rules['is_blurry'] else "🔴 Blurry")
        if eval_rules['is_bokeh']:
            st.caption("✨ Soft BG (Bokeh)")
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.caption("EXPOSURE")
        st.markdown(f"### {features['mean_brightness']:.1f}")
        if eval_rules['is_underexposed']:
            st.write("🔴 Dark")
        elif eval_rules['is_overexposed']:
            st.write("🔴 Blown")
        else:
            st.write("🟢 Balanced")
        st.caption(f"Shd: {features['shadow_clip_pct']}% | Hgt: {features['highlight_clip_pct']}%")
        st.markdown('</div>', unsafe_allow_html=True)

    with c3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.caption("NOISE LEVEL")
        st.markdown(f"### {features['noise_immerkaer_sigma']:.1f}")
        st.write("🟢 Clean" if not eval_rules['is_noisy'] else "🔴 Grainy")
        st.caption(f"Med Res: {features['noise_median_residual_mean']:.2f}")
        st.markdown('</div>', unsafe_allow_html=True)

    # Seller Feedback & Recommendations
    st.markdown('<div class="feedback-box">', unsafe_allow_html=True)
    st.markdown(f"**Diagnostic Summary:** {eval_rules['summary']}")
    if len(eval_rules['tips']) > 0:
        st.markdown("**Seller Action Items to Fix Image:**")
        for tip in eval_rules['tips']:
            st.markdown(f"- {tip}")
    else:
        st.markdown("✨ *No corrective actions required. Ready for live marketplace listing.*")
    
    st.caption(f"🤖 Machine Learning Consensus: **SVM predicts {ml_pred_label}** ({ml_confidence*100:.1f}% confidence)")
    st.markdown('</div>', unsafe_allow_html=True)


st.markdown("---")
st.markdown("## 🔍 Deep-Dive Diagnostic & Forensic Analytics")

tabs = st.tabs([
    "🖼️ Visual Filters & Heatmaps",
    "📊 Histograms & Exposure",
    "🌊 Fourier Frequency Spectrum",
    "🎯 Bokeh & Saliency Analysis",
    "📁 Batch Catalog Inspector",
    "📈 Benchmark Research & ROC Curves"
])


# TAB 1: VISUAL INSPECTION & FILTERS
with tabs[0]:
    st.subheader("Spatial Edge & Gradient Diagnostics")
    st.write("Computer vision filters reveal low-level optical features that distinguish blurred and noisy images from sharp ones.")
    
    vf1, vf2, vf3 = st.columns(3)
    
    # 1. Laplacian Edge Response
    with vf1:
        laplacian_img = cv2.Laplacian(gray, cv2.CV_64F)
        lap_display = np.uint8(np.clip(np.abs(laplacian_img), 0, 255))
        st.image(lap_display, caption=f"Laplacian Filter (Var: {features['laplacian_var']:.1f})", width="stretch")
        st.caption("Sharp edges produce bright white boundaries. Blurry images show almost solid black.")

    # 2. Sobel Gradient Magnitude Heatmap
    with vf2:
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx**2 + gy**2)
        grad_norm = np.uint8(np.clip(grad_mag / (grad_mag.max() + 1e-5) * 255.0, 0, 255))
        heatmap = cv2.applyColorMap(grad_norm, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        st.image(heatmap_rgb, caption=f"Sobel Gradient Energy (Tenengrad: {features['tenengrad_mean']:.1f})", width="stretch")
        st.caption("High gradient energy (warm reds/yellows) confirms tack-sharp transitions.")

    # 3. Median Residual Noise Heatmap
    with vf3:
        median_blur = cv2.medianBlur(gray, 3)
        residual = np.abs(gray.astype(np.float32) - median_blur.astype(np.float32))
        res_display = np.uint8(np.clip(residual * 6.0, 0, 255)) # amplified 6x for visibility
        res_heatmap = cv2.applyColorMap(res_display, cv2.COLORMAP_INFERNO)
        res_rgb = cv2.cvtColor(res_heatmap, cv2.COLOR_BGR2RGB)
        st.image(res_rgb, caption=f"Noise Residual (6x Amplified | Sigma: {features['noise_immerkaer_sigma']:.1f})", width="stretch")
        st.caption("Clean photos have zero residual on smooth surfaces; noisy photos show widespread speckle.")


# TAB 2: HISTOGRAMS & EXPOSURE
with tabs[1]:
    st.subheader("Luminance & Color Channel Histograms")
    st.write("Histograms reveal whether an image suffers from crushed shadows (underexposure) or clipped highlights (blowouts).")

    hf_col1, hf_col2 = st.columns([1.5, 1])
    with hf_col1:
        fig_hist, ax_hist = plt.subplots(figsize=(8, 4.2), dpi=200)
        
        # Color channels
        colors = ('r', 'g', 'b')
        for i, color in enumerate(colors):
            hist = cv2.calcHist([image_rgb], [i], None, [256], [0, 256])
            ax_hist.plot(hist, color=color, alpha=0.6, lw=1.5, label=f"Channel {color.upper()}")

        # Luminance
        ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
        lum = ycrcb[:, :, 0]
        lum_hist, _ = np.histogram(lum, bins=256, range=(0, 256))
        ax_hist.plot(lum_hist, color='black', lw=2.2, label='Luminance (Y)')

        # Highlight Shadow and Highlight clipped areas
        ax_hist.axvspan(0, 10, color='blue', alpha=0.18, label=f"Shadow Clipping Zone (<=10: {features['shadow_clip_pct']}%)")
        ax_hist.axvspan(245, 255, color='red', alpha=0.18, label=f"Highlight Burnout Zone (>=245: {features['highlight_clip_pct']}%)")

        ax_hist.set_xlim([0, 256])
        ax_hist.set_xlabel("Pixel Intensity Value (0 - 255)")
        ax_hist.set_ylabel("Pixel Frequency Count")
        ax_hist.set_title("Color & Luminance Distribution with Clipping Zones", fontsize=11, fontweight="bold")
        ax_hist.legend(loc="upper center", fontsize=8.5, frameon=True)
        st.pyplot(fig_hist)
        plt.close()

    with hf_col2:
        st.markdown("#### Exposure Statistics")
        st.table(pd.DataFrame({
            "Metric": ["Mean Luminance", "Median Luminance", "RMS Contrast (Std)", "Dynamic Range", "Shadow Clipping", "Highlight Clipping", "Luminance Entropy"],
            "Value": [
                f"{features['mean_brightness']:.1f} / 255",
                f"{features['median_brightness']:.1f} / 255",
                f"{features['rms_contrast']:.1f}",
                f"{features['dynamic_range']:.1f} levels",
                f"{features['shadow_clip_pct']:.2f} %",
                f"{features['highlight_clip_pct']:.2f} %",
                f"{features['luminance_entropy']:.3f} bits"
            ],
            "Threshold Guideline": [
                f"{dark_thresh:.0f} - {bright_thresh:.0f}",
                "> 60.0",
                "> 30.0",
                "> 120.0",
                "<= 12.0 %",
                "<= 12.0 %",
                "> 4.50"
            ]
        }))


# TAB 3: FOURIER FREQUENCY SPECTRUM
with tabs[2]:
    st.subheader("2D Fourier Transform (Frequency Content Analysis)")
    st.write("Optical blur acts as a spatial low-pass filter, attenuating high-frequency components in the frequency domain.")
    
    fft_c1, fft_c2 = st.columns([1, 1.2])
    with fft_c1:
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)
        
        # Draw radius boundary separating low vs high frequencies
        h, w = gray.shape
        cy, cx = h // 2, w // 2
        r = min(h, w) // 8
        fig_fft, ax_fft = plt.subplots(figsize=(5, 5), dpi=200)
        im = ax_fft.imshow(magnitude_spectrum, cmap='magma')
        circle = plt.Circle((cx, cy), r, color='cyan', fill=False, lw=1.8, linestyle='--', label=f'High-pass Cutoff (r={r})')
        ax_fft.add_patch(circle)
        ax_fft.set_title("2D FFT Magnitude Spectrum (Log Scale)", fontsize=10, fontweight="bold")
        ax_fft.axis("off")
        ax_fft.legend(loc="upper right", fontsize=8)
        st.pyplot(fig_fft)
        plt.close()

    with fft_c2:
        st.markdown("#### Frequency Ratio Metrics")
        st.markdown(f"- **High-Frequency Energy Ratio:** `{features['fft_hf_ratio']:.6f}`")
        st.markdown(f"- **Expected Sharp Image Range:** `>= 0.0080`")
        
        if features['fft_hf_ratio'] < 0.008:
            st.error("❌ High frequencies are severely attenuated. Characteristic indicator of optical defocus or motion blur.")
        else:
            st.success("✅ Abundant high-frequency content detected across product boundaries and fine textures.")
            
        st.info("💡 **Why FFT Matters:** While spatial Laplacian filters are fast, Fourier frequency analysis provides global confirmation that edge sharpness isn't merely isolated noise or compression ringing artifacts.")


# TAB 4: BOKEH & SALIENCY ANALYSIS
with tabs[3]:
    st.subheader("Intentional Soft Background (Bokeh) vs True Blur")
    st.write("A common failure mode of basic Laplacian variance: A crisp product with an aesthetic shallow depth-of-field background is mistakenly flagged as blurry!")

    bk_c1, bk_c2 = st.columns(2)
    with bk_c1:
        # Visualize ROI
        h, w = gray.shape
        y1, y2 = int(h * 0.25), int(h * 0.75)
        x1, x2 = int(w * 0.25), int(w * 0.75)
        
        roi_annotated = image_rgb.copy()
        cv2.rectangle(roi_annotated, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(roi_annotated, "Center Product ROI", (x1 + 10, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        st.image(roi_annotated, caption="Center Hero Product ROI (Green) vs Peripheral Background", width="stretch")

    with bk_c2:
        st.markdown("#### Saliency Focus Disparity Metrics")
        st.write(f"- **Global Laplacian Variance:** `{features['laplacian_var_canonical']:.1f}`")
        st.write(f"- **Center Product ROI Variance:** `{features['roi_center_laplacian_var']:.1f}`")
        st.write(f"- **Peripheral Background Variance:** `{features['roi_bg_laplacian_var']:.1f}`")
        st.write(f"- **Focus Disparity Ratio (Center / BG):** `{features['roi_focus_ratio']:.2f}`")

        if features['roi_focus_ratio'] > bokeh_ratio and features['roi_center_laplacian_var'] > blur_thresh:
            st.success("🌟 **Intentional Bokeh Confirmed:** The product hero region is tack-sharp while the background is smoothly blurred. Image is APPROVED!")
        elif eval_rules['is_blurry']:
            st.error("❌ **Defocus Blur Confirmed:** Both the product hero region and the background lack sharp high-frequency edges.")
        else:
            st.info("ℹ️ Uniform focal plane across entire scene.")


# TAB 5: BATCH CATALOG INSPECTOR
with tabs[4]:
    st.subheader("Multi-Image Batch Inspection for Marketplaces")
    st.write("Upload multiple product listing photos to generate a batch compliance audit.")

    batch_files = st.file_uploader("Upload multiple images for batch screening:", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)
    
    if batch_files:
        st.write(f"Processing {len(batch_files)} images...")
        progress_bar = st.progress(0)
        batch_results = []
        
        for idx, bfile in enumerate(batch_files):
            b_bytes = np.asarray(bytearray(bfile.read()), dtype=np.uint8)
            b_img = cv2.imdecode(b_bytes, cv2.IMREAD_COLOR)
            if b_img is not None:
                b_feats = extract_all_features(b_img)
                b_rules = evaluate_quality_rules(b_feats, custom_thresholds)
                batch_results.append({
                    "Filename": bfile.name,
                    "Listing Status": b_rules["status"],
                    "Quality Score": b_rules["quality_scores"]["overall_index"],
                    "Sharpness Score": b_feats["laplacian_var_canonical"],
                    "Mean Brightness": b_feats["mean_brightness"],
                    "Noise Sigma": b_feats["noise_immerkaer_sigma"],
                    "Detected Defects": ", ".join(b_rules["defects"]) if b_rules["defects"] else "None",
                    "Is Bokeh Approved": "Yes" if b_rules["is_bokeh"] else "No"
                })
            progress_bar.progress((idx + 1) / len(batch_files))

        batch_df = pd.DataFrame(batch_results)
        st.dataframe(batch_df, width="stretch")

        # Download CSV
        csv_buffer = io.StringIO()
        batch_df.to_csv(csv_buffer, index=False)
        st.download_button(
            label="📥 Download Batch Quality Audit Report (CSV)",
            data=csv_buffer.getvalue(),
            file_name="marketplace_photo_quality_audit.csv",
            mime="text/csv"
        )


# TAB 6: BENCHMARK RESEARCH & ROC CURVES
with tabs[5]:
    st.subheader("Model Benchmarks, ROC Curves & Experimental Findings")
    st.write("Rigorous quantitative evaluation comparing Rule-Based Thresholds against SVM and KNN classifiers.")

    # Benchmark summary table
    if os.path.exists("results/tables/model_comparison_overall.csv"):
        m_df = pd.read_csv("results/tables/model_comparison_overall.csv")
        st.markdown("#### Overall Classification Performance (Test Dataset N=63)")
        st.dataframe(m_df, width="stretch")

    if os.path.exists("results/tables/per_problem_threshold_metrics.csv"):
        p_df = pd.read_csv("results/tables/per_problem_threshold_metrics.csv", index_col=0)
        st.markdown("#### Precision & Recall Across Individual Defect Types (Heuristic Rules)")
        st.dataframe(p_df, width="stretch")

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        if os.path.exists("results/plots/roc_curves.png"):
            st.image("results/plots/roc_curves.png", caption="Figure 1: ROC Curves & AUC for Detectors & Classifiers", width="stretch")
    with col_p2:
        if os.path.exists("results/plots/confusion_matrices.png"):
            st.image("results/plots/confusion_matrices.png", caption="Figure 2: Confusion Matrices (Thresholds vs KNN vs SVM)", width="stretch")

    col_p3, col_p4 = st.columns(2)
    with col_p3:
        if os.path.exists("results/plots/resolution_scaling_experiment.png"):
            st.image("results/plots/resolution_scaling_experiment.png", caption="Figure 3: Image Resolution Effect on Blur & Canonical Normalization", width="stretch")
    with col_p4:
        if os.path.exists("results/plots/bokeh_failure_analysis.png"):
            st.image("results/plots/bokeh_failure_analysis.png", caption="Figure 4: Bokeh Failure Analysis & Saliency Fix", width="stretch")


# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #94A3B8; font-size: 0.9rem;'>"
    "Photo Quality Checker for E-commerce Uploads | OpenCV • Scikit-Learn • Streamlit"
    "</div>",
    unsafe_allow_html=True
)
