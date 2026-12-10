"""
quality_analyzer.py
Comprehensive computer vision algorithms for:
1. Blur Detection (Laplacian Variance, Tenengrad Gradient, FFT High-Frequency Ratio, Resolution Normalization, ROI/Saliency)
2. Exposure Evaluation (Histogram analysis, Mean Luminance, Shadow & Highlight Clipping, RMS Contrast)
3. Noise Estimation (Median Filter Residual, Fast Immerkaer Laplacian Operator)
4. Heuristic Rule-Based Decision Engine & Actionable Seller Feedback
"""

import numpy as np
import cv2
from typing import Dict, Tuple, Any

# Canonical resolution for resolution-invariant blur normalization
CANONICAL_SIZE = (512, 512)

# Default Rule-Based Decision Thresholds (Calibrated empirically)
DEFAULT_THRESHOLDS = {
    "blur_laplacian_var_min": 100.0,      # Images below this are flagged as blurry
    "blur_tenengrad_min": 120.0,          # Gradient energy threshold
    "blur_fft_ratio_min": 0.008,          # High-frequency spectral energy ratio
    "exposure_brightness_min": 65.0,      # Below this -> Under-exposed / Dark
    "exposure_brightness_max": 200.0,     # Above this -> Over-exposed / Bright
    "exposure_shadow_clip_max": 12.0,     # Max allowable shadow clipping percentage (% pixels <= 10)
    "exposure_highlight_clip_max": 12.0,  # Max allowable highlight clipping percentage (% pixels >= 245)
    "noise_median_residual_max": 5.5,     # Mean absolute median filter difference
    "noise_immerkaer_sigma_max": 14.0     # Immerkaer noise standard deviation
}


def compute_blur_metrics(gray: np.ndarray) -> Dict[str, float]:
    """
    Computes blur metrics on a grayscale image:
    1. Laplacian Variance: Var(Laplacian(I))
    2. Tenengrad Gradient Measure: Mean squared Sobel gradient magnitude
    3. Modified Laplacian (LAPM): Sum of absolute second derivatives
    4. Frequency domain (FFT) high-frequency ratio
    5. Resolution-normalized Laplacian Variance
    """
    h, w = gray.shape
    
    # 1. Standard Laplacian Variance
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(laplacian.var())
    
    # 2. Tenengrad Gradient Energy (Sobel)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx**2 + gy**2)
    tenengrad_mean = float(np.mean(grad_mag))
    tenengrad_energy = float(np.mean(gx**2 + gy**2))
    
    # 3. FFT High-Frequency Energy Ratio
    # Compute 2D Fourier Transform
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = np.abs(fshift)
    
    # Mask low frequencies within center radius r
    cy, cx = h // 2, w // 2
    r = min(h, w) // 8  # Cutoff radius for low frequencies
    y, x = np.ogrid[:h, :w]
    mask_high = ((x - cx)**2 + (y - cy)**2) > (r**2)
    
    total_energy = np.sum(magnitude_spectrum) + 1e-8
    high_freq_energy = np.sum(magnitude_spectrum[mask_high])
    fft_hf_ratio = float(high_freq_energy / total_energy)
    
    # 4. Resolution-Normalized Laplacian Variance
    # Resize to canonical size (512x512) to make metric invariant to camera resolution
    if (w, h) != CANONICAL_SIZE:
        gray_canonical = cv2.resize(gray, CANONICAL_SIZE, interpolation=cv2.INTER_AREA if (w > CANONICAL_SIZE[0]) else cv2.INTER_LINEAR)
        lap_canonical = cv2.Laplacian(gray_canonical, cv2.CV_64F)
        lap_var_canonical = float(lap_canonical.var())
    else:
        lap_var_canonical = lap_var

    return {
        "laplacian_var": round(lap_var, 3),
        "laplacian_var_canonical": round(lap_var_canonical, 3),
        "tenengrad_mean": round(tenengrad_mean, 3),
        "tenengrad_energy": round(tenengrad_energy, 3),
        "fft_hf_ratio": round(fft_hf_ratio, 6)
    }


def compute_roi_blur(gray: np.ndarray) -> Dict[str, float]:
    """
    Computes blur metrics specifically on the central foreground ROI vs background.
    Addresses the 'Bokeh / Shallow Depth-of-Field' failure case where background is soft
    but central product is sharp.
    """
    h, w = gray.shape
    # Central 50% bounding box represents the product hero region
    y1, y2 = int(h * 0.25), int(h * 0.75)
    x1, x2 = int(w * 0.25), int(w * 0.75)
    
    roi_center = gray[y1:y2, x1:x2]
    
    # Background peripheral regions (top, bottom, left, right strips)
    bg_mask = np.ones((h, w), dtype=bool)
    bg_mask[y1:y2, x1:x2] = False
    
    lap_full = cv2.Laplacian(gray, cv2.CV_64F)
    lap_center = cv2.Laplacian(roi_center, cv2.CV_64F)
    
    center_var = float(lap_center.var())
    bg_var = float(lap_full[bg_mask].var())
    
    # Saliency / Focus disparity ratio: Center sharpness / Background sharpness
    focus_ratio = float(center_var / (bg_var + 1e-4))
    
    return {
        "roi_center_laplacian_var": round(center_var, 3),
        "roi_bg_laplacian_var": round(bg_var, 3),
        "roi_focus_ratio": round(focus_ratio, 3)
    }


def compute_exposure_metrics(image: np.ndarray) -> Dict[str, Any]:
    """
    Computes exposure and histogram metrics:
    - Mean Luminance / Brightness (Y channel of YCrCb)
    - Clipped Shadows Percentage (Luminance <= 10)
    - Clipped Highlights Percentage (Luminance >= 245)
    - RMS Contrast (Luminance standard deviation)
    - Dynamic Range (99th percentile - 1st percentile)
    - Histogram skewness
    """
    if len(image.shape) == 3:
        # Convert to YCrCb to get perceptual luminance channel Y
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        lum = ycrcb[:, :, 0]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        lum = image
        gray = image

    total_pixels = float(lum.size)
    mean_brightness = float(np.mean(lum))
    median_brightness = float(np.median(lum))
    std_contrast = float(np.std(lum))
    
    # Shadow clipping (underexposure indicator)
    shadow_pixels = np.sum(lum <= 10)
    shadow_clip_pct = float((shadow_pixels / total_pixels) * 100.0)
    
    # Highlight clipping (overexposure / blowout indicator)
    highlight_pixels = np.sum(lum >= 245)
    highlight_clip_pct = float((highlight_pixels / total_pixels) * 100.0)
    
    # Dynamic range
    p1 = np.percentile(lum, 1)
    p99 = np.percentile(lum, 99)
    dynamic_range = float(p99 - p1)
    
    # Calculate 256-bin histogram for plotting and entropy
    hist, _ = np.histogram(lum, bins=256, range=(0, 256))
    hist_prob = hist / (total_pixels + 1e-8)
    # Shannon Entropy of luminance histogram
    hist_entropy = -float(np.sum([p * np.log2(p) for p in hist_prob if p > 0]))

    return {
        "mean_brightness": round(mean_brightness, 2),
        "median_brightness": round(median_brightness, 2),
        "rms_contrast": round(std_contrast, 2),
        "shadow_clip_pct": round(shadow_clip_pct, 2),
        "highlight_clip_pct": round(highlight_clip_pct, 2),
        "dynamic_range": round(dynamic_range, 2),
        "luminance_entropy": round(hist_entropy, 3)
    }


def compute_noise_metrics(gray: np.ndarray) -> Dict[str, float]:
    """
    Estimates sensor / ISO noise:
    1. Median Filter Residual:
       R = |I - median_blur(I, 3)|. High in noisy images across uniform textures.
    2. Fast Immerkaer Laplacian Operator:
       Standard single-image noise variance estimator using the 3x3 filter:
       [ 1 -2  1]
       [-2  4 -2]
       [ 1 -2  1]
    """
    # 1. Median filter residual
    median_filtered = cv2.medianBlur(gray, 3)
    residual = np.abs(gray.astype(np.float32) - median_filtered.astype(np.float32))
    residual_mean = float(np.mean(residual))
    residual_std = float(np.std(residual))
    
    # 2. Fast Immerkaer Noise Estimator
    h, w = gray.shape
    M = np.array([[1, -2, 1],
                  [-2, 4, -2],
                  [1, -2, 1]], dtype=np.float32)
    filtered = cv2.filter2D(gray.astype(np.float32), -1, M)
    # Exclude border pixels
    inner = filtered[1:h-1, 1:w-1]
    sigma_est = float(np.sum(np.abs(inner)) * np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2)))
    
    return {
        "noise_median_residual_mean": round(residual_mean, 3),
        "noise_median_residual_std": round(residual_std, 3),
        "noise_immerkaer_sigma": round(sigma_est, 3)
    }


def extract_all_features(image: np.ndarray) -> Dict[str, Any]:
    """
    Extracts complete dictionary of all image quality features.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
        
    blur_feats = compute_blur_metrics(gray)
    roi_feats = compute_roi_blur(gray)
    exp_feats = compute_exposure_metrics(image)
    noise_feats = compute_noise_metrics(gray)
    
    h, w = gray.shape
    
    features = {
        "width": w,
        "height": h,
        **blur_feats,
        **roi_feats,
        **exp_feats,
        **noise_feats
    }
    return features


def feature_dict_to_vector(feat_dict: Dict[str, Any]) -> np.ndarray:
    """
    Transforms feature dictionary into a normalized 1D numpy array for ML model input.
    """
    keys = [
        "laplacian_var_canonical",
        "tenengrad_mean",
        "tenengrad_energy",
        "fft_hf_ratio",
        "roi_center_laplacian_var",
        "roi_focus_ratio",
        "mean_brightness",
        "rms_contrast",
        "shadow_clip_pct",
        "highlight_clip_pct",
        "dynamic_range",
        "luminance_entropy",
        "noise_median_residual_mean",
        "noise_immerkaer_sigma"
    ]
    return np.array([feat_dict[k] for k in keys], dtype=np.float32)

FEATURE_COLUMNS = [
    "laplacian_var_canonical",
    "tenengrad_mean",
    "tenengrad_energy",
    "fft_hf_ratio",
    "roi_center_laplacian_var",
    "roi_focus_ratio",
    "mean_brightness",
    "rms_contrast",
    "shadow_clip_pct",
    "highlight_clip_pct",
    "dynamic_range",
    "luminance_entropy",
    "noise_median_residual_mean",
    "noise_immerkaer_sigma"
]


def evaluate_quality_rules(features: Dict[str, Any], thresholds: Dict[str, float] = None) -> Dict[str, Any]:
    """
    Heuristic rule-based assessment that compares computed features with calibrated thresholds.
    Also handles Bokeh detection where center ROI is sharp even if global blur is moderate.
    Returns:
        status: "Approved", "Warning", "Rejected"
        defects: List of detected problems
        scores: Dict of sub-scores (0-100)
        feedback: Actionable seller advice
    """
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS
        
    defects = []
    tips = []
    
    # 1. Blur evaluation (with Bokeh-awareness)
    lap_score = features["laplacian_var_canonical"]
    roi_lap_score = features["roi_center_laplacian_var"]
    tenengrad = features["tenengrad_mean"]
    
    is_blurry = False
    is_bokeh = False

    # 2. Exposure evaluation (run FIRST so over-exposed images aren't saved by bokeh path)
    brightness = features["mean_brightness"]
    shadow_clip = features["shadow_clip_pct"]
    highlight_clip = features["highlight_clip_pct"]

    is_dark = False
    is_bright = False

    if brightness < thresholds["exposure_brightness_min"] or shadow_clip > thresholds["exposure_shadow_clip_max"]:
        is_dark = True
        defects.append("Under-exposed (Too Dark)")
        tips.append(
            f"Image is too dark (Luminance: {brightness:.1f}/255, Crushed shadows: {shadow_clip:.1f}%). "
            "Action: Shoot near a bright natural window or add two soft LED desk lamps at 45-degree angles. Increase exposure compensation (+1.0 EV)."
        )
    elif brightness > thresholds["exposure_brightness_max"] or highlight_clip > thresholds["exposure_highlight_clip_max"]:
        is_bright = True
        defects.append("Over-exposed (Too Bright)")
        tips.append(
            f"Image is over-exposed with washed-out details (Luminance: {brightness:.1f}/255, Blown highlights: {highlight_clip:.1f}%). "
            "Action: Turn off direct flash. Diffuse harsh spotlights using white paper/cloth or lower phone exposure slider."
        )

    # 1. Blur evaluation (with Bokeh-awareness) — after exposure so over-bright can't bypass via bokeh
    if lap_score < thresholds["blur_laplacian_var_min"]:
        # Bokeh protection criteria:
        # (a) Center product ROI must be meaningfully sharper than background (roi_focus_ratio > 3.0)
        # (b) Center ROI variance itself must meet the sharpness threshold (product is actually sharp)
        # (c) Global lap_score must be at least 25% of threshold — prevents severe motion blur from triggering
        # (d) No exposure defect — prevents washed-out/dark blurred images from masking as bokeh
        bokeh_roi_sharp = roi_lap_score >= (thresholds["blur_laplacian_var_min"] * 1.2)
        bokeh_ratio_high = features["roi_focus_ratio"] > 3.0
        bokeh_not_extreme = lap_score >= (thresholds["blur_laplacian_var_min"] * 0.3)
        bokeh_exposure_ok = not is_dark and not is_bright
        # FFT high-freq ratio should still be detectable for the product's own textures
        fft_ok = features["fft_hf_ratio"] > 0.003
        # Anti-motion-blur guard: Motion-blurred images have characteristically low gradient energy.
        # Genuine bokeh still has sharp product edges so tenengrad mean is high (>10).
        tenengrad_ok = features["tenengrad_mean"] > 10.0

        if bokeh_roi_sharp and bokeh_ratio_high and bokeh_not_extreme and bokeh_exposure_ok and fft_ok and tenengrad_ok:
            is_bokeh = True
        else:
            is_blurry = True
            defects.append("Blurry Image")
            tips.append(
                f"Camera shake or misfocus detected (Sharpness score: {lap_score:.1f}, required: >= {thresholds['blur_laplacian_var_min']}). "
                "Action: Wipe camera lens, tap your phone screen directly on the product to lock focus, and hold camera steady or use a tabletop tripod."
            )

    # 3. Noise evaluation
    noise_residual = features["noise_median_residual_mean"]
    noise_sigma = features["noise_immerkaer_sigma"]

    is_noisy = False
    if noise_residual > thresholds["noise_median_residual_max"] or noise_sigma > thresholds["noise_immerkaer_sigma_max"]:
        is_noisy = True
        defects.append("High Sensor Noise / Grain")
        tips.append(
            f"Grainy image from low-light sensor noise (Noise level: {noise_sigma:.1f}, allowable: <= {thresholds['noise_immerkaer_sigma_max']}). "
            "Action: Avoid shooting in dark rooms that force your camera into high ISO. Brighten the room before taking the picture."
        )

    # Overall Status determination
    if len(defects) == 0:
        status = "Approved"
        overall_label = "Good"
        summary = "Image quality meets marketplace standards! Product is sharp, clear, and well-lit."
    elif is_bokeh and len(defects) == 0:
        status = "Approved"
        overall_label = "Good"
        summary = "Approved with artistic soft background (Product focus is crisp)."
    else:
        status = "Rejected"
        overall_label = "Bad"
        summary = f"Image failed listing quality checks: {', '.join(defects)}."

    # Normalized 0-100 Quality Scores for UI gauges
    blur_normalized = min(100.0, max(0.0, (lap_score / (thresholds["blur_laplacian_var_min"] * 2.5)) * 100.0))
    
    # Exposure score: 100 is optimal balanced brightness (~128 with low clipping)
    exp_dist = abs(brightness - 135.0)
    exp_clip_penalty = (shadow_clip + highlight_clip) * 1.5
    exposure_normalized = max(0.0, min(100.0, 100.0 - (exp_dist * 0.8 + exp_clip_penalty)))
    
    # Noise score: 100 is pristine zero noise
    noise_penalty = (noise_sigma / thresholds["noise_immerkaer_sigma_max"]) * 50.0
    noise_normalized = max(0.0, min(100.0, 100.0 - noise_penalty))
    
    overall_quality_index = round(0.40 * blur_normalized + 0.35 * exposure_normalized + 0.25 * noise_normalized, 1)

    return {
        "status": status,
        "overall_label": overall_label,
        "defects": defects,
        "is_blurry": is_blurry,
        "is_underexposed": is_dark,
        "is_overexposed": is_bright,
        "is_noisy": is_noisy,
        "is_bokeh": is_bokeh,
        "summary": summary,
        "tips": tips,
        "quality_scores": {
            "overall_index": overall_quality_index,
            "sharpness_score": round(blur_normalized, 1),
            "exposure_score": round(exposure_normalized, 1),
            "noise_score": round(noise_normalized, 1)
        }
    }
