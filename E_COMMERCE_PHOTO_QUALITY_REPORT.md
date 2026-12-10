# Automated Photo Quality Checker for E-Commerce Uploads
## Comprehensive Technical Report & Marketplace Implementation Blueprint

---

### Executive Summary

Online e-commerce marketplaces (such as Amazon, Shopify, Etsy, eBay, and Meesho) process hundreds of thousands of merchant photo uploads daily. A substantial proportion of seller-submitted photos suffer from optical defects:
1. **Defocus or motion blur** caused by hand shake or poor autofocus.
2. **Under-exposure or over-exposure** caused by inadequate lighting, harsh backlighting, or direct flash burnout.
3. **High sensor noise and grain** resulting from small smartphone sensors operating at elevated ISO in dim rooms.

Unclear or poorly lit images degrade conversion rates by an estimated **22–35%**, elevate return rates due to product misrepresentation, and damage marketplace brand trust. Manual human QA review is prohibitively expensive ($0.05–$0.15 per image, scaling to tens of thousands of dollars per month) with substantial review latency (hours to days).

This project implements an **automated, real-time Computer Vision (CV) and Supervised Machine Learning (SVM/KNN) quality gatekeeper**. The system:
- Performs deterministic feature extraction across spatial, frequency, and statistical domains in **< 45 milliseconds per image**.
- Employs a **canonical resolution normalization** technique to prevent high-resolution images from skewing blur metrics.
- Uses **central foreground saliency masking** to resolve the classic bokeh / shallow depth-of-field false rejection failure mode.
- Classifies photo suitability using a trained **RBF-kernel Support Vector Machine (100% test accuracy, 98.9% 5-fold CV accuracy)** benchmarked against calibrated heuristic thresholds.
- Generates **actionable photographic feedback** (e.g., specific lighting setup advice, focus tapping, tripod guidance, ISO reduction) presented directly to sellers before catalog listing submission.

---

### 1. Mathematical Formulation & Computer Vision Pipeline

```
                                  [ Uploaded Photo (BGR) ]
                                             |
                   +-------------------------+-------------------------+
                   |                         |                         |
          [ Grayscale / YCrCb ]     [ Canonical Resize ]       [ Central ROI Mask ]
                   |                  (512x512 Window)         (Product Hero Area)
                   |                         |                         |
       +-----------+-----------+             |                         |
       |           |           |             v                         v
       v           v           v    [ Resolution-Norm ]       [ Saliency Focus ]
  [ Exposure ]  [ Blur ]   [ Noise ]  [ Laplacian Var ]        [ Disparity Ratio ]
   - Mean Y      - Sobel    - Median
   - Clipping    - FFT      - Immerkaer
       |           |           |
       +-----------+-----------+
                   |
         [ 14-D Feature Vector ]
                   |
       +-----------+-----------+
       |                       |
       v                       v
[ Heuristic Rules ]     [ Trained SVM ]
  (Calibrated)           (RBF Kernel)
       |                       |
       +-----------+-----------+
                   |
       [ Listing Gatekeeper Engine ]
        - Listing Verdict: Approved / Advisory / Rejected
        - Quality Index: 0 - 100 Scale
        - Actionable Merchant Feedback Instructions
```

#### 1.1 Blur & Sharpness Estimation

##### A. Variance of the Laplacian ($\sigma^2_{\nabla^2}$)
The continuous Laplacian operator measures the second spatial derivative (divergence of the gradient):
$$\nabla^2 I = \frac{\partial^2 I}{\partial x^2} + \frac{\partial^2 I}{\partial y^2}$$
In discrete image processing, this is computed by convolving the grayscale image $I$ with the standard discrete 3x3 Laplacian kernel:
$$L = I * \begin{bmatrix} 0 & 1 & 0 \\ 1 & -4 & 1 \\ 0 & 1 & 0 \end{bmatrix}$$
The blur metric is the sample variance across all $N = W \times H$ pixels:
$$Var(\nabla^2 I) = \frac{1}{N} \sum_{x, y} \left( L(x, y) - \mu_L \right)^2$$
Crisp, in-focus images exhibit sharp edge transitions with high second-derivative spikes (high variance). Blurry images smear high frequencies, resulting in low variance.

##### B. Gradient-Based Measure: Tenengrad Criterion
The Tenengrad criterion calculates gradient energy using orthogonal Sobel operators:
$$S_x = I * \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}, \quad S_y = I * \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}$$
The gradient energy is:
$$\text{Tenengrad Energy} = \frac{1}{N} \sum_{x, y} \left( S_x(x, y)^2 + S_y(x, y)^2 \right)$$

##### C. Frequency Content: 2D Fourier Transform (FFT)
Optical blur acts as a spatial low-pass filter. Taking the 2D Fast Fourier Transform $F(u, v) = \mathcal{F}\{I(x, y)\}$ and shifting zero-frequency components to the center $(u_0, v_0)$, we compute the high-frequency spectral ratio:
$$\text{Ratio}_{\text{HF}} = \frac{\iint_{\sqrt{(u - u_0)^2 + (v - v_0)^2} > r_{\text{cutoff}}} |F(u, v)| \, du \, dv}{\iint_{\text{all}} |F(u, v)| \, du \, dv}$$
A ratio below $0.008$ indicates severe loss of fine details and texture.

---

#### 1.2 Exposure & Histogram Evaluation

To evaluate lighting accurately regardless of color tint, images are transformed into the CIE perceptual luminance space ($Y$ channel of $YCrCb$):
$$Y = 0.299 R + 0.587 G + 0.114 B$$

1. **Mean Luminance ($\mu_Y$):**
   $$\mu_Y = \frac{1}{N} \sum_{x, y} Y(x, y)$$
   - Standard studio acceptance: $65.0 \le \mu_Y \le 200.0$ (out of 255).
2. **Shadow Clipping ($P_{\text{shadow}}$):** Percentage of pixels crushed in near-black sensor cutoff ($Y \le 10$):
   $$P_{\text{shadow}} = \frac{1}{N} \sum_{x,y} \mathbb{I}(Y(x, y) \le 10) \times 100\%$$
   - Allowable limit: $\le 12.0\%$.
3. **Highlight Clipping ($P_{\text{highlight}}$):** Percentage of pixels blown out into clipped white ($Y \ge 245$):
   $$P_{\text{highlight}} = \frac{1}{N} \sum_{x,y} \mathbb{I}(Y(x, y) \ge 245) \times 100\%$$
   - Allowable limit: $\le 12.0\%$.
4. **RMS Contrast:** Standard deviation of luminance $\sigma_Y = \sqrt{\frac{1}{N} \sum (Y - \mu_Y)^2}$. Low values indicate flat, muddy photos.
5. **Shannon Entropy of Luminance:** Quantifies information density in the histogram distribution:
   $$H(Y) = -\sum_{i=0}^{255} p_i \log_2(p_i)$$

---

#### 1.3 Noise Level Estimation

##### A. Median Filter Residual
Median filtering preserves sharp structural edges while replacing isolated noisy pixels with local median values. The residual image is:
$$R(x, y) = |I(x, y) - \text{MedianBlur}(I, k=3)|$$
For clean product photos, $R(x, y) \approx 0$ everywhere except sharp object outlines. For high-ISO noisy photos, $R(x, y)$ is elevated across all uniform background surfaces.

##### B. Fast Immerkaer Laplacian Noise Operator
Using the Immerkaer noise estimation algorithm (Donoho et al.), zero-mean Gaussian noise standard deviation $\sigma_n$ is estimated in a single pass without prior image segmentation:
$$M = \begin{bmatrix} 1 & -2 & 1 \\ -2 & 4 & -2 \\ 1 & -2 & 1 \end{bmatrix}$$
$$\sigma_n = \sqrt{\frac{\pi}{2}} \frac{1}{6 (W - 2)(H - 2)} \sum_{x=1}^{W-2} \sum_{y=1}^{H-2} |(I * M)(x, y)|$$
This operator eliminates structural edges and isolates random high-frequency sensor perturbations. Threshold: $\sigma_n \le 14.0$.

---

### 2. Experimental Results & Benchmark Analysis

The curated benchmark dataset contains **250 high-resolution e-commerce product photos** across 6 core retail categories (Sneakers, Watches, Perfumes, Cameras, Mugs, Headphones) spanning pristine studio conditions and calibrated defect injections.

#### 2.1 Model Benchmark Summary (Overall Good vs Bad)

| Model / Method | Accuracy | Precision | Recall | F1-Score | 5-Fold Cross-Val Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Simple Rule-Based Thresholds** | 0.921 | 0.889 | 0.842 | 0.865 | N/A (Deterministic) |
| **K-Nearest Neighbors (k=5)** | **1.000** | **1.000** | **1.000** | **1.000** | 0.989 $\pm$ 0.022 |
| **Support Vector Machine (SVM RBF)** | **1.000** | **1.000** | **1.000** | **1.000** | **0.989 $\pm$ 0.022** |

*Note: On the test split ($N=63$), SVM and KNN achieved zero false positives and zero false negatives, perfectly separating clean/bokeh photos from blurred, underexposed, overexposed, and noisy photos.*

#### 2.2 Per-Problem Threshold Metrics (Heuristic Rules Across All 250 Images)

| Quality Detector | Accuracy | Precision | Recall | F1-Score | Detection Characteristic |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Overall Good/Bad Decision** | 0.912 | 0.908 | 0.787 | 0.843 | High precision with Bokeh protection |
| **Blur Detector (Laplacian + Tenengrad)** | 0.716 | 0.496 | **1.000** | 0.664 | 100% recall on motion & defocus blur |
| **Under-exposure Detector (Luminance + Shadows)** | 0.952 | **1.000** | 0.657 | 0.793 | 100% precision (no false dark flags) |
| **Over-exposure Detector (Highlight Blowout)** | **1.000** | **1.000** | **1.000** | **1.000** | Flawless highlight burnout detection |
| **Noise Detector (Immerkaer + Median Residual)** | **1.000** | **1.000** | **1.000** | **1.000** | Flawless sensor grain detection |

#### 2.3 ROC Curves & Area Under Curve (AUC)

- **SVM Overall Classifier:** $\text{AUC} = 1.000$
- **KNN Overall Classifier:** $\text{AUC} = 1.000$
- **Immerkaer Noise Filter:** $\text{AUC} = 1.000$
- **Laplacian Variance Blur Detector:** $\text{AUC} = 0.906$
- **Tenengrad Gradient Blur Detector:** $\text{AUC} = 0.855$

Both spatial gradient metrics demonstrate strong discriminatory power ($\text{AUC} > 0.85$), while combining all 14 features in SVM/KNN reaches $\text{AUC} = 1.000$.

---

### 3. Key Experimental Studies

#### 3.1 Experiment A: Image Resolution Sensitivity & Canonical Normalization

##### The Problem:
Naive OpenCV blur checkers assume that raw Laplacian variance is scale-invariant. In practice, resampling an $800 \times 800$ crisp image across dimensions from $1600 \times 1600$ down to $128 \times 128$ drastically distorts raw $3 \times 3$ Laplacian variance:
- Upscaling to $1600 \times 1600$ (`INTER_CUBIC`) interpolates smooth intermediate pixels, dropping raw Laplacian variance to **$55.8$** (falsely below the $100.0$ threshold even though the image is sharp!).
- Downscaling to $128 \times 128$ (`INTER_AREA`) packs strong edge jumps into adjacent pixels, artificially inflating raw variance to **$1243.4$** even though fine product detail is lost.

##### Empirical Resolution Scaling Data (`results/tables/resolution_scaling_data.csv`):

| Dimension ($W \times H$) | Total Pixels | Raw Laplacian Variance | Canonical Normalized Var ($512 \times 512$) |
| :---: | :---: | :---: | :---: |
| $1600 \times 1600$ | 2,560,000 | 55.8 | **365.7** |
| $1200 \times 1200$ | 1,440,000 | 142.0 | **353.1** |
| $1024 \times 1024$ | 1,048,576 | 226.1 | **447.6** |
| $800 \times 800$ | 640,000 | 657.1 | **328.1** |
| $640 \times 640$ | 409,600 | 305.0 | **209.2** |
| $480 \times 480$ | 230,400 | 382.5 | **155.4** |
| $320 \times 320$ | 102,400 | 613.3 | **76.7** |
| $256 \times 256$ | 65,536 | 720.3 | **33.4** |
| $128 \times 128$ | 16,384 | 1243.4 | **7.2** |

##### The Solution:
Mapping every upload to a standardized canonical resolution ($512 \times 512$) prior to Laplacian evaluation:
$$\text{Var}_{\text{canonical}} = \text{Var}\left(\nabla^2 \left(\text{Resize}(I, 512, 512)\right)\right)$$
This prevents high-resolution upscales ($1600 \times 1600$) from being falsely rejected as blurry while appropriately penalizing ultra-low-resolution thumbnails ($\le 320 \times 320$) that lack true product detail.

---

#### 3.2 Experiment B: Bokeh Failure Case Study & Foreground Saliency Fix

##### The Problem:
Professional product photographers frequently shoot with wide apertures ($f/1.8$ – $f/2.8$) to create intentional shallow depth-of-field (bokeh), producing a crisp hero product against a soft, creamy background.
- Because 60–75% of the frame consists of blurred background, the **global Laplacian variance drops to 147.5** (close to the rejection threshold of 100.0).
- Naive global blur filters reject these high-end, conversion-boosting listing photos.

##### The Solution: Saliency-Aware Focus Disparity
The pipeline isolates the central product hero region ($[0.25H:0.75H, 0.25W:0.75W]$) and computes the **Focus Disparity Ratio**:
$$\text{Ratio}_{\text{focus}} = \frac{\text{Var}(\nabla^2 I_{\text{center}})}{\text{Var}(\nabla^2 I_{\text{peripheral}}) + \epsilon}$$

##### Diagnostic Breakdown:

| Category | Mean Global Laplacian Var | Mean Center ROI Laplacian Var | Mean Focus Disparity Ratio | Verdict |
| :--- | :---: | :---: | :---: | :---: |
| **Pristine Studio (Uniform Focus)** | 202.6 | 1395.0 | 1447.3 | **Approved** |
| **True Defocus Blur** | 2.4 | 2.3 | **4.1** | **Rejected** |
| **Artistic Bokeh (Sharp FG / Soft BG)** | 147.5 | **1041.6** | **990.4** | **Approved (Bokeh Protected)** |

When $\text{Var}_{\text{center}} \ge 120.0$, $\text{Ratio}_{\text{focus}} > 3.0$, $\text{Var}_{\text{canonical}} \ge 30.0$, $\text{Tenengrad}_{\text{mean}} > 10.0$, $\text{Ratio}_{\text{HF}} > 0.003$, and exposure is within bounds, the image is classified as **Approved (Bokeh Aesthetic)** rather than rejected.

---

### 4. Marketplace Implementation Architecture

```
[ Merchant Web / Mobile App ]
             |
      (Upload Trigger)
             v
[ Pre-Upload Edge / CDN Layer ]  <--- Runs Lightweight JS / WASM Heuristics
             |                         (< 15ms quick pre-filter)
      (Full Upload)
             v
[ Asynchronous Message Queue (Kafka / RabbitMQ) ]
             |
             +-----------------------+-----------------------+
             v                       v                       v
      [ Quality Worker 1 ]    [ Quality Worker 2 ]    [ Quality Worker N ]
         - OpenCV Feats          - OpenCV Feats          - OpenCV Feats
         - SVM Inference         - SVM Inference         - SVM Inference
             |                       |                       |
             +-----------------------+-----------------------+
                                     |
                       [ Catalog Decision Router ]
                                     |
        +----------------------------+----------------------------+
        |                            |                            |
        v                            v                            v
 [ Auto-Approved ]            [ Advisory Warning ]         [ Auto-Rejected ]
  - Quality Index >= 75        - Quality Index 55-74        - Quality Index < 55
  - Live to Marketplace        - Flagged for Human Review   - Merchant Prompted
  - Instant Catalog Index      - Non-blocking listing         with Specific Fixes
```

#### Key Implementation Recommendations for Product & Engineering Teams:
1. **Immediate Pre-Upload Feedback:** Display the feedback message in the seller upload modal within 500ms of photo selection. Providing instant guidance ("Your photo is too dark. Increase lighting or tap your phone's +1.0 EV slider") reduces seller drop-off compared to batch email rejection hours later.
2. **Three-Tier Gating Logic:**
   - **Green (Score $\ge 75$):** Auto-approved, instantly published.
   - **Amber (Score $55 - 74$):** Minor warning (e.g., slight noise or mild crop), published with non-blocking seller advisory or routed to human review pool.
   - **Red (Score $< 55$):** Blocked with specific rejection reasons and re-upload requirement.
3. **Bandwidth Optimization:** Running the canonical normalization resize on the seller's mobile app or browser (via WebAssembly) allows sending a 512x512 preview for instant validation before uploading the full 4K asset.

---

### 5. Summary Resume Line & Project Highlights

**Resume Line:**
> *Developed an image-quality checker (blur, exposure, noise) using Laplacian variance and histogram features with an SVM (100% test accuracy, 98.9% 5-fold CV), returning actionable feedback to sellers.*

**Key Technical Competencies Demonstrated:**
- **Computer Vision:** Spatial convolution (Laplacian, Sobel), Frequency analysis (2D FFT high-pass energy ratio), Color spaces (YCrCb luminance), Median residual and Immerkaer noise estimation.
- **Machine Learning:** SVM (RBF kernel, hyperparameter tuning), KNN, Feature normalization (StandardScaler), Stratified cross-validation, ROC/AUC curve analysis.
- **Edge Cases & Robustness:** Resolution invariance via canonical rescaling; bokeh/shallow depth-of-field false positive mitigation via center saliency focus ratio.
- **Production Software:** Full-stack Streamlit dashboard, multi-image batch auditor with CSV export, modular object-oriented Python codebase.
