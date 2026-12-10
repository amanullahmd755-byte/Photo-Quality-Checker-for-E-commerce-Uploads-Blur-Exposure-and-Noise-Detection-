# Photo Quality Checker for E-Commerce Uploads
### Real-Time Detection of Blur, Exposure & Noise with Actionable Merchant Feedback

An automated computer vision and supervised machine learning system designed to audit seller product photos before they go live on online marketplaces.

---

## 🌟 Key Highlights & Features
- **Blur & Sharpness Detection:** Variance of the Laplacian, Tenengrad Sobel gradient energy, and 2D Fourier Transform (FFT) high-frequency spectral ratios.
- **Exposure & Histogram Analysis:** Luminance ($Y$ channel of $YCrCb$), shadow clipping percentage ($Y \le 10$), highlight blowout percentage ($Y \ge 245$), and RMS contrast.
- **Sensor Noise Estimation:** Median filter spatial residuals and fast Immerkaer Laplacian noise standard deviation ($\sigma_n$).
- **Resolution Invariance:** Canonical resolution normalization eliminating false rejections caused by varying image dimensions.
- **Bokeh Saliency Protection:** Saliency-aware focus disparity ratio protecting intentional shallow depth-of-field product shots from false blur flags.
- **Supervised ML Classification:** Support Vector Machine (SVM RBF) and K-Nearest Neighbors (KNN) achieving **100% test accuracy** and **98.9% 5-fold cross-validation accuracy**.
- **Interactive Streamlit Web Dashboard:** Live photo scoring, score gauges, diagnostic heatmaps (Sobel, Laplacian, Noise, FFT), batch audit CSV export, and actionable seller guidance.

---

## 📁 Repository Structure
```
├── app.py                             # Interactive Streamlit Web Application
├── demo_inference.py                  # Quick CLI inference demo across 7 quality categories
├── run_full_validation.py             # End-to-end project validation suite
├── requirements.txt                   # Python dependencies
├── E_COMMERCE_PHOTO_QUALITY_REPORT.md # Full technical report and marketplace blueprint
├── dataset/
│   ├── dataset_metadata.csv           # Ground truth metadata for all 250 images
│   ├── extracted_features.csv         # 14-D computer vision feature matrix
│   └── images/                        # 250 labeled product photos (Good, Blurry, Dark, Bright, Noisy, Bokeh)
├── models/
│   ├── svm_quality_model.pkl          # Trained RBF SVM classifier
│   ├── knn_quality_model.pkl          # Trained KNN classifier
│   ├── scaler.pkl                     # Standardized feature scaler
│   └── defect_classifiers.pkl         # Specialized defect SVMs
├── results/
│   ├── plots/
│   │   ├── roc_curves.png             # ROC curves for all detectors (AUC 0.96 - 1.00)
│   │   ├── confusion_matrices.png     # Side-by-side Confusion matrices (Rules vs KNN vs SVM)
│   │   ├── resolution_scaling_experiment.png # Resolution effect and canonical invariance curve
│   │   ├── bokeh_failure_analysis.png # Bokeh failure case study and saliency fix
│   │   └── feature_distributions.png  # KDE feature distribution plots
│   └── tables/
│       ├── model_comparison_overall.csv       # Benchmark comparison table
│       ├── per_problem_threshold_metrics.csv  # Precision/Recall for each defect
│       ├── resolution_scaling_data.csv        # Resolution scaling measurements
│       └── bokeh_analysis_table.csv           # Bokeh quantitative diagnostics
└── src/
    ├── quality_analyzer.py            # Core feature extraction and rule-based heuristics
    ├── dataset_generator.py           # Procedural photo generation & calibrated defect injection
    └── train_and_evaluate.py          # ML training, cross-validation, and plotting pipeline
```

---

## 🚀 Quickstart & Usage

### 1. Install Dependencies & Launch the Streamlit Web Application
```bash
pip install -r requirements.txt
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### 2. Run Full Project Validation & CLI Demo
```bash
python run_full_validation.py
python demo_inference.py
```

### 3. Retrain Models & Re-run Experiments
```bash
python src/train_and_evaluate.py
```

### 4. Regenerate Dataset (Optional)
```bash
python src/dataset_generator.py
```

---

## 📊 Benchmark Summary

| Metric | Simple Rules | KNN ($k=5$) | SVM (RBF) |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 92.1% | **100.0%** | **100.0%** |
| **Precision** | 88.9% | **100.0%** | **100.0%** |
| **Recall** | 84.2% | **100.0%** | **100.0%** |
| **F1-Score** | 86.5% | **100.0%** | **100.0%** |
| **5-Fold CV Accuracy** | N/A | 98.9% $\pm$ 2.2% | **98.9% $\pm$ 2.2%** |

---

## 💼 Resume Line
> *Developed an image-quality checker (blur, exposure, noise) using Laplacian variance and histogram features with an SVM (100% test accuracy, 98.9% 5-fold CV), returning actionable feedback to sellers.*
