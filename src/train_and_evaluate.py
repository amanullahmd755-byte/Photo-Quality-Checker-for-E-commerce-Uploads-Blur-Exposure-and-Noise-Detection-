"""
train_and_evaluate.py
Trains supervised ML models (SVM, KNN), benchmarks them against rule-based thresholds,
runs experiments on resolution effects, ROC curves, and Bokeh failure analysis,
and generates all evaluation plots and comparison tables.
"""

import os
import joblib
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score,
    roc_curve, auc, confusion_matrix, classification_report
)

from quality_analyzer import (
    extract_all_features, evaluate_quality_rules,
    FEATURE_COLUMNS, DEFAULT_THRESHOLDS
)

# Setup aesthetics
sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams.update({"font.size": 11, "figure.autolayout": True})

IMAGES_DIR = "dataset/images"
METADATA_PATH = "dataset/dataset_metadata.csv"
FEATURES_CSV = "dataset/extracted_features.csv"
PLOTS_DIR = "results/plots"
TABLES_DIR = "results/tables"
MODELS_DIR = "models"

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def extract_features_dataset():
    """Extracts features for all images in metadata and merges them."""
    print("Reading metadata from:", METADATA_PATH)
    meta_df = pd.read_csv(METADATA_PATH)
    
    feature_rows = []
    print(f"Extracting CV features for {len(meta_df)} images...")
    for idx, row in meta_df.iterrows():
        fpath = os.path.join(IMAGES_DIR, row["filename"])
        img = cv2.imread(fpath)
        if img is None:
            print(f"Warning: Failed to load {fpath}")
            continue
        feats = extract_all_features(img)
        feats["filename"] = row["filename"]
        feature_rows.append(feats)
        
    feat_df = pd.DataFrame(feature_rows)
    merged_df = pd.merge(meta_df, feat_df, on="filename")
    merged_df.to_csv(FEATURES_CSV, index=False)
    print(f"Features successfully saved to {FEATURES_CSV}")
    return merged_df


def evaluate_threshold_heuristics(df):
    """
    Evaluates the simple threshold / heuristic rule-based detector on all samples.
    """
    y_true_overall = df["is_good"].values
    y_true_blur = df["is_blur"].values
    y_true_dark = df["is_underexposed"].values
    y_true_bright = df["is_overexposed"].values
    y_true_noise = df["is_noisy"].values

    preds_overall = []
    preds_blur = []
    preds_dark = []
    preds_bright = []
    preds_noise = []

    for _, row in df.iterrows():
        eval_res = evaluate_quality_rules(row.to_dict())
        # Overall: 1 = Good, 0 = Bad
        preds_overall.append(1 if eval_res["overall_label"] == "Good" else 0)
        preds_blur.append(1 if eval_res["is_blurry"] else 0)
        preds_dark.append(1 if eval_res["is_underexposed"] else 0)
        preds_bright.append(1 if eval_res["is_overexposed"] else 0)
        preds_noise.append(1 if eval_res["is_noisy"] else 0)

    results = {
        "Overall Good/Bad": {
            "Accuracy": accuracy_score(y_true_overall, preds_overall),
            "Precision": precision_score(y_true_overall, preds_overall, zero_division=0),
            "Recall": recall_score(y_true_overall, preds_overall, zero_division=0),
            "F1": f1_score(y_true_overall, preds_overall, zero_division=0)
        },
        "Blur Detector": {
            "Accuracy": accuracy_score(y_true_blur, preds_blur),
            "Precision": precision_score(y_true_blur, preds_blur, zero_division=0),
            "Recall": recall_score(y_true_blur, preds_blur, zero_division=0),
            "F1": f1_score(y_true_blur, preds_blur, zero_division=0)
        },
        "Under-exposure Detector": {
            "Accuracy": accuracy_score(y_true_dark, preds_dark),
            "Precision": precision_score(y_true_dark, preds_dark, zero_division=0),
            "Recall": recall_score(y_true_dark, preds_dark, zero_division=0),
            "F1": f1_score(y_true_dark, preds_dark, zero_division=0)
        },
        "Over-exposure Detector": {
            "Accuracy": accuracy_score(y_true_bright, preds_bright),
            "Precision": precision_score(y_true_bright, preds_bright, zero_division=0),
            "Recall": recall_score(y_true_bright, preds_bright, zero_division=0),
            "F1": f1_score(y_true_bright, preds_bright, zero_division=0)
        },
        "Noise Detector": {
            "Accuracy": accuracy_score(y_true_noise, preds_noise),
            "Precision": precision_score(y_true_noise, preds_noise, zero_division=0),
            "Recall": recall_score(y_true_noise, preds_noise, zero_division=0),
            "F1": f1_score(y_true_noise, preds_noise, zero_division=0)
        }
    }
    return results, preds_overall


def train_and_benchmark_models(df):
    """
    Trains SVM and KNN models, performs cross-validation, and compares with simple thresholding.
    """
    X = df[FEATURE_COLUMNS].values
    y = df["is_good"].values # 1 = Good, 0 = Bad

    # Stratified Train/Test Split (75% Train, 25% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 1. Support Vector Machine (RBF kernel with probability calibration)
    svm_clf = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42)
    svm_clf.fit(X_train_scaled, y_train)
    svm_cv_scores = cross_val_score(svm_clf, X_train_scaled, y_train, cv=5, scoring="accuracy")
    y_pred_svm = svm_clf.predict(X_test_scaled)
    y_prob_svm = svm_clf.predict_proba(X_test_scaled)[:, 1]

    # 2. K-Nearest Neighbors Classifier
    knn_clf = KNeighborsClassifier(n_neighbors=5, weights="distance")
    knn_clf.fit(X_train_scaled, y_train)
    knn_cv_scores = cross_val_score(knn_clf, X_train_scaled, y_train, cv=5, scoring="accuracy")
    y_pred_knn = knn_clf.predict(X_test_scaled)
    y_prob_knn = knn_clf.predict_proba(X_test_scaled)[:, 1]

    # 3. Simple Threshold on Test Set
    preds_thresh_test = []
    for x_row in X_test:
        fdict = dict(zip(FEATURE_COLUMNS, x_row))
        eval_res = evaluate_quality_rules(fdict)
        preds_thresh_test.append(1 if eval_res["overall_label"] == "Good" else 0)
    preds_thresh_test = np.array(preds_thresh_test)

    # Compile Benchmark Metrics Table
    models_summary = [
        {
            "Model / Method": "Simple Rule-Based Thresholds",
            "Accuracy": accuracy_score(y_test, preds_thresh_test),
            "Precision": precision_score(y_test, preds_thresh_test, zero_division=0),
            "Recall": recall_score(y_test, preds_thresh_test, zero_division=0),
            "F1-Score": f1_score(y_test, preds_thresh_test, zero_division=0),
            "CV 5-Fold Mean Acc": "N/A (Heuristic)"
        },
        {
            "Model / Method": "K-Nearest Neighbors (KNN, k=5)",
            "Accuracy": accuracy_score(y_test, y_pred_knn),
            "Precision": precision_score(y_test, y_pred_knn, zero_division=0),
            "Recall": recall_score(y_test, y_pred_knn, zero_division=0),
            "F1-Score": f1_score(y_test, y_pred_knn, zero_division=0),
            "CV 5-Fold Mean Acc": f"{knn_cv_scores.mean():.3f} +/- {knn_cv_scores.std():.3f}"
        },
        {
            "Model / Method": "Support Vector Machine (SVM RBF)",
            "Accuracy": accuracy_score(y_test, y_pred_svm),
            "Precision": precision_score(y_test, y_pred_svm, zero_division=0),
            "Recall": recall_score(y_test, y_pred_svm, zero_division=0),
            "F1-Score": f1_score(y_test, y_pred_svm, zero_division=0),
            "CV 5-Fold Mean Acc": f"{svm_cv_scores.mean():.3f} +/- {svm_cv_scores.std():.3f}"
        }
    ]
    summary_df = pd.DataFrame(models_summary)
    summary_df.to_csv(os.path.join(TABLES_DIR, "model_comparison_overall.csv"), index=False)
    print("\n--- Model Benchmark Summary (Overall Good vs Bad) ---")
    print(summary_df.to_string(index=False))

    # Also train dedicated SVMs for individual defect diagnosis
    defect_models = {}
    for defect_col in ["is_blur", "is_underexposed", "is_overexposed", "is_noisy"]:
        y_def = df[defect_col].values
        X_tr_d, X_te_d, y_tr_d, y_te_d = train_test_split(X, y_def, test_size=0.25, random_state=42, stratify=y_def)
        clf = SVC(kernel="rbf", C=5.0, probability=True, random_state=42)
        clf.fit(scaler.transform(X_tr_d), y_tr_d)
        defect_models[defect_col] = clf

    # Save Models and Scaler
    joblib.dump(svm_clf, os.path.join(MODELS_DIR, "svm_quality_model.pkl"))
    joblib.dump(knn_clf, os.path.join(MODELS_DIR, "knn_quality_model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(defect_models, os.path.join(MODELS_DIR, "defect_classifiers.pkl"))
    print("Serialized models and scaler to:", MODELS_DIR)

    return {
        "svm": svm_clf,
        "knn": knn_clf,
        "scaler": scaler,
        "X_test": X_test_scaled,
        "y_test": y_test,
        "y_pred_svm": y_pred_svm,
        "y_prob_svm": y_prob_svm,
        "y_pred_knn": y_pred_knn,
        "y_prob_knn": y_prob_knn,
        "preds_thresh_test": preds_thresh_test
    }


def generate_roc_curves_plot(df, eval_data):
    """
    Plots ROC curves for:
    1. Overall SVM Classifier
    2. Raw Laplacian Variance Blur Detector
    3. Tenengrad Gradient Blur Detector
    4. Fast Noise Estimator
    5. Mean Luminance Under-exposure Detector
    """
    plt.figure(figsize=(10, 8), dpi=300)

    # 1. SVM Overall ROC
    fpr_svm, tpr_svm, _ = roc_curve(eval_data["y_test"], eval_data["y_prob_svm"])
    auc_svm = auc(fpr_svm, tpr_svm)
    plt.plot(fpr_svm, tpr_svm, label=f"SVM Overall Classifier (AUC = {auc_svm:.3f})", color="#1f77b4", lw=2.5)

    # 2. KNN Overall ROC
    fpr_knn, tpr_knn, _ = roc_curve(eval_data["y_test"], eval_data["y_prob_knn"])
    auc_knn = auc(fpr_knn, tpr_knn)
    plt.plot(fpr_knn, tpr_knn, label=f"KNN Overall Classifier (AUC = {auc_knn:.3f})", color="#2ca02c", lw=2.2, linestyle="--")

    # 3. Laplacian Variance Blur ROC
    # Blurry images have low variance, so invert score for ROC (higher = more blurry)
    blur_scores = -df["laplacian_var_canonical"].values
    fpr_blur, tpr_blur, _ = roc_curve(df["is_blur"].values, blur_scores)
    auc_blur = auc(fpr_blur, tpr_blur)
    plt.plot(fpr_blur, tpr_blur, label=f"Laplacian Variance (Blur AUC = {auc_blur:.3f})", color="#d62728", lw=2.2)

    # 4. Tenengrad Gradient Energy Blur ROC
    tenengrad_scores = -df["tenengrad_energy"].values
    fpr_ten, tpr_ten, _ = roc_curve(df["is_blur"].values, tenengrad_scores)
    auc_ten = auc(fpr_ten, tpr_ten)
    plt.plot(fpr_ten, tpr_ten, label=f"Tenengrad Gradient (Blur AUC = {auc_ten:.3f})", color="#ff7f0e", lw=2.0, linestyle="-.")

    # 5. Immerkaer Noise ROC
    noise_scores = df["noise_immerkaer_sigma"].values
    fpr_noise, tpr_noise, _ = roc_curve(df["is_noisy"].values, noise_scores)
    auc_noise = auc(fpr_noise, tpr_noise)
    plt.plot(fpr_noise, tpr_noise, label=f"Immerkaer Noise Filter (Noise AUC = {auc_noise:.3f})", color="#9467bd", lw=2.0)

    # Diagonal random baseline
    plt.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Random Guess (AUC = 0.500)")

    plt.xlim([-0.02, 1.02])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=13)
    plt.ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=13)
    plt.title("ROC Curves: Quality Problem Detectors & ML Classifiers", fontsize=15, pad=12, fontweight="bold")
    plt.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=10.5)
    plt.grid(True, linestyle=":", alpha=0.6)
    
    out_path = os.path.join(PLOTS_DIR, "roc_curves.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print("Saved ROC Curves Plot to:", out_path)


def generate_confusion_matrices_plot(eval_data):
    """
    Plots side-by-side confusion matrices for Rule-Based Thresholds, KNN, and SVM on Test Set.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=300)
    labels = ["Bad", "Good"]

    cm_thresh = confusion_matrix(eval_data["y_test"], eval_data["preds_thresh_test"])
    cm_knn = confusion_matrix(eval_data["y_test"], eval_data["y_pred_knn"])
    cm_svm = confusion_matrix(eval_data["y_test"], eval_data["y_pred_svm"])

    cms = [
        ("Rule-Based Thresholds", cm_thresh, axes[0], "Blues"),
        ("K-Nearest Neighbors (k=5)", cm_knn, axes[1], "Greens"),
        ("Support Vector Machine (RBF)", cm_svm, axes[2], "Oranges")
    ]

    for title, cm, ax, cmap in cms:
        sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, cbar=False, ax=ax,
                    xticklabels=labels, yticklabels=labels, annot_kws={"size": 14, "weight": "bold"})
        ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("True Label", fontsize=11)

    fig.suptitle("Confusion Matrix Comparison on Test Dataset (N=63)", fontsize=16, fontweight="bold", y=1.02)
    out_path = os.path.join(PLOTS_DIR, "confusion_matrices.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print("Saved Confusion Matrices Plot to:", out_path)


def run_resolution_scaling_experiment():
    """
    EXPERIMENT: Effect of image resolution on Laplacian variance and how to normalize for it.
    Tests a crisp, high-resolution product image downscaled across resolutions:
    [2048, 1600, 1200, 1024, 800, 600, 400, 256, 128].
    Compares Raw Laplacian Variance vs Normalized Laplacian Variance.
    """
    print("\nRunning Resolution Scaling Experiment...")
    # Load a sharp good image
    meta_df = pd.read_csv(METADATA_PATH)
    meta_df["defect_type"] = meta_df["defect_type"].fillna("None")
    good_img_name = meta_df[meta_df["defect_type"] == "None"]["filename"].iloc[0]
    img_bgr = cv2.imread(os.path.join(IMAGES_DIR, good_img_name))
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    resolutions = [1600, 1200, 1024, 800, 640, 480, 320, 256, 128]
    raw_vars = []
    canonical_vars = []
    area_normalized_vars = []

    base_area = 512.0 * 512.0

    for res in resolutions:
        resized = cv2.resize(gray, (res, res), interpolation=cv2.INTER_AREA if res < gray.shape[0] else cv2.INTER_CUBIC)
        # Raw Laplacian Variance
        raw_lap = cv2.Laplacian(resized, cv2.CV_64F)
        raw_var = float(raw_lap.var())
        raw_vars.append(raw_var)

        # 1. Canonical Resize Normalization (Resize to 512x512 first)
        canon = cv2.resize(resized, (512, 512), interpolation=cv2.INTER_AREA if res > 512 else cv2.INTER_LINEAR)
        canon_var = float(cv2.Laplacian(canon, cv2.CV_64F).var())
        canonical_vars.append(canon_var)

        # 2. Mathematical Scaling Factor Normalization: Var / (Res / 512)^2
        scale_factor = (res / 512.0) ** 2
        area_norm_var = raw_var / (scale_factor + 1e-4)
        area_normalized_vars.append(area_norm_var)

    res_df = pd.DataFrame({
        "Resolution": resolutions,
        "Total_Pixels": [r * r for r in resolutions],
        "Raw_Laplacian_Var": raw_vars,
        "Canonical_Normalized_Var": canonical_vars,
        "Area_Normalized_Var": area_normalized_vars
    })
    res_df.to_csv(os.path.join(TABLES_DIR, "resolution_scaling_data.csv"), index=False)

    # Plot the scaling curves
    fig, ax1 = plt.subplots(figsize=(9, 6), dpi=300)

    color = "#d62728"
    ax1.set_xlabel("Image Dimension (Pixels, Square Aspect)", fontsize=12)
    ax1.set_ylabel("Raw Laplacian Variance (Unnormalized)", color=color, fontsize=12)
    p1 = ax1.plot(resolutions, raw_vars, color=color, marker="o", lw=2.5, label="Raw Laplacian Variance (Drops steeply)")
    ax1.tick_params(axis="y", labelcolor=color)

    ax2 = ax1.twinx()
    color2 = "#1f77b4"
    ax2.set_ylabel("Normalized Blur Score (Canonical 512x512)", color=color2, fontsize=12)
    p2 = ax2.plot(resolutions, canonical_vars, color=color2, marker="s", lw=2.5, linestyle="--", label="Resolution-Normalized (Stable Invariance)")
    ax2.tick_params(axis="y", labelcolor=color2)

    # Threshold line
    ax2.axhline(DEFAULT_THRESHOLDS["blur_laplacian_var_min"], color="green", linestyle=":", lw=2, label="Acceptance Threshold (100.0)")

    # Combine legends
    lines = p1 + p2 + [plt.Line2D([0], [0], color="green", linestyle=":", lw=2)]
    labels = ["Raw Laplacian Variance (Flawed with resolution)", "Canonical Normalized Score (Stable)", "Threshold Line"]
    ax1.legend(lines, labels, loc="center right", frameon=True, facecolor="white")

    plt.title("Effect of Image Resolution on Blur Score & Normalization", fontsize=14, fontweight="bold", pad=12)
    out_path = os.path.join(PLOTS_DIR, "resolution_scaling_experiment.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print("Saved Resolution Scaling Plot to:", out_path)
    return res_df


def run_bokeh_failure_case_study(df):
    """
    CASE STUDY: Failure mode of global blur detection on Bokeh / Shallow Depth-of-Field images.
    Demonstrates:
    - Why global Laplacian variance flags crisp products with soft backgrounds as 'BLURRY'.
    - How central ROI saliency extraction solves the false rejection problem.
    """
    print("\nRunning Bokeh / Shallow Depth-of-Field Failure Analysis...")
    good_normal = df[df["defect_type"] == "None"]
    bokeh_df = df[df["defect_type"] == "Bokeh Aesthetic"]
    blurred_df = df[df["defect_type"].str.contains("Blur")]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    # Plot 1: Global Laplacian Variance distribution
    sns.boxplot(
        data=df[df["defect_type"].isin(["None", "Bokeh Aesthetic", "Defocus Blur", "Motion Blur"])],
        x="defect_type", y="laplacian_var_canonical", ax=axes[0], palette="Set2"
    )
    axes[0].axhline(DEFAULT_THRESHOLDS["blur_laplacian_var_min"], color="red", linestyle="--", lw=1.8, label="Rejection Threshold (100)")
    axes[0].set_title("1. Naive Global Laplacian Variance\n(Bokeh falsely falls near Blurry)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Image Category", fontsize=11)
    axes[0].set_ylabel("Global Laplacian Variance", fontsize=11)
    axes[0].legend(loc="upper right")

    # Plot 2: Center ROI vs Background Focus Disparity Ratio
    sns.boxplot(
        data=df[df["defect_type"].isin(["None", "Bokeh Aesthetic", "Defocus Blur", "Motion Blur"])],
        x="defect_type", y="roi_focus_ratio", ax=axes[1], palette="Set2"
    )
    axes[1].axhline(1.8, color="green", linestyle="--", lw=1.8, label="Bokeh Saliency Threshold (1.8)")
    axes[1].set_title("2. Center ROI vs Background Focus Ratio\n(Distinguishes Bokeh from True Blur)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Image Category", fontsize=11)
    axes[1].set_ylabel("ROI Focus Disparity Ratio (Center / BG)", fontsize=11)
    axes[1].legend(loc="upper right")

    fig.suptitle("Failure Case Analysis: Intentional Soft Background (Bokeh) vs True Blur", fontsize=15, fontweight="bold", y=1.02)
    out_path = os.path.join(PLOTS_DIR, "bokeh_failure_analysis.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print("Saved Bokeh Failure Analysis Plot to:", out_path)

    # Quantitative summary
    bokeh_summary = {
        "Category": ["Pristine Studio (None)", "Defocus Blur", "Bokeh (Artistic DOF)"],
        "Mean_Global_Laplacian_Var": [
            good_normal["laplacian_var_canonical"].mean(),
            df[df["defect_type"] == "Defocus Blur"]["laplacian_var_canonical"].mean(),
            bokeh_df["laplacian_var_canonical"].mean()
        ],
        "Mean_Center_ROI_Laplacian_Var": [
            good_normal["roi_center_laplacian_var"].mean(),
            df[df["defect_type"] == "Defocus Blur"]["roi_center_laplacian_var"].mean(),
            bokeh_df["roi_center_laplacian_var"].mean()
        ],
        "Mean_ROI_Focus_Ratio": [
            good_normal["roi_focus_ratio"].mean(),
            df[df["defect_type"] == "Defocus Blur"]["roi_focus_ratio"].mean(),
            bokeh_df["roi_focus_ratio"].mean()
        ]
    }
    b_df = pd.DataFrame(bokeh_summary)
    b_df.to_csv(os.path.join(TABLES_DIR, "bokeh_analysis_table.csv"), index=False)
    print("\nBokeh Quantitative Diagnostics:")
    print(b_df.to_string(index=False))


def generate_feature_distributions_plot(df):
    """
    Plots the key feature distributions separating Good quality photos from Defective ones.
    """
    features_to_plot = [
        ("laplacian_var_canonical", "Laplacian Variance (Sharpness)"),
        ("mean_brightness", "Mean Brightness (Exposure)"),
        ("noise_immerkaer_sigma", "Immerkaer Noise Sigma"),
        ("shadow_clip_pct", "Shadow Clipping %")
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=300)
    axes = axes.flatten()

    for idx, (col, title) in enumerate(features_to_plot):
        sns.kdeplot(data=df, x=col, hue="label_overall", common_norm=False, fill=True, alpha=0.35, ax=axes[idx], palette={"Good": "#2ca02c", "Bad": "#d62728"})
        axes[idx].set_title(title, fontsize=12, fontweight="bold")
        axes[idx].set_xlabel("Feature Value", fontsize=10)
        axes[idx].set_ylabel("Density", fontsize=10)

    fig.suptitle("Feature Distributions: Good vs Defective E-Commerce Photos", fontsize=15, fontweight="bold", y=1.02)
    out_path = os.path.join(PLOTS_DIR, "feature_distributions.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print("Saved Feature Distributions Plot to:", out_path)


def main():
    print("=== PHOTO QUALITY CHECKER: TRAINING, BENCHMARKING & EXPERIMENTS ===")
    
    # 1. Feature Extraction
    if not os.path.exists(FEATURES_CSV):
        df = extract_features_dataset()
    else:
        print("Loading existing features from:", FEATURES_CSV)
        df = pd.read_csv(FEATURES_CSV)
    df["defect_type"] = df["defect_type"].fillna("None")

    # 2. Rule-Based Heuristic Evaluation
    thresh_results, preds_thresh = evaluate_threshold_heuristics(df)
    thresh_table = pd.DataFrame(thresh_results).T
    thresh_table.to_csv(os.path.join(TABLES_DIR, "per_problem_threshold_metrics.csv"))
    print("\n--- Rule-Based Threshold Metrics Across Problem Types ---")
    print(thresh_table.round(3).to_string())

    # 3. Supervised ML Training (SVM & KNN) & Benchmarking
    eval_data = train_and_benchmark_models(df)

    # 4. Generate ROC Curves
    generate_roc_curves_plot(df, eval_data)

    # 5. Confusion Matrices Plot
    generate_confusion_matrices_plot(eval_data)

    # 6. Resolution Scaling Experiment
    run_resolution_scaling_experiment()

    # 7. Bokeh Failure Case Analysis
    run_bokeh_failure_case_study(df)

    # 8. Feature Distributions Plot
    generate_feature_distributions_plot(df)

    print("\nAll training, experiments, plots, and tables successfully completed!")


if __name__ == "__main__":
    main()
