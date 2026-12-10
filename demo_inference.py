"""
Final end-to-end demo inference across all 7 canonical test cases.
Run as: python demo_inference.py
"""
import sys, cv2, joblib, numpy as np
sys.path.insert(0, '.')
from src.quality_analyzer import extract_all_features, evaluate_quality_rules, feature_dict_to_vector

scaler = joblib.load('models/scaler.pkl')
svm    = joblib.load('models/svm_quality_model.pkl')
knn    = joblib.load('models/knn_quality_model.pkl')

CASES = [
    ('1. Good (Sharp Studio)',       'dataset/images/img_0000_good_watch.jpg'),
    ('2. Defocus Blur',              'dataset/images/img_0051_blur_defocus_sev2_sneaker.jpg'),
    ('3. Motion Blur',               'dataset/images/img_0086_blur_motion_sev2_sneaker.jpg'),
    ('4. Under-exposed (Dark)',       'dataset/images/img_0122_dark_sev3_perfume.jpg'),
    ('5. Over-exposed (Bright)',      'dataset/images/img_0156_bright_sev2_sneaker.jpg'),
    ('6. High Noise (Grainy)',        'dataset/images/img_0193_noise_salt_pepper_sev4_camera.jpg'),
    ('7. Bokeh (Sharp FG / Soft BG)','dataset/images/img_0225_bokeh_sharpfg_watch.jpg'),
]

print()
print("=" * 80)
print("  PHOTO QUALITY CHECKER — LIVE INFERENCE DEMO")
print("  E-Commerce Photo Screening: Blur, Exposure & Noise Detection")
print("=" * 80)

STATUS_ICON = {"Approved": "✅", "Warning": "⚠️ ", "Rejected": "❌"}

for name, fp in CASES:
    img = cv2.imread(fp)
    if img is None:
        print(f"\n  {name}: File not found ({fp})")
        continue

    feats  = extract_all_features(img)
    result = evaluate_quality_rules(feats)
    vec    = feature_dict_to_vector(feats).reshape(1, -1)
    vec_s  = scaler.transform(vec)

    svm_label = 'Good' if svm.predict(vec_s)[0] == 1 else 'Bad'
    knn_label = 'Good' if knn.predict(vec_s)[0] == 1 else 'Bad'
    svm_conf  = max(svm.predict_proba(vec_s)[0]) * 100
    knn_conf  = max(knn.predict_proba(vec_s)[0]) * 100
    scores    = result['quality_scores']
    icon      = STATUS_ICON.get(result['status'], '?')

    print(f"\n  {icon}  {name}")
    print(f"      Verdict       : {result['status']:10}  |  Overall Score: {scores['overall_index']}/100")
    print(f"      Sharpness     : {scores['sharpness_score']:.1f}/100   "
          f"Lap Var: {feats['laplacian_var_canonical']:.1f}  "
          f"Tenengrad: {feats['tenengrad_mean']:.1f}")
    print(f"      Exposure      : {scores['exposure_score']:.1f}/100   "
          f"Brightness: {feats['mean_brightness']:.1f}/255  "
          f"Shadow: {feats['shadow_clip_pct']:.1f}%  Highlight: {feats['highlight_clip_pct']:.1f}%")
    print(f"      Noise         : {scores['noise_score']:.1f}/100   "
          f"Immerkaer σ: {feats['noise_immerkaer_sigma']:.2f}  "
          f"Median Res: {feats['noise_median_residual_mean']:.2f}")
    print(f"      SVM Predict   : {svm_label} ({svm_conf:.1f}%)  |  KNN: {knn_label} ({knn_conf:.1f}%)")
    if result['is_bokeh']:
        print(f"      Bokeh Flag    : ✨ Protected — foreground product is tack-sharp!")
    if result['defects']:
        print(f"      Defects Found : {', '.join(result['defects'])}")
    if result['tips']:
        print(f"      Seller Tip    : {result['tips'][0][:90]}...")

print()
print("=" * 80)
print("  STREAMLIT DASHBOARD: http://localhost:8501")
print("  All models, plots, and tables are saved and ready for submission.")
print("=" * 80)
print()
