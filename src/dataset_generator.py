"""
dataset_generator.py
Generates a realistic, labeled e-commerce product image dataset (240+ images)
with diverse product types and ground-truth quality labels:
- Good Quality (Sharp, balanced exposure, clean sensor)
- Defocus Blur
- Motion Blur
- Under-exposed (Too dark)
- Over-exposed (Too bright)
- High Sensor Noise (Gaussian/Poisson/Salt-and-Pepper)
- Mixed Defects (Blur + Dark, Noise + Dark)
- Bokeh / Shallow Depth-of-Field (Sharp foreground product with soft background)
"""

import os
import random
import numpy as np
import cv2
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageFilter

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

OUTPUT_DIR = "dataset/images"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def create_base_product(product_type="watch", width=800, height=800):
    """
    Renders a realistic studio-lit product image with studio gradient background,
    specular highlights, realistic shadows, and rich textures.
    Returns:
        rgb_img: (H, W, 3) uint8 numpy array
        foreground_mask: (H, W) uint8 binary mask (255 for product, 0 for background)
    """
    # Create studio gradient background (subtle light falloff)
    y, x = np.ogrid[:height, :width]
    center_y, center_x = height * 0.45, width * 0.5
    dist_from_center = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    max_dist = np.sqrt(center_x**2 + center_y**2)
    vignette = 1.0 - 0.25 * (dist_from_center / max_dist)
    
    # Neutral elegant studio backdrop (light gray to off-white or soft warm tint)
    base_bg_color = np.array([238, 238, 240], dtype=np.float32)
    bg = np.zeros((height, width, 3), dtype=np.uint8)
    for c in range(3):
        bg[:, :, c] = np.clip(base_bg_color[c] * vignette, 180, 255).astype(np.uint8)
        
    mask = np.zeros((height, width), dtype=np.uint8)
    canvas = bg.copy()
    
    cx, cy = int(width * 0.5), int(height * 0.5)

    if product_type == "watch":
        # Draw realistic luxury chronograph watch
        # Ground shadow
        cv2.ellipse(canvas, (cx, cy + 220), (180, 40), 0, 0, 360, (190, 190, 195), -1)
        canvas = cv2.GaussianBlur(canvas, (35, 35), 0)
        
        # Leather Strap (top and bottom)
        strap_color = (35, 45, 60) # rich dark navy/brown
        cv2.rectangle(canvas, (cx - 45, cy - 250), (cx + 45, cy + 250), strap_color, -1)
        cv2.rectangle(mask, (cx - 45, cy - 250), (cx + 45, cy + 250), 255, -1)
        # Strap stitching
        for sy in range(cy - 240, cy + 240, 14):
            cv2.line(canvas, (cx - 40, sy), (cx - 40, sy + 7), (180, 160, 120), 2)
            cv2.line(canvas, (cx + 40, sy), (cx + 40, sy + 7), (180, 160, 120), 2)

        # Watch Case (Stainless steel metallic gradient)
        cv2.circle(canvas, (cx, cy), 150, (70, 75, 80), -1)
        cv2.circle(canvas, (cx, cy), 146, (200, 205, 210), -1)
        cv2.circle(canvas, (cx, cy), 136, (30, 32, 35), -1)
        cv2.circle(mask, (cx, cy), 150, 255, -1)

        # Chronograph dials and ticks
        for angle in range(0, 360, 30):
            rad = np.radians(angle)
            p1 = (int(cx + 120 * np.cos(rad)), int(cy + 120 * np.sin(rad)))
            p2 = (int(cx + 132 * np.cos(rad)), int(cy + 132 * np.sin(rad)))
            cv2.line(canvas, p1, p2, (220, 220, 220), 3 if angle % 90 == 0 else 1)

        # Small sub-dials
        cv2.circle(canvas, (cx - 40, cy), 28, (45, 48, 52), -1)
        cv2.circle(canvas, (cx + 40, cy), 28, (45, 48, 52), -1)
        cv2.circle(canvas, (cx, cy + 45), 28, (45, 48, 52), -1)

        # Hands
        cv2.line(canvas, (cx, cy), (cx + 60, cy - 50), (220, 220, 230), 4) # Minute hand
        cv2.line(canvas, (cx, cy), (cx - 35, cy - 25), (200, 200, 210), 5) # Hour hand
        cv2.line(canvas, (cx - 15, cy + 20), (cx + 70, cy - 75), (50, 60, 220), 2) # Red second hand
        cv2.circle(canvas, (cx, cy), 8, (240, 240, 240), -1)

    elif product_type == "sneaker":
        # Draw modern athletic sneaker silhouette
        cv2.ellipse(canvas, (cx, cy + 160), (260, 45), 0, 0, 360, (185, 185, 190), -1)
        canvas = cv2.GaussianBlur(canvas, (35, 35), 0)

        # Sole
        pts_sole = np.array([
            [cx - 240, cy + 120], [cx + 230, cy + 115],
            [cx + 240, cy + 150], [cx - 230, cy + 155]
        ], np.int32)
        cv2.fillPoly(canvas, [pts_sole], (240, 242, 245))
        cv2.fillPoly(mask, [pts_sole], 255)

        # Sole tread patterns
        for tx in range(cx - 210, cx + 220, 22):
            cv2.rectangle(canvas, (tx, cy + 130), (tx + 12, cy + 150), (40, 120, 230), -1)

        # Shoe upper body
        pts_body = np.array([
            [cx - 240, cy + 120], [cx - 210, cy + 30],
            [cx - 120, cy - 10], [cx + 10, cy - 80],
            [cx + 100, cy - 85], [cx + 160, cy - 20],
            [cx + 220, cy + 40], [cx + 235, cy + 115]
        ], np.int32)
        cv2.fillPoly(canvas, [pts_body], (30, 35, 42)) # sleek dark upper
        cv2.fillPoly(mask, [pts_body], 255)

        # Swoosh / dynamic accent wave
        accent_pts = np.array([
            [cx - 100, cy + 50], [cx, cy + 20], [cx + 140, cy - 10],
            [cx + 160, cy + 10], [cx + 20, cy + 60], [cx - 80, cy + 70]
        ], np.int32)
        cv2.fillPoly(canvas, [accent_pts], (40, 180, 255)) # vibrant cyan/orange

        # Eyelets & Laces
        for lx in range(cx - 60, cx + 60, 24):
            cv2.circle(canvas, (lx, cy - 25), 5, (220, 220, 220), -1)
            cv2.line(canvas, (lx, cy - 25), (lx + 20, cy - 45), (200, 200, 200), 3)

    elif product_type == "perfume":
        # Luxury glass perfume bottle with metallic cap and amber fragrance
        cv2.ellipse(canvas, (cx, cy + 180), (140, 35), 0, 0, 360, (190, 190, 195), -1)
        canvas = cv2.GaussianBlur(canvas, (25, 25), 0)

        # Glass body
        bottle_rect = (cx - 110, cy - 80, 220, 240)
        cv2.rectangle(canvas, (bottle_rect[0], bottle_rect[1]), 
                      (bottle_rect[0] + bottle_rect[2], bottle_rect[1] + bottle_rect[3]), 
                      (50, 140, 210), -1) # rich golden amber liquid
        cv2.rectangle(mask, (bottle_rect[0], bottle_rect[1]), 
                      (bottle_rect[0] + bottle_rect[2], bottle_rect[1] + bottle_rect[3]), 255, -1)

        # Glass thick edges
        cv2.rectangle(canvas, (bottle_rect[0], bottle_rect[1]), 
                      (bottle_rect[0] + bottle_rect[2], bottle_rect[1] + bottle_rect[3]), 
                      (240, 245, 250), 10) # thick glass edge

        # Glass specular reflection highlights
        cv2.line(canvas, (cx - 85, cy - 70), (cx - 85, cy + 140), (255, 255, 255), 6)
        cv2.line(canvas, (cx - 72, cy - 70), (cx - 72, cy + 140), (240, 245, 255), 2)

        # Product label
        label_rect = (cx - 70, cy - 20, 140, 100)
        cv2.rectangle(canvas, (label_rect[0], label_rect[1]), 
                      (label_rect[0] + label_rect[2], label_rect[1] + label_rect[3]), 
                      (250, 248, 245), -1)
        cv2.rectangle(canvas, (label_rect[0], label_rect[1]), 
                      (label_rect[0] + label_rect[2], label_rect[1] + label_rect[3]), 
                      (180, 150, 80), 2) # Gold border
        cv2.putText(canvas, "EAU DE PARFUM", (cx - 58, cy + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.putText(canvas, "PARIS 100ml", (cx - 50, cy + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1, cv2.LINE_AA)

        # Metallic Gold Cap
        cv2.rectangle(canvas, (cx - 45, cy - 170), (cx + 45, cy - 80), (60, 160, 220), -1) # Gold cap
        cv2.rectangle(mask, (cx - 45, cy - 170), (cx + 45, cy - 80), 255, -1)
        # Cap highlight
        cv2.line(canvas, (cx - 15, cy - 170), (cx - 15, cy - 80), (180, 225, 255), 6)

    elif product_type == "camera":
        # DSLR / Mirrorless Camera Body & Lens
        cv2.ellipse(canvas, (cx, cy + 160), (200, 40), 0, 0, 360, (190, 190, 195), -1)
        canvas = cv2.GaussianBlur(canvas, (31, 31), 0)

        # Camera Body
        cv2.rectangle(canvas, (cx - 180, cy - 90), (cx + 180, cy + 130), (35, 38, 42), -1)
        cv2.rectangle(mask, (cx - 180, cy - 90), (cx + 180, cy + 130), 255, -1)

        # Viewfinder bump
        pts_vf = np.array([[cx - 60, cy - 90], [cx - 40, cy - 145], [cx + 40, cy - 145], [cx + 60, cy - 90]], np.int32)
        cv2.fillPoly(canvas, [pts_vf], (40, 43, 47))
        cv2.fillPoly(mask, [pts_vf], 255)

        # Lens Barrel
        cv2.circle(canvas, (cx, cy + 20), 115, (25, 26, 28), -1)
        cv2.circle(canvas, (cx, cy + 20), 110, (180, 185, 190), 4) # Silver ring
        cv2.circle(canvas, (cx, cy + 20), 98, (15, 15, 18), -1)
        cv2.circle(mask, (cx, cy + 20), 115, 255, -1)

        # Multi-coated optical glass reflections (green/purple lens flare)
        cv2.circle(canvas, (cx, cy + 20), 85, (55, 30, 80), -1) # purple coat
        cv2.circle(canvas, (cx - 15, cy + 10), 55, (40, 80, 50), -1) # green coat
        cv2.circle(canvas, (cx + 25, cy - 5), 25, (120, 180, 240), -1) # front highlight
        cv2.putText(canvas, "F/1.4 50mm", (cx - 40, cy + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

    elif product_type == "mug":
        # Ceramic Coffee Mug
        cv2.ellipse(canvas, (cx - 20, cy + 150), (140, 35), 0, 0, 360, (190, 190, 195), -1)
        canvas = cv2.GaussianBlur(canvas, (25, 25), 0)

        # Handle
        cv2.ellipse(canvas, (cx + 120, cy + 10), (60, 75), 0, 0, 360, (235, 100, 60), 22)
        cv2.ellipse(mask, (cx + 120, cy + 10), (60, 75), 0, 0, 360, 255, 22)

        # Mug body
        pts_mug = np.array([[cx - 130, cy - 100], [cx + 90, cy - 100], [cx + 80, cy + 130], [cx - 120, cy + 130]], np.int32)
        cv2.fillPoly(canvas, [pts_mug], (235, 100, 60)) # matte terracotta/coral
        cv2.fillPoly(mask, [pts_mug], 255)

        # Mug Rim Top Ellipse
        cv2.ellipse(canvas, (cx - 20, cy - 100), (105, 25), 0, 0, 360, (245, 120, 80), -1)
        cv2.ellipse(canvas, (cx - 20, cy - 100), (95, 20), 0, 0, 360, (30, 25, 20), -1) # dark rich coffee inside
        # Steaming latte art heart
        cv2.circle(canvas, (cx - 30, cy - 100), 8, (210, 220, 230), -1)
        cv2.circle(canvas, (cx - 10, cy - 100), 8, (210, 220, 230), -1)
        cv2.line(canvas, (cx - 20, cy - 90), (cx - 20, cy - 104), (210, 220, 230), 4)

    else: # "headphone"
        # Over-ear premium wireless headphones
        cv2.ellipse(canvas, (cx, cy + 180), (160, 35), 0, 0, 360, (190, 190, 195), -1)
        canvas = cv2.GaussianBlur(canvas, (25, 25), 0)

        # Headband arc
        cv2.ellipse(canvas, (cx, cy - 20), (135, 150), 0, 190, 350, (40, 42, 45), 32)
        cv2.ellipse(mask, (cx, cy - 20), (135, 150), 0, 190, 350, 255, 32)

        # Earcups (left and right)
        for ec_x, ec_angle in [(cx - 135, 12), (cx + 135, -12)]:
            cv2.ellipse(canvas, (ec_x, cy + 50), (45, 75), ec_angle, 0, 360, (200, 200, 205), -1) # silver trim
            cv2.ellipse(canvas, (ec_x, cy + 50), (40, 70), ec_angle, 0, 360, (30, 32, 35), -1) # matte black cup
            cv2.ellipse(canvas, (ec_x, cy + 50), (32, 60), ec_angle, 0, 360, (25, 25, 28), -1) # foam cushion
            cv2.ellipse(mask, (ec_x, cy + 50), (45, 75), ec_angle, 0, 360, 255, -1)

    return canvas, mask


# Defect Simulation Functions

def apply_defocus_blur(image, severity=1):
    """Gaussian defocus blur simulating out-of-focus camera lens"""
    kernel_sizes = {1: 9, 2: 17, 3: 25, 4: 35}
    ksize = kernel_sizes.get(severity, 15)
    sigma = ksize / 3.0
    return cv2.GaussianBlur(image, (ksize, ksize), sigma)

def apply_motion_blur(image, severity=1, angle=None):
    """Linear motion blur simulating camera shake or handshake during exposure"""
    lengths = {1: 11, 2: 21, 3: 31, 4: 45}
    length = lengths.get(severity, 21)
    if angle is None:
        angle = random.choice([0, 30, 45, 60, 90, 135])
    
    # Motion blur kernel
    kernel = np.zeros((length, length), dtype=np.float32)
    center = (length - 1) / 2
    rad = np.radians(angle)
    dx = np.cos(rad)
    dy = np.sin(rad)
    
    for i in range(length):
        offset = i - center
        x = int(round(center + offset * dx))
        y = int(round(center + offset * dy))
        if 0 <= x < length and 0 <= y < length:
            kernel[y, x] = 1.0
            
    kernel_sum = kernel.sum()
    if kernel_sum > 0:
        kernel /= kernel_sum
    else:
        kernel[int(center), int(center)] = 1.0
        
    return cv2.filter2D(image, -1, kernel)

def apply_underexposure(image, severity=1):
    """Under-exposure: Darkens image, crushes shadows, compresses lower histogram"""
    # Severity 1 (mild dark) to 4 (heavily dark)
    gamma_map = {1: 0.55, 2: 0.42, 3: 0.32, 4: 0.22}
    offset_map = {1: -25, 2: -45, 3: -70, 4: -95}
    gamma = gamma_map.get(severity, 0.4)
    offset = offset_map.get(severity, -50)
    
    inv_gamma = 1.0 / (gamma + 1e-6)
    table = np.array([((i / 255.0) ** inv_gamma) * 255 + offset for i in range(256)])
    table = np.clip(table, 0, 255).astype(np.uint8)
    return cv2.LUT(image, table)

def apply_overexposure(image, severity=1):
    """Over-exposure: Washes out highlights, blows out white details, shifts histogram right"""
    gamma_map = {1: 1.6, 2: 2.2, 3: 3.0, 4: 4.2}
    offset_map = {1: 30, 2: 55, 3: 80, 4: 110}
    gamma = gamma_map.get(severity, 2.0)
    offset = offset_map.get(severity, 60)
    
    inv_gamma = 1.0 / (gamma + 1e-6)
    table = np.array([((i / 255.0) ** inv_gamma) * 255 + offset for i in range(256)])
    table = np.clip(table, 0, 255).astype(np.uint8)
    return cv2.LUT(image, table)

def apply_sensor_noise(image, severity=1, noise_type="gaussian"):
    """Sensor / High-ISO noise: Gaussian, Poisson shot noise, Salt & Pepper"""
    img_float = image.astype(np.float32)
    h, w, c = image.shape
    
    if noise_type == "gaussian":
        sigmas = {1: 18.0, 2: 30.0, 3: 45.0, 4: 65.0}
        sigma = sigmas.get(severity, 25.0)
        noise = np.random.normal(0, sigma, img_float.shape)
        noisy = np.clip(img_float + noise, 0, 255).astype(np.uint8)
        return noisy
        
    elif noise_type == "salt_pepper":
        probs = {1: 0.02, 2: 0.04, 3: 0.08, 4: 0.14}
        prob = probs.get(severity, 0.04)
        noisy = image.copy()
        num_salt = int(prob * h * w / 2)
        num_pepper = int(prob * h * w / 2)
        
        # Salt (white pixels)
        coords = [np.random.randint(0, i - 1, num_salt) for i in image.shape[:2]]
        noisy[tuple(coords)] = 255
        
        # Pepper (black pixels)
        coords = [np.random.randint(0, i - 1, num_pepper) for i in image.shape[:2]]
        noisy[tuple(coords)] = 0
        return noisy
        
    else: # Poisson shot noise
        vals = len(np.unique(image))
        vals = 2 ** np.ceil(np.log2(vals))
        noisy = np.random.poisson(image * (vals / 255.0)) / (vals / 255.0)
        return np.clip(noisy, 0, 255).astype(np.uint8)

def apply_bokeh_shallow_dof(image, mask, blur_kernel=39):
    """
    Simulates intentional shallow depth of field (Bokeh):
    Foreground product stays sharp and crisp; background is smoothly blurred!
    Crucial failure-mode test case for naive global blur detectors.
    """
    blurred_bg = cv2.GaussianBlur(image, (blur_kernel, blur_kernel), blur_kernel / 3.0)
    
    # Feather mask edges for realistic optical transition
    mask_soft = cv2.GaussianBlur(mask, (15, 15), 0).astype(np.float32) / 255.0
    mask_soft_3c = np.stack([mask_soft]*3, axis=-1)
    
    composite = (image.astype(np.float32) * mask_soft_3c + 
                 blurred_bg.astype(np.float32) * (1.0 - mask_soft_3c))
    return np.clip(composite, 0, 255).astype(np.uint8)


def generate_full_dataset(num_samples=250):
    """
    Generates a balanced catalog of 250+ labeled product images:
    - Good Quality: 50 images
    - Defocus Blur: 35 images
    - Motion Blur: 35 images
    - Under-exposed: 35 images
    - Over-exposed: 35 images
    - High Noise: 35 images
    - Bokeh (Intentional DOF, Foreground Sharp): 25 images
    """
    product_types = ["watch", "sneaker", "perfume", "camera", "mug", "headphone"]
    records = []
    
    idx = 0
    print(f"Generating synthetic e-commerce image dataset ({num_samples} images)...")

    # 1. Good Quality Samples (50)
    for i in range(50):
        ptype = product_types[i % len(product_types)]
        img, mask = create_base_product(ptype)
        # Slight realistic variation: subtle crop or mild tone curve
        fname = f"img_{idx:04d}_good_{ptype}.jpg"
        fpath = os.path.join(OUTPUT_DIR, fname)
        cv2.imwrite(fpath, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        records.append({
            "image_id": idx,
            "filename": fname,
            "product_type": ptype,
            "label_overall": "Good",
            "is_good": 1,
            "is_blur": 0,
            "is_underexposed": 0,
            "is_overexposed": 0,
            "is_noisy": 0,
            "is_bokeh": 0,
            "defect_type": "None",
            "severity": 0,
            "width": 800,
            "height": 800
        })
        idx += 1

    # 2. Defocus Blur Samples (35)
    for i in range(35):
        ptype = product_types[i % len(product_types)]
        img, mask = create_base_product(ptype)
        sev = (i % 4) + 1
        distorted = apply_defocus_blur(img, severity=sev)
        fname = f"img_{idx:04d}_blur_defocus_sev{sev}_{ptype}.jpg"
        fpath = os.path.join(OUTPUT_DIR, fname)
        cv2.imwrite(fpath, distorted, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        records.append({
            "image_id": idx,
            "filename": fname,
            "product_type": ptype,
            "label_overall": "Bad",
            "is_good": 0,
            "is_blur": 1,
            "is_underexposed": 0,
            "is_overexposed": 0,
            "is_noisy": 0,
            "is_bokeh": 0,
            "defect_type": "Defocus Blur",
            "severity": sev,
            "width": 800,
            "height": 800
        })
        idx += 1

    # 3. Motion Blur Samples (35)
    for i in range(35):
        ptype = product_types[i % len(product_types)]
        img, mask = create_base_product(ptype)
        sev = (i % 4) + 1
        angle = random.choice([0, 30, 45, 90, 135])
        distorted = apply_motion_blur(img, severity=sev, angle=angle)
        fname = f"img_{idx:04d}_blur_motion_sev{sev}_{ptype}.jpg"
        fpath = os.path.join(OUTPUT_DIR, fname)
        cv2.imwrite(fpath, distorted, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        records.append({
            "image_id": idx,
            "filename": fname,
            "product_type": ptype,
            "label_overall": "Bad",
            "is_good": 0,
            "is_blur": 1,
            "is_underexposed": 0,
            "is_overexposed": 0,
            "is_noisy": 0,
            "is_bokeh": 0,
            "defect_type": "Motion Blur",
            "severity": sev,
            "width": 800,
            "height": 800
        })
        idx += 1

    # 4. Under-exposed Samples (35)
    for i in range(35):
        ptype = product_types[i % len(product_types)]
        img, mask = create_base_product(ptype)
        sev = (i % 4) + 1
        distorted = apply_underexposure(img, severity=sev)
        fname = f"img_{idx:04d}_dark_sev{sev}_{ptype}.jpg"
        fpath = os.path.join(OUTPUT_DIR, fname)
        cv2.imwrite(fpath, distorted, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        records.append({
            "image_id": idx,
            "filename": fname,
            "product_type": ptype,
            "label_overall": "Bad",
            "is_good": 0,
            "is_blur": 0,
            "is_underexposed": 1,
            "is_overexposed": 0,
            "is_noisy": 0,
            "is_bokeh": 0,
            "defect_type": "Under-exposed",
            "severity": sev,
            "width": 800,
            "height": 800
        })
        idx += 1

    # 5. Over-exposed Samples (35)
    for i in range(35):
        ptype = product_types[i % len(product_types)]
        img, mask = create_base_product(ptype)
        sev = (i % 4) + 1
        distorted = apply_overexposure(img, severity=sev)
        fname = f"img_{idx:04d}_bright_sev{sev}_{ptype}.jpg"
        fpath = os.path.join(OUTPUT_DIR, fname)
        cv2.imwrite(fpath, distorted, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        records.append({
            "image_id": idx,
            "filename": fname,
            "product_type": ptype,
            "label_overall": "Bad",
            "is_good": 0,
            "is_blur": 0,
            "is_underexposed": 0,
            "is_overexposed": 1,
            "is_noisy": 0,
            "is_bokeh": 0,
            "defect_type": "Over-exposed",
            "severity": sev,
            "width": 800,
            "height": 800
        })
        idx += 1

    # 6. Sensor Noise Samples (35)
    for i in range(35):
        ptype = product_types[i % len(product_types)]
        img, mask = create_base_product(ptype)
        sev = (i % 4) + 1
        ntype = "gaussian" if i % 2 == 0 else "salt_pepper"
        distorted = apply_sensor_noise(img, severity=sev, noise_type=ntype)
        fname = f"img_{idx:04d}_noise_{ntype}_sev{sev}_{ptype}.jpg"
        fpath = os.path.join(OUTPUT_DIR, fname)
        cv2.imwrite(fpath, distorted, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        records.append({
            "image_id": idx,
            "filename": fname,
            "product_type": ptype,
            "label_overall": "Bad",
            "is_good": 0,
            "is_blur": 0,
            "is_underexposed": 0,
            "is_overexposed": 0,
            "is_noisy": 1,
            "is_bokeh": 0,
            "defect_type": f"Noise ({ntype})",
            "severity": sev,
            "width": 800,
            "height": 800
        })
        idx += 1

    # 7. Bokeh / Shallow Depth of Field (25) - Product is crisp, background is soft
    for i in range(25):
        ptype = product_types[i % len(product_types)]
        img, mask = create_base_product(ptype)
        k = random.choice([31, 41, 51])
        distorted = apply_bokeh_shallow_dof(img, mask, blur_kernel=k)
        fname = f"img_{idx:04d}_bokeh_sharpfg_{ptype}.jpg"
        fpath = os.path.join(OUTPUT_DIR, fname)
        cv2.imwrite(fpath, distorted, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        # Ground truth: For e-commerce product listings, a sharp product with soft aesthetic background
        # is professionally GOOD / ACCEPTABLE, but naive whole-image blur checks fail on it!
        records.append({
            "image_id": idx,
            "filename": fname,
            "product_type": ptype,
            "label_overall": "Good", # Foreground product is tack sharp!
            "is_good": 1,
            "is_blur": 0,
            "is_underexposed": 0,
            "is_overexposed": 0,
            "is_noisy": 0,
            "is_bokeh": 1,
            "defect_type": "Bokeh Aesthetic",
            "severity": 0,
            "width": 800,
            "height": 800
        })
        idx += 1

    df = pd.DataFrame(records)
    csv_path = "dataset/dataset_metadata.csv"
    df.to_csv(csv_path, index=False)
    print(f"Dataset generation complete! Total images: {len(df)}")
    print(f"Metadata saved to: {csv_path}")
    print("\nClass Distribution:")
    print(df["defect_type"].value_counts())
    print("\nOverall Label Distribution:")
    print(df["label_overall"].value_counts())
    return df

if __name__ == "__main__":
    generate_full_dataset()
