import os
import cv2
import json
import queue
import threading
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import skew, kurtosis
from skimage.feature import graycomatrix, graycoprops
from ultralytics import SAM

# =========================================================
# PATH & CALIBRATION CONFIGURATION
# =========================================================
INPUT_DIR = r"D:\Research\preprocessing code\Sam\Feature_extract_SAM3\ALL\T9"
OUTPUT_DIR = r"D:\Research\preprocessing code\Sam\Feature_extract_SAM3\Extract\T9"
JSON_PATH = r"D:\Research\preprocessing code\Sam\Feature_extract_SAM3\Extract\T9\clicked_points.json"

# Microscope Calibration (Microns per pixel)
TRUE_MICRON_PER_PIXEL = 1.18  # Calculated based on 100um scale bar width in pixels

# Feature Extraction Filtering Thresholds
MIN_PARTICLE_AREA_PX = 15
MAX_PARTICLE_AREA_RATIO = 0.85
CROP_PADDING_PX = 10  # Margin around cropped objects

# GLCM Texture Parameters
GLCM_DISTANCES = [1, 3, 5]
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

# GUI Marker Color Palette for Different Objects
COLOR_PALETTE = [
    (0, 255, 0),    # Bright Green
    (0, 255, 255),  # Yellow
    (255, 0, 255),  # Magenta
    (255, 255, 0),  # Cyan
    (0, 165, 255),  # Orange
    (255, 0, 128)   # Purple
]

WIN_NAME = "SAM Interactive Labeling & Feature Extractor"
processing_queue = queue.Queue()

# Standard Feature Keys Schema
DEFAULT_FEATURE_KEYS = [
    "Filename", "Relative_Path", "Object_Index", "Calibration_um_per_px", "Status",
    "Length_px", "Width_px", "Length_um", "Width_um", "Aspect_Ratio",
    "Circularity", "Solidity", "Convexity", "Extent", "Roundness",
    "Equivalent_Diameter_px", "Equivalent_Diameter_um",
    "Area_px", "Area_um2", "Perimeter_px", "Perimeter_um",
    "Roughness_Ra", "Roughness_Rq", "Roughness_HAR", "Roughness_gamma2",
    "Intensity_Mean", "Intensity_Std",
    "GLCM_Contrast", "GLCM_Dissimilarity", "GLCM_Homogeneity", "GLCM_Energy", "GLCM_Correlation",
    "Fractal_Dimension",
    "Hu_Moment_1", "Hu_Moment_2", "Hu_Moment_3", "Hu_Moment_4", "Hu_Moment_5", "Hu_Moment_6", "Hu_Moment_7"
]

# =========================================================
# ADVANCED METRIC EXTRACTION HELPER FUNCTIONS
# =========================================================
def morphology_clean(binary_mask):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=1)
    return closed

def fill_holes(binary_mask):
    contours, hierarchy = cv2.findContours(binary_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    filled_mask = binary_mask.copy()
    if hierarchy is not None:
        for i, contour in enumerate(contours):
            if hierarchy[0][i][3] != -1:  # Hole contour
                cv2.drawContours(filled_mask, [contour], 0, 255, -1)
    return filled_mask

def get_external_contours(binary_mask):
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours

def get_length_width_from_contour(contour):
    rect = cv2.minAreaRect(contour)
    (x, y), (w, h), angle = rect
    length_px = max(w, h)
    width_px = min(w, h)
    
    if length_px == 0 or width_px == 0:
        return None
        
    return {
        "Length_px": length_px,
        "Width_px": width_px,
        "Length_um": length_px * TRUE_MICRON_PER_PIXEL,
        "Width_um": width_px * TRUE_MICRON_PER_PIXEL,
        "Aspect_Ratio": length_px / width_px
    }

def calculate_shape_features(contour, area_px, perimeter_px, length_px, width_px):
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    hull_perimeter = cv2.arcLength(hull, True)
    
    circularity = 4 * np.pi * (area_px / (perimeter_px ** 2)) if perimeter_px > 0 else 0
    solidity = area_px / hull_area if hull_area > 0 else 0
    convexity = hull_perimeter / perimeter_px if perimeter_px > 0 else 0
    extent = area_px / (length_px * width_px) if (length_px * width_px) > 0 else 0
    roundness = 4 * area_px / (np.pi * (length_px ** 2)) if length_px > 0 else 0
    equivalent_diameter = np.sqrt(4 * area_px / np.pi)
    
    return {
        "Circularity": circularity,
        "Solidity": solidity,
        "Convexity": convexity,
        "Extent": extent,
        "Roundness": roundness,
        "Equivalent_Diameter_px": equivalent_diameter,
        "Equivalent_Diameter_um": equivalent_diameter * TRUE_MICRON_PER_PIXEL
    }

def calculate_roughness(masked_pixels):
    mean_val = np.mean(masked_pixels)
    ra = np.mean(np.abs(masked_pixels - mean_val))
    rq = np.std(masked_pixels)
    har = float(skew(masked_pixels))
    gamma2 = float(kurtosis(masked_pixels))
    return {
        "Roughness_Ra": ra,
        "Roughness_Rq": rq,
        "Roughness_HAR": har,
        "Roughness_gamma2": gamma2
    }

def calculate_glcm_features(gray_img, binary_mask):
    y_indices, x_indices = np.where(binary_mask > 0)
    if len(y_indices) == 0:
        return {}
    ymin, ymax = y_indices.min(), y_indices.max()
    xmin, xmax = x_indices.min(), x_indices.max()
    
    cropped_gray = gray_img[ymin:ymax+1, xmin:xmax+1].copy()
    cropped_mask = binary_mask[ymin:ymax+1, xmin:xmax+1]
    cropped_gray[cropped_mask == 0] = 0
    
    glcm = graycomatrix(cropped_gray, distances=GLCM_DISTANCES, angles=GLCM_ANGLES, levels=256, symmetric=True, normed=True)
    
    features = {}
    for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']:
        val = graycoprops(glcm, prop)
        features[f"GLCM_{prop.capitalize()}"] = float(np.mean(val))
    return features

def calculate_fractal_dimension(binary_mask):
    y_indices, x_indices = np.where(binary_mask > 0)
    if len(y_indices) == 0:
        return 0.0
    ymin, ymax = y_indices.min(), y_indices.max()
    xmin, xmax = x_indices.min(), x_indices.max()
    cropped = binary_mask[ymin:ymax+1, xmin:xmax+1] > 0

    p = min(cropped.shape)
    if p < 2:
        return 0.0

    n = 2**int(np.floor(np.log2(p)))
    if n < 2:
        return 0.0

    cropped = cropped[:n, :n]
    sizes = 2**np.arange(int(np.log2(n)), 0, -1)
    counts = []
    for size in sizes:
        counts.append(
            np.sum(
                np.add.reduceat(
                    np.add.reduceat(cropped, np.arange(0, n, size), axis=0),
                    np.arange(0, n, size), axis=1
                ) > 0
            )
        )

    if len(sizes) < 2 or len(counts) < 2:
        return 0.0
    coeffs = np.polyfit(np.log(1.0 / sizes), np.log(counts), 1)
    return float(coeffs[0])

def calculate_hu_moments(contour):
    moments = cv2.moments(contour)
    hu = cv2.HuMoments(moments).flatten()
    hu_dict = {}
    for i in range(7):
        val = hu[i]
        hu_dict[f"Hu_Moment_{i+1}"] = float(-np.sign(val) * np.log10(np.abs(val) + 1e-10)) if val != 0 else 0.0
    return hu_dict

def extract_features(contour, gray_img, binary_mask):
    area_px = cv2.contourArea(contour)
    perimeter_px = cv2.arcLength(contour, True)
    
    if area_px == 0 or perimeter_px == 0:
        return None
        
    lw = get_length_width_from_contour(contour)
    if lw is None:
        return None
        
    masked_pixels = gray_img[binary_mask == 255]
    if len(masked_pixels) == 0:
        return None
        
    features = {}
    features.update(lw)
    features["Area_px"] = area_px
    features["Area_um2"] = area_px * (TRUE_MICRON_PER_PIXEL ** 2)
    features["Perimeter_px"] = perimeter_px
    features["Perimeter_um"] = perimeter_px * TRUE_MICRON_PER_PIXEL
    
    # 1. Shape Descriptors
    shape_feats = calculate_shape_features(contour, area_px, perimeter_px, lw["Length_px"], lw["Width_px"])
    features.update(shape_feats)
    
    # 2. Surface Roughness
    roughness_feats = calculate_roughness(masked_pixels)
    features.update(roughness_feats)
    features["Intensity_Mean"] = float(np.mean(masked_pixels))
    features["Intensity_Std"] = float(np.std(masked_pixels))
    
    # 3. GLCM Texture
    glcm_feats = calculate_glcm_features(gray_img, binary_mask)
    features.update(glcm_feats)
    
    # 4. Fractal Dimension
    features["Fractal_Dimension"] = calculate_fractal_dimension(binary_mask)
    
    # 5. Hu Moments
    hu_feats = calculate_hu_moments(contour)
    features.update(hu_feats)
    
    return features

def append_to_csv(data_dict, csv_path):
    df = pd.DataFrame([data_dict])
    header = not os.path.exists(csv_path)
    df.to_csv(csv_path, mode='a', index=False, header=header)


# =========================================================
# BACKGROUND WORKER THREAD
# =========================================================
def sam_worker_thread(model):
    """Background worker: Processes each marked object individually, extracts features,
    writes CSV rows, and saves separated assets including individual object crops on white background."""
    csv_features_path = os.path.join(OUTPUT_DIR, "particle_features.csv")
    csv_debug_path = os.path.join(OUTPUT_DIR, "debug_log.csv")

    while True:
        item = processing_queue.get()
        if item is None:
            processing_queue.task_done()
            break

        img_path, objects_points_list, rel_path = item
        base_dir = os.path.dirname(os.path.join(OUTPUT_DIR, rel_path))
        base_name = Path(img_path).stem

        if objects_points_list and isinstance(objects_points_list[0][0], (int, float)):
            objects_points_list = [objects_points_list]

        dir_masks = os.path.join(base_dir, "01_masks")
        dir_fg_white = os.path.join(base_dir, "02_fg_white")
        dir_bg_only = os.path.join(base_dir, "03_bg_only")
        dir_fg_trans = os.path.join(base_dir, "04_fg_transparent")
        dir_measure = os.path.join(base_dir, "05_measurements")
        dir_crop = os.path.join(base_dir, "06_crop")  # Individual crop output directory

        for d in [dir_masks, dir_fg_white, dir_bg_only, dir_fg_trans, dir_measure, dir_crop]:
            os.makedirs(d, exist_ok=True)

        try:
            orig_img = cv2.imread(img_path)
            if orig_img is None:
                processing_queue.task_done()
                continue

            h, w = orig_img.shape[:2]
            gray_img = cv2.cvtColor(orig_img, cv2.COLOR_BGR2GRAY)
            blurred_gray = cv2.GaussianBlur(gray_img, (5, 5), 0)

            overlay_img = orig_img.copy()
            combined_mask_all = np.zeros((h, w), dtype=np.uint8)
            objects_extracted = 0

            for obj_idx, obj_points in enumerate(objects_points_list, start=1):
                if not obj_points:
                    failed_row = {k: None for k in DEFAULT_FEATURE_KEYS}
                    failed_row.update({
                        "Filename": base_name,
                        "Relative_Path": rel_path,
                        "Object_Index": obj_idx,
                        "Calibration_um_per_px": TRUE_MICRON_PER_PIXEL,
                        "Status": "Failed - Empty Points"
                    })
                    append_to_csv(failed_row, csv_features_path)
                    continue

                try:
                    results = model(
                        img_path,
                        points=obj_points,
                        labels=[1] * len(obj_points),
                        imgsz=1024,
                        verbose=False
                    )
                except Exception as e:
                    print(f"   -> SAM model inference error on obj #{obj_idx}: {e}")
                    results = []

                if not results or results[0].masks is None:
                    failed_row = {k: None for k in DEFAULT_FEATURE_KEYS}
                    failed_row.update({
                        "Filename": base_name,
                        "Relative_Path": rel_path,
                        "Object_Index": obj_idx,
                        "Calibration_um_per_px": TRUE_MICRON_PER_PIXEL,
                        "Status": "Failed - SAM No Mask"
                    })
                    append_to_csv(failed_row, csv_features_path)
                    continue

                result = results[0]
                masks_data = result.masks.data.cpu().numpy()
                single_mask = np.any(masks_data, axis=0).astype(np.uint8) * 255

                if single_mask.shape != (h, w):
                    single_mask = cv2.resize(single_mask, (w, h), interpolation=cv2.INTER_NEAREST)

                clean_mask = morphology_clean(single_mask)
                clean_mask = fill_holes(clean_mask)

                contours = get_external_contours(clean_mask)
                if not contours:
                    failed_row = {k: None for k in DEFAULT_FEATURE_KEYS}
                    failed_row.update({
                        "Filename": base_name,
                        "Relative_Path": rel_path,
                        "Object_Index": obj_idx,
                        "Calibration_um_per_px": TRUE_MICRON_PER_PIXEL,
                        "Status": "Failed - No Contours"
                    })
                    append_to_csv(failed_row, csv_features_path)
                    continue

                contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(contour)

                if area < MIN_PARTICLE_AREA_PX or area > (h * w * MAX_PARTICLE_AREA_RATIO):
                    failed_row = {k: None for k in DEFAULT_FEATURE_KEYS}
                    failed_row.update({
                        "Filename": base_name,
                        "Relative_Path": rel_path,
                        "Object_Index": obj_idx,
                        "Calibration_um_per_px": TRUE_MICRON_PER_PIXEL,
                        "Status": "Failed - Area Threshold"
                    })
                    append_to_csv(failed_row, csv_features_path)
                    continue

                features = extract_features(contour, blurred_gray, clean_mask)
                if features is None:
                    failed_row = {k: None for k in DEFAULT_FEATURE_KEYS}
                    failed_row.update({
                        "Filename": base_name,
                        "Relative_Path": rel_path,
                        "Object_Index": obj_idx,
                        "Calibration_um_per_px": TRUE_MICRON_PER_PIXEL,
                        "Status": "Failed - Feature Extraction"
                    })
                    append_to_csv(failed_row, csv_features_path)
                    continue

                features["Filename"] = base_name
                features["Relative_Path"] = rel_path
                features["Object_Index"] = obj_idx
                features["Calibration_um_per_px"] = TRUE_MICRON_PER_PIXEL
                features["Status"] = "Success"

                append_to_csv(features, csv_features_path)
                objects_extracted += 1

                combined_mask_all = cv2.bitwise_or(combined_mask_all, clean_mask)

                # Draw bounding box and contours on measurement overlay image
                rect = cv2.minAreaRect(contour)
                box = cv2.boxPoints(rect).astype(int)
                cv2.drawContours(overlay_img, [box], 0, (0, 0, 255), 2)
                cv2.drawContours(overlay_img, [contour], -1, (0, 255, 0), 1)

                text = f"#{obj_idx} L:{features['Length_um']:.1f}um W:{features['Width_um']:.1f}um"
                cv2.putText(overlay_img, text, (box[0][0], max(20, box[0][1] - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

                # --- CROP INDIVIDUAL OBJECT ON ISOLATED WHITE BACKGROUND ---
                single_fg_white = np.full_like(orig_img, 255)
                single_fg_white[clean_mask == 255] = orig_img[clean_mask == 255]

                bx, by, bw, bh = cv2.boundingRect(contour)
                y1, y2 = max(0, by - CROP_PADDING_PX), min(h, by + bh + CROP_PADDING_PX)
                x1, x2 = max(0, bx - CROP_PADDING_PX), min(w, bx + bw + CROP_PADDING_PX)

                cropped_obj = single_fg_white[y1:y2, x1:x2]
                crop_filename = f"{base_name}_obj{obj_idx}_crop.jpg" if len(objects_points_list) > 1 else f"{base_name}_crop.jpg"
                cv2.imwrite(os.path.join(dir_crop, crop_filename), cropped_obj)

            # --- SAVE SEPARATED ASSETS FOR ALL OUTPUT FOLDERS ---
            cv2.imwrite(os.path.join(dir_masks, f"{base_name}_mask.png"), combined_mask_all)

            fg_white = orig_img.copy()
            fg_white[combined_mask_all == 0] = [255, 255, 255]
            cv2.imwrite(os.path.join(dir_fg_white, f"{base_name}_fg_white.jpg"), fg_white)

            bg_only = orig_img.copy()
            bg_only[combined_mask_all == 255] = [255, 255, 255]
            cv2.imwrite(os.path.join(dir_bg_only, f"{base_name}_bg_only.jpg"), bg_only)

            b, g, r = cv2.split(orig_img)
            fg_trans = cv2.merge([b, g, r, combined_mask_all])
            cv2.imwrite(os.path.join(dir_fg_trans, f"{base_name}_fg_transparent.png"), fg_trans)

            cv2.imwrite(os.path.join(dir_measure, f"{base_name}_measurement_LW.png"), overlay_img)

            debug_info = {
                "Relative_Path": rel_path,
                "Status": "SUCCESS",
                "Extracted_Objects": objects_extracted,
                "Error": ""
            }
            append_to_csv(debug_info, csv_debug_path)

            print(f" -> [Processed & Extracted {objects_extracted}/{len(objects_points_list)} objects] {rel_path} | Queue left: {processing_queue.qsize()}")

        except Exception as e:
            print(f" Error processing {rel_path}: {e}")
            debug_info = {
                "Relative_Path": rel_path,
                "Status": "FAILED",
                "Extracted_Objects": 0,
                "Error": str(e)
            }
            append_to_csv(debug_info, csv_debug_path)

        processing_queue.task_done()


# =========================================================
# MAIN GUI INTERFACE
# =========================================================
def main():
    import re
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(" -> Initializing SAM model...")
    model = SAM("sam3.pt")
    print(" -> SAM Model ready!\n")

    worker = threading.Thread(target=sam_worker_thread, args=(model,), daemon=True)
    worker.start()

    if os.path.exists(JSON_PATH):
        with open(JSON_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {}

    def natural_sort_key(s):
        return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]

    all_files = []
    for root, dirs, files in os.walk(INPUT_DIR):
        for file in files:
            if Path(file).suffix.lower() in valid_exts:
                all_files.append(os.path.join(root, file))

    all_files.sort(key=natural_sort_key)

    if not all_files:
        print(f"No images found in directory: {INPUT_DIR}")
        return

    to_process = []
    for img_path in all_files:
        rel_path = os.path.normpath(os.path.relpath(img_path, INPUT_DIR))
        base_dir = os.path.dirname(os.path.join(OUTPUT_DIR, rel_path))
        base_name = Path(img_path).stem
        check_file = os.path.join(base_dir, "04_fg_transparent", f"{base_name}_fg_transparent.png")

        if rel_path not in data and not os.path.exists(check_file):
            to_process.append((img_path, rel_path))

    total_imgs = len(to_process)
    print(f"Total images found: {len(all_files)}")
    print(f"Images waiting for marking: {total_imgs}\n")

    if total_imgs == 0:
        print("All images in this directory have already been labeled and processed!")
        return

    print("==================================================")
    print(" KEYBOARD & MOUSE CONTROLS:")
    print(" -> Left Click         : Add point to current object")
    print(" -> Right Click / 'N'  : Finish object & start NEXT object")
    print(" -> Key Z / Backspace  : Undo last clicked point")
    print(" -> SPACE / ENTER      : Save image & process background queue")
    print(" -> Key S              : Skip current image")
    print(" -> Key ESC / Q        : Exit program")
    print("==================================================\n")

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_AUTOSIZE)

    for idx, (img_path, rel_path) in enumerate(to_process, 1):
        orig_img = cv2.imread(img_path)
        if orig_img is None:
            print(f"Could not read image: {img_path}")
            continue

        objects_in_image = []
        current_obj_points = []
        img_copy = orig_img.copy()

        def update_title():
            obj_count = len(objects_in_image) + (1 if current_obj_points else 0)
            title = f"[{idx}/{total_imgs}] {rel_path} | Object #{obj_count} ({len(current_obj_points)} pts) - 'N' Next, 'Z' Undo, SPACE Done"
            cv2.setWindowTitle(WIN_NAME, title)

        def redraw_image():
            nonlocal img_copy
            img_copy = orig_img.copy()
            
            for obj_idx, obj_pts in enumerate(objects_in_image):
                color = COLOR_PALETTE[obj_idx % len(COLOR_PALETTE)]
                for px, py in obj_pts:
                    cv2.circle(img_copy, (px, py), 4, color, -1)
                    cv2.putText(img_copy, f"#{obj_idx+1}", (px + 5, py - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

            if current_obj_points:
                current_idx = len(objects_in_image)
                color = COLOR_PALETTE[current_idx % len(COLOR_PALETTE)]
                for px, py in current_obj_points:
                    cv2.circle(img_copy, (px, py), 4, color, -1)
                    cv2.putText(img_copy, f"#{current_idx+1}", (px + 5, py - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

            cv2.imshow(WIN_NAME, img_copy)
            update_title()

        redraw_image()

        def get_click(event, x, y, flags, param):
            nonlocal current_obj_points
            if event == cv2.EVENT_LBUTTONDOWN:
                current_obj_points.append([x, y])
                redraw_image()
            elif event == cv2.EVENT_RBUTTONDOWN:
                if current_obj_points:
                    objects_in_image.append(current_obj_points)
                    current_obj_points = []
                    print(f"   -> Finished Object #{len(objects_in_image)}. Ready for Object #{len(objects_in_image)+1}")
                    redraw_image()

        cv2.setMouseCallback(WIN_NAME, get_click)
        print(f"[{idx}/{total_imgs}] Marking: {rel_path}")

        while True:
            key = cv2.waitKey(0) & 0xFF

            if key in [27, ord('q'), ord('Q')]:
                print("\nLabeling stopped! Completing images in processing queue...")
                cv2.destroyAllWindows()
                if not processing_queue.empty():
                    print(f"\nWaiting for {processing_queue.qsize()} background tasks to finalize...")
                processing_queue.join()
                processing_queue.put(None)
                worker.join()
                return

            elif key in [ord('s'), ord('S')]:
                print(f" -> Skipped image: {rel_path}")
                break

            elif key in [ord('n'), ord('N')]:
                if current_obj_points:
                    objects_in_image.append(current_obj_points)
                    current_obj_points = []
                    print(f"   -> Finished Object #{len(objects_in_image)}. Ready for Object #{len(objects_in_image)+1}")
                    redraw_image()

            elif key in [ord('z'), ord('Z'), 8, 127]:
                if current_obj_points:
                    current_obj_points.pop()
                    print("   -> Undid last point.")
                    redraw_image()
                elif objects_in_image:
                    current_obj_points = objects_in_image.pop()
                    current_obj_points.pop()
                    print(f"   -> Reopened Object #{len(objects_in_image)+1} and undid last point.")
                    redraw_image()

            elif key in [32, 13]:
                if current_obj_points:
                    objects_in_image.append(current_obj_points)
                    current_obj_points = []

                if objects_in_image:
                    data[rel_path] = objects_in_image
                    with open(JSON_PATH, "w", encoding="utf-8") as f:
                        json.dump(data, f, ensure_ascii=False, indent=2)

                    processing_queue.put((img_path, objects_in_image, rel_path))
                break

    cv2.destroyAllWindows()

    if not processing_queue.empty():
        print(f"\nWaiting for {processing_queue.qsize()} background tasks to finalize...")
    processing_queue.join()

    processing_queue.put(None)
    worker.join()

    print("\n==================================================")
    print(" ALL EXTRACTION TASKS COMPLETED SUCCESSFULLY!")
    print("==================================================")


if __name__ == "__main__":
    main()