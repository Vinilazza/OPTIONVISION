"""
Image processing pipeline: bilateral → blur → threshold → dilate → connected components.
Matches the pipeline from the AOI case study (DOCX + slides).
"""
import time
import cv2
import numpy as np
import pandas as pd
from generate_data import extract_features


def preprocess(img_bgr, bilateral_d=1, bilateral_sigma=90,
               blur_k=5, thresh_val=190, dilate_k=4, dilate_iter=1):
    """
    Returns dict with each pipeline stage image (all grayscale/binary).
    """
    t0 = time.perf_counter()
    B, G, R = cv2.split(img_bgr)

    img_bilateral = cv2.bilateralFilter(G, bilateral_d, bilateral_sigma, bilateral_sigma)
    img_blur = cv2.blur(img_bilateral, (blur_k, blur_k))
    _, img_thresh = cv2.threshold(img_blur, thresh_val, 255, cv2.THRESH_BINARY)
    img_dilated = cv2.dilate(img_thresh, np.ones((dilate_k, dilate_k), np.uint8), iterations=dilate_iter)

    elapsed = time.perf_counter() - t0
    return {
        "original": img_bgr,
        "green_channel": G,
        "bilateral": img_bilateral,
        "blur": img_blur,
        "threshold": img_thresh,
        "dilated": img_dilated,
        "preprocess_ms": elapsed * 1000,
    }


def segment(img_dilated, min_area=200):
    """
    Connected components. Returns DataFrame with per-object stats + features.
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        img_dilated, 4, cv2.CV_8U
    )
    df = pd.DataFrame(stats, columns=["X", "Y", "W", "H", "AREA"])
    df["CX"] = centroids[:, 0]
    df["CY"] = centroids[:, 1]
    df.drop(df.index[0], inplace=True)  # remove background
    df = df[df["AREA"] >= min_area].reset_index(drop=True)
    df["ASPECTO"] = df["W"] / df["H"]

    # extract rich features per object for SVM
    feats_list = []
    for _, row in df.iterrows():
        x, y, w, h = int(row["X"]), int(row["Y"]), int(row["W"]), int(row["H"])
        roi = img_dilated[y:y+h, x:x+w]
        feats = extract_features(roi)
        if feats:
            # normalize area to be comparable across image sizes
            feats_list.append(feats)
        else:
            feats_list.append([row["AREA"], row["ASPECTO"], 0.0, 0.0])

    df["features"] = feats_list
    return labels, df


def draw_results(img_bgr, df, predictions):
    """
    Draw bounding boxes + labels on a copy of img_bgr.
    predictions: list of (label, confidence) aligned with df rows.
    """
    out = img_bgr.copy()
    colors = {
        "parafuso": (255, 100, 0),   # blue-ish
        "porca":    (0, 60, 255),    # red
        "arruela":  (0, 200, 50),    # green
        "?":        (100, 100, 100),
    }
    font = cv2.FONT_HERSHEY_SIMPLEX

    for i, (_, row) in enumerate(df.iterrows()):
        x, y, w, h = int(row["X"]), int(row["Y"]), int(row["W"]), int(row["H"])
        label, conf = predictions[i] if i < len(predictions) else ("?", 0.0)
        color = colors.get(label, colors["?"])
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        text = f"{label} {conf:.0%}"
        cv2.putText(out, text, (x, max(y - 6, 14)), font, 0.55, color, 1, cv2.LINE_AA)

    return out


def colorize_labels(labels_map, num_labels):
    """Return colorized label image (HSV→BGR)."""
    if num_labels <= 1:
        return np.zeros((*labels_map.shape, 3), dtype=np.uint8)
    hue = np.uint8(179 * labels_map / num_labels)
    white = np.full_like(hue, 255)
    hsv = cv2.merge([hue, white, white])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    bgr[hue == 0] = 0
    return bgr
