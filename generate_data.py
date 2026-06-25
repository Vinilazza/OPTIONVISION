"""
Generates synthetic training images for AOI classification.
Objects: parafuso (bolt), porca (nut), arruela (washer).
Features: area, aspect_ratio, solidity, circularity.
"""
import cv2
import numpy as np
import random


def _add_noise(img, sigma=8):
    noise = np.random.normal(0, sigma, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def make_parafuso(size=200, scale=1.0):
    """Bolt: rectangular body + wider hex head. Aspect ratio > 1.3."""
    img = np.zeros((size, size), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    bw = int(random.uniform(18, 24) * scale)
    bh = int(random.uniform(55, 80) * scale)
    hw = int(bw * random.uniform(1.5, 2.0))
    hh = int(bh * random.uniform(0.18, 0.25))
    # body
    cv2.rectangle(img, (cx - bw, cy - bh // 2), (cx + bw, cy + bh // 2), 255, -1)
    # head (wider, at top)
    cv2.rectangle(img, (cx - hw, cy - bh // 2), (cx + hw, cy - bh // 2 + hh), 255, -1)
    angle = random.uniform(0, 360)
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    img = cv2.warpAffine(img, M, (size, size))
    return _add_noise(img)


def make_porca(size=200, scale=1.0):
    """Nut: hexagonal shape with center hole. Compact, area < bolt."""
    img = np.zeros((size, size), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    r_outer = int(random.uniform(28, 38) * scale)
    r_inner = int(r_outer * random.uniform(0.35, 0.50))
    pts = []
    for i in range(6):
        angle = np.radians(60 * i + random.uniform(-3, 3))
        x = int(cx + r_outer * np.cos(angle))
        y = int(cy + r_outer * np.sin(angle))
        pts.append([x, y])
    cv2.fillPoly(img, [np.array(pts)], 255)
    cv2.circle(img, (cx, cy), r_inner, 0, -1)
    rot = random.uniform(0, 60)
    M = cv2.getRotationMatrix2D((cx, cy), rot, 1.0)
    img = cv2.warpAffine(img, M, (size, size))
    return _add_noise(img)


def make_arruela(size=200, scale=1.0):
    """Washer: circular ring. aspect_ratio ≈ 1.0, medium area."""
    img = np.zeros((size, size), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    r_outer = int(random.uniform(35, 48) * scale)
    r_inner = int(r_outer * random.uniform(0.55, 0.70))
    cv2.circle(img, (cx, cy), r_outer, 255, -1)
    cv2.circle(img, (cx, cy), r_inner, 0, -1)
    return _add_noise(img)


def extract_features(binary_img):
    """Extract [area, aspect_ratio, solidity, circularity] from binary blob."""
    contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 10:
        return None
    x, y, w, h = cv2.boundingRect(c)
    aspect_ratio = w / h if h > 0 else 0
    hull = cv2.convexHull(c)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0
    perimeter = cv2.arcLength(c, True)
    circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0
    return [area, aspect_ratio, solidity, circularity]


def generate_dataset(n_per_class=200, size=200):
    """Returns X (features), y (labels), label_names."""
    generators = [
        (make_parafuso, "parafuso"),
        (make_porca,    "porca"),
        (make_arruela,  "arruela"),
    ]
    X, y = [], []
    for fn, label in generators:
        for _ in range(n_per_class):
            scale = random.uniform(0.7, 1.3)
            img = fn(size=size, scale=scale)
            _, binarized = cv2.threshold(img, 50, 255, cv2.THRESH_BINARY)
            feats = extract_features(binarized)
            if feats:
                X.append(feats)
                y.append(label)
    return np.array(X, dtype=np.float32), np.array(y)
