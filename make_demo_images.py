"""
Generates demo inspection images with mixed bolt/nut/washer objects on white background.
Run once to populate demo_images/.
"""
import os
import random
import cv2
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(__file__), "demo_images")
os.makedirs(OUT_DIR, exist_ok=True)


def draw_parafuso(canvas, cx, cy, scale=1.0):
    bw = int(18 * scale)
    bh = int(70 * scale)
    hw = int(bw * 1.9)
    hh = int(bh * 0.22)
    angle = random.uniform(0, 360)

    # patch large enough to contain the bolt after rotation
    psize = int((bh + hw) * 1.5) + 10
    patch = np.zeros((psize, psize), dtype=np.uint8)
    pcx, pcy = psize // 2, psize // 2
    # body
    cv2.rectangle(patch, (pcx - bw, pcy - bh // 2), (pcx + bw, pcy + bh // 2), 255, -1)
    # head (wider, at top of body)
    cv2.rectangle(patch, (pcx - hw, pcy - bh // 2 - hh), (pcx + hw, pcy - bh // 2 + hh), 255, -1)

    M = cv2.getRotationMatrix2D((pcx, pcy), angle, 1.0)
    rotated = cv2.warpAffine(patch, M, (psize, psize))

    ph, pw = rotated.shape
    x1, y1 = cx - pw // 2, cy - ph // 2
    x2, y2 = x1 + pw, y1 + ph
    rx1 = max(0, -x1); ry1 = max(0, -y1)
    rx2 = pw - max(0, x2 - canvas.shape[1])
    ry2 = ph - max(0, y2 - canvas.shape[0])
    cx1 = max(0, x1); cy1 = max(0, y1)
    cx2 = min(canvas.shape[1], x2); cy2 = min(canvas.shape[0], y2)
    if cx2 > cx1 and cy2 > cy1 and rx2 > rx1 and ry2 > ry1:
        mask = rotated[ry1:ry2, rx1:rx2] > 0
        canvas[cy1:cy2, cx1:cx2][mask] = 255


def draw_porca(canvas, cx, cy, scale=1.0):
    r_outer = int(32 * scale)
    r_inner = int(r_outer * 0.42)
    pts = []
    for i in range(6):
        angle = np.radians(60 * i + random.uniform(-2, 2))
        pts.append([int(cx + r_outer * np.cos(angle)), int(cy + r_outer * np.sin(angle))])
    cv2.fillPoly(canvas, [np.array(pts)], 255)
    cv2.circle(canvas, (cx, cy), r_inner, 0, -1)


def draw_arruela(canvas, cx, cy, scale=1.0):
    r_outer = int(42 * scale)
    r_inner = int(r_outer * 0.60)
    cv2.circle(canvas, (cx, cy), r_outer, 255, -1)
    cv2.circle(canvas, (cx, cy), r_inner, 0, -1)


def make_scene(name, n_parafusos, n_porcas, n_arruelas=0, w=900, h=750):
    # Black background, white objects — matches AOI pipeline THRESH_BINARY > 190
    canvas = np.zeros((h, w), dtype=np.uint8)
    margin = 90
    positions = []

    def place(fn, n, scale=1.0):
        for _ in range(n):
            for _ in range(300):
                cx = random.randint(margin, w - margin)
                cy = random.randint(margin, h - margin)
                ok = all(np.hypot(cx - px, cy - py) > 95 for px, py in positions)
                if ok:
                    fn(canvas, cx, cy, scale=scale)
                    positions.append((cx, cy))
                    break

    place(draw_parafuso, n_parafusos, scale=random.uniform(0.9, 1.2))
    place(draw_porca, n_porcas, scale=random.uniform(0.9, 1.2))
    place(draw_arruela, n_arruelas, scale=random.uniform(0.9, 1.2))

    # Add slight noise to make it more realistic
    noise = np.random.normal(0, 5, canvas.shape).astype(np.int16)
    canvas_noisy = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    bgr = cv2.cvtColor(canvas_noisy, cv2.COLOR_GRAY2BGR)
    cv2.imwrite(os.path.join(OUT_DIR, f"{name}.png"), bgr)
    print(f"Saved {name}.png — {n_parafusos}P {n_porcas}N {n_arruelas}A")


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    make_scene("aprovado_10x10", 10, 10, 2)
    make_scene("faltam_parafusos_7", 7, 10, 1)
    make_scene("faltam_porcas_5", 10, 5, 3)
    make_scene("misturado_8x8", 8, 8, 4)
    print("Demo images created in", OUT_DIR)
