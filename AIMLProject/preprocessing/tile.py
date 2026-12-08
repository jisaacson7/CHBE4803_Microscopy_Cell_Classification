#!/usr/bin/env python3
"""Tiler for YOLO datasets. Works with labeled or unlabeled images (png/jpg/tif).

Labeled:
    python preprocessing/tile.py images/train images/train_split \
        --src-lbl labels/train --out-lbl labels/train_split

Unlabeled (keeps every tile, writes no label files):
    python preprocessing/tile.py raw_frames/ tiles/

Pipeline per image:
  1. downscale to --width px wide with INTER_AREA (only if wider; default 2000)
  2. if not 8-bit (e.g. 16-bit TIFF): stretch the 0.5th-99.5th percentile to 0-255
  3. cut into --size x --size tiles (default 640) and save as PNG
8-bit images that are already <= --width wide pass through unchanged.
"""
import os
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"   # hide the TIFF metadata warnings
import argparse, glob
import cv2
import numpy as np

EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def load_image(path, target_width=2000):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)  # keep original bit depth
    if img is None:
        return None
    h, w = img.shape[:2]
    if target_width and w > target_width:          # downscale BEFORE normalizing
        new_h = round(h * target_width / w)
        img = cv2.resize(img, (target_width, new_h), interpolation=cv2.INTER_AREA)
    if img.dtype != np.uint8:                      # e.g. uint16 from a microscope
        lo, hi = np.percentile(img, (0.5, 99.5))
        img = np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)
        img = (img * 255).astype(np.uint8)
    if img.ndim == 2:                              # grayscale -> 3 channels
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:                        # drop alpha
        img = img[:, :, :3]
    return img


def read_boxes(lbl_path, w, h):
    boxes = []
    with open(lbl_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            c = int(float(parts[0]))
            cx, cy, bw, bh = map(float, parts[1:5])
            boxes.append((c, (cx - bw / 2) * w, (cy - bh / 2) * h,
                          (cx + bw / 2) * w, (cy + bh / 2) * h))
    return boxes


def tile_one(img_path, lbl_path, out_img, out_lbl, size, overlap, min_visible, keep_empty, rng, width):
    img = load_image(img_path, width)
    if img is None:
        print(f"WARNING: could not read {img_path}")
        return 0
    h, w = img.shape[:2]
    stem = os.path.splitext(os.path.basename(img_path))[0]

    labeled = lbl_path is not None
    boxes = []
    if labeled:
        if not os.path.exists(lbl_path):
            print(f"WARNING: no label file for {img_path}, skipping")
            return 0
        boxes = read_boxes(lbl_path, w, h)   # labels are normalized, so resizing is safe

    step = max(1, int(size * (1 - overlap)))
    xs = sorted({min(x, max(0, w - size)) for x in range(0, w, step)})
    ys = sorted({min(y, max(0, h - size)) for y in range(0, h, step)})
    n = 0
    for y0 in ys:
        for x0 in xs:
            lines = []
            for c, x1, y1, x2, y2 in boxes:
                ix1, iy1 = max(x1, x0), max(y1, y0)
                ix2, iy2 = min(x2, x0 + size), min(y2, y0 + size)
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                if (ix2 - ix1) * (iy2 - iy1) < min_visible * (x2 - x1) * (y2 - y1):
                    continue
                lines.append(f"{c} {((ix1 + ix2) / 2 - x0) / size:.6f} {((iy1 + iy2) / 2 - y0) / size:.6f} "
                             f"{(ix2 - ix1) / size:.6f} {(iy2 - iy1) / size:.6f}")

            # unlabeled: keep every tile. labeled: keep tiles with boxes + some empty ones
            if not labeled or lines or rng.random() < keep_empty:
                crop = img[y0:y0 + size, x0:x0 + size]
                ph, pw = size - crop.shape[0], size - crop.shape[1]
                if ph or pw:  # image smaller than tile: pad so labels stay correct
                    crop = cv2.copyMakeBorder(crop, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                name = f"{stem}_x{x0}_y{y0}"
                cv2.imwrite(os.path.join(out_img, name + ".png"), crop)
                if labeled:
                    with open(os.path.join(out_lbl, name + ".txt"), "w") as f:
                        f.write("\n".join(lines))
                n += 1
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src_img")
    ap.add_argument("out_img")
    ap.add_argument("--src-lbl", default=None, help="source label folder (omit for unlabeled images)")
    ap.add_argument("--out-lbl", default=None, help="output label folder (omit for unlabeled images)")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--width", type=int, default=2000,
                    help="downscale images wider than this before tiling (0 = never resize)")
    ap.add_argument("--min-visible", type=float, default=0.5)
    ap.add_argument("--keep-empty", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if bool(a.src_lbl) != bool(a.out_lbl):
        ap.error("pass both --src-lbl and --out-lbl, or neither")
    if not 0 <= a.overlap < 1:
        ap.error("--overlap must be >= 0 and < 1")

    os.makedirs(a.out_img, exist_ok=True)
    if a.out_lbl:
        os.makedirs(a.out_lbl, exist_ok=True)

    rng = np.random.default_rng(a.seed)
    paths = sorted(p for p in glob.glob(os.path.join(a.src_img, "*"))
                   if os.path.splitext(p)[1].lower() in EXTS)
    if not paths:
        print(f"No images found in {a.src_img}")

    total = 0
    for p in paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        lbl = os.path.join(a.src_lbl, stem + ".txt") if a.src_lbl else None
        total += tile_one(p, lbl, a.out_img, a.out_lbl,
                          a.size, a.overlap, a.min_visible, a.keep_empty, rng, a.width)
    print("tiles written:", total)
