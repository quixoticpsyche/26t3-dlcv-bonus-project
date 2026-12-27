"""Make the vector test scenes. Each scene has a background and one or two objects, so the true layers are known.

    python make_scenes.py --n 120 --seed 4        # the scenes used in the report (20 with one object, 100 with two)

Saves image.png, bg.png, fg_0.png (front) and fg_1.png (behind it, 10-40% covered) for every scene.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from edits import composite

SS = 4                      # draw 4x larger, then shrink for smooth edges
W, H = 768, 512
KINDS = ["tree", "house", "car", "character", "lamp"]
PALETTES = [["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"], ["#003049", "#d62828", "#f77f00", "#fcbf49", "#eae2b7"],
            ["#606c38", "#283618", "#fefae0", "#dda15e", "#bc6c25"], ["#22223b", "#4a4e69", "#9a8c98", "#c9ada7", "#f2e9e4"],
            ["#0b132b", "#1c2541", "#3a506b", "#5bc0be", "#6fffe9"], ["#ffbe0b", "#fb5607", "#ff006e", "#8338ec", "#3a86ff"]]


def random_palette(rng):
    return [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in PALETTES[rng.integers(len(PALETTES))]]


def draw_background(rng):
    pal = random_palette(rng)
    w, h = W * SS, H * SS
    im = Image.new("RGB", (w, h), pal[4])
    d = ImageDraw.Draw(im)
    bands = rng.integers(2, 5)                                                                 # sky
    for b in range(bands):
        colour = tuple(int(v) for v in np.clip(np.array(pal[4]) * (1 - 0.08 * b), 0, 255))
        d.rectangle([0, b * h * 0.5 / bands, w, (b + 1) * h * 0.5 / bands], fill=colour)
    r = rng.uniform(25, 50) * SS                                                               # sun
    cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.08, 0.3) * h
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=pal[2])
    for k, base in enumerate(sorted(rng.uniform(0.35, 0.65, size=rng.integers(2, 4)))):        # hills
        amp, freq, phase = rng.uniform(20, 60) * SS, rng.uniform(1, 3), rng.uniform(0, 6.28)
        pts = [(x, base * h + amp * math.sin(freq * x / w * 6.28 + phase)) for x in np.linspace(0, w, 64)]
        d.polygon(pts + [(w, h), (0, h)], fill=pal[k % 2])
    d.rectangle([0, 0.72 * h, w, h], fill=pal[3])                                              # ground
    for _ in range(rng.integers(3, 7)):                                                        # small bushes
        x, y, s = rng.uniform(0, W) * SS, rng.uniform(0.55, 0.75) * h, rng.uniform(8, 20) * SS
        d.rectangle([x - s * 0.15, y, x + s * 0.15, y + s], fill=pal[0])
        d.ellipse([x - s, y - 1.6 * s, x + s, y + 0.2 * s], fill=pal[1])
    return np.array(im.resize((W, H), Image.LANCZOS))


def draw_object(rng):
    pal = [c + (255,) for c in random_palette(rng)]
    kind = str(rng.choice(KINDS))
    S = 300 * SS
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    rect = lambda x0, y0, x1, y1, c: d.rectangle([x0 * S, y0 * S, x1 * S, y1 * S], fill=pal[c])
    oval = lambda x0, y0, x1, y1, c: d.ellipse([x0 * S, y0 * S, x1 * S, y1 * S], fill=pal[c])
    rounded = lambda x0, y0, x1, y1, r, c: d.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], radius=r * S, fill=pal[c])
    if kind == "tree":
        rect(0.44, 0.55, 0.56, 0.98, 0)
        for x, y, r in [(0.5, 0.35, 0.3), (0.32, 0.48, 0.2), (0.68, 0.48, 0.2)]:
            oval(x - r, y - r, x + r, y + r, 1)
    elif kind == "house":
        rect(0.15, 0.45, 0.85, 0.98, 2)
        d.polygon([(0.08 * S, 0.47 * S), (0.5 * S, 0.1 * S), (0.92 * S, 0.47 * S)], fill=pal[4])
        rect(0.42, 0.7, 0.58, 0.98, 0)
        rect(0.22, 0.55, 0.36, 0.68, 3)
    elif kind == "car":
        rounded(0.05, 0.5, 0.95, 0.8, 0.06, 4)
        rounded(0.25, 0.32, 0.72, 0.55, 0.06, 4)
        rect(0.3, 0.36, 0.66, 0.5, 3)
        for x in (0.25, 0.75):
            oval(x - 0.1, 0.7, x + 0.1, 0.9, 0)
    elif kind == "character":
        oval(0.36, 0.05, 0.64, 0.33, 2)
        rounded(0.3, 0.33, 0.7, 0.75, 0.08, 4)
        rect(0.34, 0.75, 0.46, 0.98, 0)
        rect(0.54, 0.75, 0.66, 0.98, 0)
    else:
        rect(0.46, 0.2, 0.54, 0.98, 0)
        oval(0.36, 0.05, 0.64, 0.3, 2)
        rect(0.38, 0.92, 0.62, 0.98, 0)
    a = np.array(im.resize((S // SS, S // SS), Image.LANCZOS))
    ys, xs = np.where(a[..., 3] > 0)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1], kind


def resize_to_height(obj, h):
    s = h / obj.shape[0]
    alpha = obj[..., 3:].astype(np.float32) / 255
    premultiplied = np.concatenate([obj[..., :3] * alpha, alpha * 255], -1)      # avoids dark borders when resizing
    r = cv2.resize(premultiplied, (max(1, round(obj.shape[1] * s)), h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    alpha = np.clip(r[..., 3:], 0, 255)
    rgb = np.where(alpha > 0, r[..., :3] / np.maximum(alpha / 255, 1e-6), 0)
    return np.concatenate([np.clip(rgb, 0, 255), alpha], -1).astype(np.uint8)


def paste(obj, x, y):
    layer = np.zeros((H, W, 4), np.uint8)
    h, w = obj.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    layer[y0:y1, x0:x1] = obj[y0 - y:y1 - y, x0 - x:x1 - x]
    return layer


def place(rng, objects, tries=200):
    """Random sizes and positions. The second object must be 10-40% covered by the first one."""
    for _ in range(tries):
        layers = []
        for k, obj in enumerate(objects):
            o = resize_to_height(obj, int(rng.uniform(0.35, 0.6) * H))
            if o.shape[1] > 0.6 * W:
                o = resize_to_height(obj, max(8, int(o.shape[0] * 0.6 * W / o.shape[1])))
            h, w = o.shape[:2]
            if k == 0:
                x = int(rng.uniform(0.05 * W, 0.95 * W - w))
                y = int(rng.uniform(0.3 * H, H - h)) if H - h > 0.3 * H else H - h
                x0, y0, w0, h0 = x, y, w, h
            else:
                side = rng.choice([-1, 1])
                x = int(x0 + side * rng.uniform(0.35, 0.8) * w0 + (0 if side > 0 else w0 - w))
                y = int(min(y0 - rng.uniform(0.0, 0.15) * h0, H - h))
            layers.append(paste(o, x, y))
        masks = [l[..., 3] / 255 > 0.5 for l in layers]
        if any(m.sum() < 0.01 * H * W for m in masks):
            continue
        if len(masks) == 2 and not 0.10 <= (masks[0] & masks[1]).sum() / masks[1].sum() <= 0.40:
            continue
        return layers


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--one-object", type=int, default=20, help="how many scenes have only one object")
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--out", default="data/scenes")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    for i in range(args.n):
        layers = None
        while layers is None:
            background = draw_background(rng)
            objects = [draw_object(rng) for _ in range(1 if i < args.one_object else 2)]
            layers = place(rng, [o[0] for o in objects])
        folder = Path(args.out) / f"scene_{i:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        bg = np.dstack([background, np.full((H, W), 255, np.uint8)])
        image = composite([l.astype(np.float32) / 255 for l in layers + [bg]])
        Image.fromarray((np.clip(image, 0, 1) * 255 + 0.5).astype(np.uint8)).save(folder / "image.png")
        Image.fromarray(background).save(folder / "bg.png")
        for k, layer in enumerate(layers):
            Image.fromarray(layer).save(folder / f"fg_{k}.png")
        (folder / "objects.json").write_text(json.dumps([o[1] for o in objects]))
    print(f"wrote {args.n} scenes to {args.out}")
