"""Image -> stack of RGBA layers, ordered from near to far. The last layer is always the background."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage.morphology import convex_hull_image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from segment import DEVICE, DrawingSegmenter, PhotoOrDrawing, PhotoSegmenter

LAMA_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"


def grow(mask, pixels):
    return cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=pixels) > 0


class Depth:
    """Depth Anything V2. Larger values are closer to the camera."""

    def __init__(self, name="depth-anything/Depth-Anything-V2-Large-hf"):
        self.processor = AutoImageProcessor.from_pretrained(name)
        self.model = AutoModelForDepthEstimation.from_pretrained(name, torch_dtype=torch.float16).to(DEVICE).eval()

    @torch.no_grad()
    def __call__(self, image):
        pixels = self.processor(images=image, return_tensors="pt")["pixel_values"].to(DEVICE).half()
        depth = self.model(pixels).predicted_depth.float()
        return F.interpolate(depth[:, None], size=image.shape[:2], mode="bicubic", align_corners=False)[0, 0].cpu().numpy()


class LaMa:
    """LaMa inpainting: fills the pixels inside `hole`."""

    def __init__(self):
        path = Path(torch.hub.get_dir()) / "checkpoints" / "big-lama.pt"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(LAMA_URL, str(path))
        self.model = torch.jit.load(str(path), map_location=DEVICE).eval()

    @torch.no_grad()
    def __call__(self, image, hole):
        if not hole.any():
            return image
        h, w = hole.shape
        pad = ((0, -h % 8), (0, -w % 8))                                      # the network needs multiples of 8
        img = np.pad(image, (*pad, (0, 0)), mode="reflect").astype(np.float32) / 255
        mask = np.pad(hole, pad).astype(np.float32)
        out = self.model(torch.from_numpy(img).permute(2, 0, 1)[None].to(DEVICE), torch.from_numpy(mask)[None, None].to(DEVICE))
        out = out[0].permute(1, 2, 0).cpu().numpy()[:h, :w]
        return np.where(hole[..., None], np.clip(out * 255, 0, 255).astype(np.uint8), image)


def order_by_depth(masks, depth, band=5, min_pixels=20):
    """Sort objects from near to far.

    If two objects touch, compare the depth only in a thin band along their shared border, because that is where one
    really covers the other. If they do not touch, compare the median depth of the whole objects (half a vote).
    Then repeatedly pick the object with the most votes for being in front, which also handles cycles.
    """
    n = len(masks)
    grown = [grow(m, band) for m in masks]
    median = [np.median(depth[m]) for m in masks]
    votes = np.zeros((n, n))                                                  # votes[i, j]: i is in front of j
    for i in range(n):
        for j in range(i + 1, n):
            border_i, border_j = masks[i] & grown[j], masks[j] & grown[i]
            if min(border_i.sum(), border_j.sum()) >= min_pixels:
                i_in_front, weight = np.median(depth[border_i]) > np.median(depth[border_j]), 1.0
            else:
                i_in_front, weight = median[i] > median[j], 0.5
            votes[(i, j) if i_in_front else (j, i)] = weight
    left, order = list(range(n)), []
    while left:
        front = max(left, key=lambda i: (sum(votes[i, j] - votes[j, i] for j in left), median[i]))
        order.append(front)
        left.remove(front)
    return order


def soft_edges(image, masks, background, width=2):
    """Soft alpha in a thin ring around the objects.

    An edge pixel is a mix: image = alpha * object + (1 - alpha) * background. The inpainted background is known and
    the object colour is taken from just inside the mask, so alpha can be solved. The object colour is then corrected
    so that the layers still add up to the input image. Returns (ring, object index, alpha, colour).
    """
    h, w = image.shape[:2]
    img, bg = image.astype(np.float32) / 255, background.astype(np.float32) / 255
    union = np.any(masks, axis=0)
    ring = grow(union, width) & ~union
    owner_map = np.full((h, w), -1)
    for i, m in enumerate(masks):
        owner_map[m] = i
    # nearest object pixel of every ring pixel, then two pixels further inside if that is still the same object
    _, (near_y, near_x) = distance_transform_edt(~union, return_indices=True)
    y, x = np.nonzero(ring)
    near_y, near_x = near_y[ring], near_x[ring]
    owner = owner_map[near_y, near_x]
    in_y = np.clip(near_y + 2 * np.sign(near_y - y), 0, h - 1)
    in_x = np.clip(near_x + 2 * np.sign(near_x - x), 0, w - 1)
    inside = owner_map[in_y, in_x] == owner
    obj = img[np.where(inside, in_y, near_y), np.where(inside, in_x, near_x)]
    c, b = img[ring], bg[ring]
    alpha = np.clip(((c - b) * (obj - b)).sum(-1) / np.maximum(((obj - b) ** 2).sum(-1), 1e-4), 0, 1)
    # smallest alpha for which the corrected colour stays between 0 and 1
    lowest = np.where(c > b, (c - b) / np.maximum(1 - b, 1e-6), (b - c) / np.maximum(b, 1e-6)).max(-1)
    alpha = np.ceil(np.maximum(alpha, np.clip(lowest, 0, 1)) * 255 - 1e-4) / 255
    colour = np.clip((c - (1 - alpha[:, None]) * b) / np.maximum(alpha[:, None], 1e-6), 0, 1)
    return ring, owner, (alpha * 255 + 0.5).astype(np.uint8), (colour * 255 + 0.5).astype(np.uint8)


class LayerPipeline:
    """version="first": detector threshold 0.30, hard edges. version="final": second look and soft edges."""

    def __init__(self, version="final"):
        self.final = version == "final"
        self.router = PhotoOrDrawing()
        self.segmenters = {"photo": PhotoSegmenter(), "drawing": DrawingSegmenter(second_look=self.final)}
        self.depth, self.inpaint = Depth(), LaMa()

    def __call__(self, image):
        style = self.router(image)
        objects = [o for o in self.segmenters[style](image) if o[0].mean() >= 0.002]     # tiny things stay in the background
        depth = self.depth(image)
        order = order_by_depth([o[0] for o in objects], depth)
        objects = [objects[i] for i in order]
        masks = [o[0] for o in objects]

        layers = []
        covered = np.zeros(image.shape[:2], bool)                             # everything in front of the current object
        for mask, label, score in objects:
            rgba = np.dstack([image * mask[..., None], mask * np.uint8(255)])
            # hidden part of the object: inside its convex hull, but covered by something nearer
            hidden = convex_hull_image(mask) & covered & ~mask
            if hidden.any():
                rgba[hidden, :3] = self.inpaint(image, grow(hidden, 2))[hidden]
                rgba[hidden, 3] = 255
            covered |= mask
            layers.append(dict(rgba=rgba, label=label, score=score))

        # background: remove all objects and fill the holes, but keep every pixel that was visible
        filled = self.inpaint(image, grow(covered, 5))
        if self.final and masks:
            ring, owner, alpha, colour = soft_edges(image, masks, filled)
            y, x = np.nonzero(ring)
            for i, layer in enumerate(layers):
                mine = owner == i
                layer["rgba"][y[mine], x[mine]] = np.column_stack([colour[mine], alpha[mine]])
            covered = covered | ring
        background = np.where(covered[..., None], filled, image)
        layers.append(dict(rgba=np.dstack([background, np.full(image.shape[:2], 255, np.uint8)]), label="background", score=1.0))
        return layers, style


def load_image(path, max_side=1024):
    image = np.array(Image.open(path).convert("RGB"))
    scale = max_side / max(image.shape[:2])
    if scale < 1:
        h, w = image.shape[:2]
        image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return image


def save_layers(layers, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for i, layer in enumerate(layers):
        Image.fromarray(layer["rgba"]).save(folder / f"layer_{i:02d}.png")
    info = [dict(file=f"layer_{i:02d}.png", label=l["label"], score=round(l["score"], 3)) for i, l in enumerate(layers)]
    (folder / "layers.json").write_text(json.dumps(info, indent=1))


def load_layers(folder):
    """Layers as float arrays in [0, 1], near to far."""
    folder = Path(folder)
    names = [l["file"] for l in json.loads((folder / "layers.json").read_text())]
    return [np.asarray(Image.open(folder / n).convert("RGBA"), np.float32) / 255 for n in names]
