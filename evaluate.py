"""Edit test: do the same edit on the true layers and on the predicted layers, then compare the two images.

    python evaluate.py --version final            # run the pipeline on data/scenes and score it
    python evaluate.py --version true             # sanity check: the true layers must give zero error

Errors are mean absolute differences in [0, 1], lower is better. If the object was not found, the edit cannot be done
and the unedited image is scored, so missed objects count as errors.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from edits import composite, move, remove, shift, swap
from pipeline import LayerPipeline, load_image, load_layers, save_layers


def visible_masks(layers):
    taken, masks = np.zeros(layers[0].shape[:2], bool), []
    for layer in layers:
        m = (layer[..., 3] > 0.5) & ~taken
        masks.append(m)
        taken |= m
    return masks


def match_objects(true_masks, pred_masks):
    """Best one-to-one matching by IoU. Only pairs with IoU >= 0.5 count as found."""
    iou = np.array([[(t & p).sum() / max((t | p).sum(), 1) for p in pred_masks] for t in true_masks])
    return {i: j for i, j in zip(*linear_sum_assignment(-iou)) if iou[i, j] >= 0.5}


def error(a, b, region):
    return float(np.abs(a - b)[region].mean())


def score_scene(true, pred, image):
    """true: [front object, (rear object), background], pred: predicted layers, both near to far."""
    n = len(true) - 1
    true_masks, pred_masks = visible_masks(true)[:n], visible_masks(pred)
    match = match_objects(true_masks, pred_masks)
    front, region = match.get(0), true[0][..., 3] > 0
    scores = dict(front_found=int(front is not None))

    scores["remove"] = error(image if front is None else remove(pred, front), remove(true, 0), region)
    scores["remove_no_edit"] = error(image, remove(true, 0), region)

    dx = round(0.1 * image.shape[1])                       # move by 10% of the width, towards the rear object
    if n == 2:
        centre = [np.nonzero(l[..., 3] > 0.5)[1].mean() for l in true[:2]]
        dx = dx if centre[1] >= centre[0] else -dx
    scores["move"] = error(image if front is None else move(pred, front, dx), move(true, 0, dx),
                           region | (shift(true[0], dx)[..., 3] > 0))
    if n == 2:
        overlap = (true[0][..., 3] > 0.5) & (true[1][..., 3] > 0.5)
        both = 0 in match and 1 in match
        scores["rear_found"] = int(1 in match)
        scores["swap"] = error(swap(pred, match[0], match[1]) if both else image, swap(true, 0, 1), overlap)
    # an object is split if more than one predicted layer lies mostly inside it
    parts = [sum((p & t).sum() > 0.5 * p.sum() for p in pred_masks[:-1] if p.any()) for t in true_masks]
    scores["split"] = float(np.mean([p > 1 for p in parts]))
    return scores


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["first", "final", "true"], default="final")
    ap.add_argument("--scenes", default="data/scenes")
    ap.add_argument("--limit", type=int, help="only the last N scenes (quick test)")
    args = ap.parse_args()

    scenes = sorted(Path(args.scenes).glob("scene_*"))[-(args.limit or 0):]
    pipe = None if args.version == "true" else LayerPipeline(args.version)
    rows = []
    for scene in scenes:
        true = [np.asarray(Image.open(f).convert("RGBA"), np.float32) / 255 for f in [*sorted(scene.glob("fg_*.png")), scene / "bg.png"]]
        image = load_image(scene / "image.png")
        if pipe:
            out = Path("outputs") / args.version / scene.name
            save_layers(pipe(image)[0], out)
            pred = load_layers(out)
        else:
            pred = true
        rows.append(dict(scene=scene.name, objects=len(true) - 1, **score_scene(true, pred, image.astype(np.float32) / 255)))
        print(scene.name, f"remove error {rows[-1]['remove']:.3f}", flush=True)

    if not args.limit:
        Path("results").mkdir(exist_ok=True)
        with open(f"results/{args.version}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[-1]))
            writer.writeheader()
            writer.writerows(rows)
    for n, name in [(1, "one-object scenes"), (2, "two-object scenes")]:
        group = [r for r in rows if r["objects"] == n]
        if group:
            means = {k: np.mean([r[k] for r in group]) for k in group[0] if k not in ("scene", "objects")}
            print(f"{args.version}, {len(group)} {name}: " + ", ".join(f"{k} {v:.3f}" for k, v in means.items()))
