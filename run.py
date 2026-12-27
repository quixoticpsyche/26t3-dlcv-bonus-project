"""Turn an image (or a folder of images) into layers.

    python run.py samples --out outputs/samples
    python run.py photo.jpg --out outputs/photo --remove 0      # also save the image without layer 0
"""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from edits import parallax, remove
from pipeline import LayerPipeline, load_image, load_layers, save_layers


def to_uint8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--version", choices=["first", "final"], default="final")
    ap.add_argument("--remove", type=int, help="also save the image without this layer")
    ap.add_argument("--gif", action="store_true", help="also save a parallax animation")
    args = ap.parse_args()

    path = Path(args.input)
    files = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    pipe = LayerPipeline(args.version)
    for f in files:
        layers, style = pipe(load_image(f))
        folder = Path(args.out) / f.stem
        save_layers(layers, folder)
        print(f"{f.name}: {style}, layers: {', '.join(l['label'] for l in layers)}")
        stack = load_layers(folder)
        if args.remove is not None:
            Image.fromarray(to_uint8(remove(stack, args.remove))).save(folder / f"without_{args.remove}.png")
        if args.gif:
            imageio.mimsave(folder / "parallax.gif", [to_uint8(x) for x in parallax(stack)], duration=1 / 24, loop=0)
