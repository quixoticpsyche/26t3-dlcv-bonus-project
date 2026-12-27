"""Simple edits on a layer stack (list of float RGBA arrays, near to far)."""
import numpy as np


def composite(layers, order=None):
    """Put the layers on top of each other, from far to near."""
    order = range(len(layers)) if order is None else order
    out = np.zeros((*layers[0].shape[:2], 3), np.float32)
    for i in reversed(list(order)):
        alpha = layers[i][..., 3:]
        out = layers[i][..., :3] * alpha + out * (1 - alpha)
    return out


def shift(layer, dx):
    """Move a layer sideways by dx pixels."""
    out = np.zeros_like(layer)
    if dx >= 0:
        out[:, dx:] = layer[:, :layer.shape[1] - dx]
    else:
        out[:, :dx] = layer[:, -dx:]
    return out


def remove(layers, k):
    return composite(layers, [i for i in range(len(layers)) if i != k])


def move(layers, k, dx):
    return composite([shift(layer, dx) if i == k else layer for i, layer in enumerate(layers)])


def swap(layers, a, b):
    order = list(range(len(layers)))
    order[a], order[b] = order[b], order[a]
    return composite(layers, order)


def parallax(layers, amount=0.03, frames=36):
    """Camera moves left and right: near layers move more than far layers, the background stays still."""
    width, n = layers[0].shape[1], max(len(layers) - 1, 1)
    images = []
    for t in range(frames):
        dx = amount * width * np.sin(2 * np.pi * t / frames)
        images.append(composite([shift(l, round(dx * (1 - i / n))) for i, l in enumerate(layers)]))
    return images
