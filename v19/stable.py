"""V19 experimental framing normalization. One real frame gives at most one embedding."""
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ('v18', 'v6')]
import rgb18
import media

# Additional headroom as a fraction of the visible height.
MARGINS = (0., .05, .10, .125, .15, .20, .25)
PORTRAIT_MARGINS = tuple(i / 80 for i in range(21))


def content_box(rgb):
    """Remove only exact black/white exterior bars. Never threshold dark clothing."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Expected uint8 RGB')
    if min(rgb.shape[:2]) < 2:
        return None
    lo = rgb.min(axis=2)
    hi = rgb.max(axis=2)
    active = (hi > 0) & (lo < 255)
    if not active.any():
        return None
    # Conserve mixed black-and-white rows, including binary masks and graphics.
    def edges(a, b):
        return np.flatnonzero((a > 0) & (b < 255))
    ys = edges(hi.max(1), lo.min(1))
    xs = edges(hi.max(0), lo.min(0))
    return int(xs[0]), int(ys[0]), int(xs[-1]+1), int(ys[-1]+1)


def consensus(valid):
    """Reject inconsistent cores and estimate the shared joints and mask."""
    if len(valid) < 2:
        return None
    joints = np.stack([d[0] for d in valid])
    core = joints[:, [11, 12, 23, 24], :2]
    mid = np.median(core, axis=0)
    length = np.linalg.norm(mid[:2].mean(0)-mid[2:].mean(0))
    if length < 70 or np.max(np.linalg.norm(core-mid, axis=2)) > .20*length:
        return None
    return (np.median(joints, axis=0), np.median([d[1] for d in valid], axis=0),
            min(d[2] for d in valid), min(d[3] for d in valid))


def detect(img, pose, stable=True):
    good = []
    h = img.shape[0]
    steps = PORTRAIT_MARGINS if h > img.shape[1] else MARGINS
    for pad in dict.fromkeys(round(h*f) for f in (steps if stable else (0.,))):
        frame = cv2.copyMakeBorder(img,pad,0,0,0,cv2.BORDER_CONSTANT) if pad else img
        d = pose.infer(frame)
        if pose.det.ambiguous:
            return None, 'ambiguous', len(good)
        if d is None:
            continue
        k, m, s, c = d
        k = k.copy()
        k[:,1] -= pad
        aligned = k, m[pad:], s, c
        if np.isfinite([s,c]).all() and np.isfinite(m).all() and rgb18.crop(img, aligned) is not None:
            good.append(aligned)
    if not stable:
        return (good[0], 'ok', 1) if good else (None, 'pose_or_crop', 0)
    d = consensus(good)
    if d is None:
        return None, 'few_poses' if len(good)<2 else 'disagreement', len(good)
    return d, 'ok', len(good)


def feature(rgb, pose, net, *, stable=True, native=None):
    """Optionally align a 4x source to its paired detector frame."""
    box = content_box(rgb) if stable else (0, 0, rgb.shape[1], rgb.shape[0])
    if box is None:
        return None, 'blank', 0
    x, y, u, v = box
    img = np.ascontiguousarray(rgb[y:v,x:u])
    d, status, count = detect(img, pose, stable)
    if d is None:
        return None, status, count
    patch = rgb18.crop(img, d)
    if native is not None and patch is not None:
        if native.shape != (4*rgb.shape[0],4*rgb.shape[1],3):
            raise ValueError('Native frame must be exactly 4x')
        full = native[4*y:4*v,4*x:4*u]
        k, m, s, c = d
        k = k.copy()
        k[:,:2] *= 4
        patch = rgb18.crop(full, (k, cv2.resize(m, full.shape[1::-1]), s, c))
    if patch is None:
        return None, 'crop', count
    return rgb18.embed(net, patch), 'ok', count


def compare(w, frames):
    """Each entry is one physical capture, never a padding trial."""
    return rgb18.compare(w, [f for f in frames if f is not None])
