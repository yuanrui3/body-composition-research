"""Untrained visible-light vessel candidate detector. No inference about adiposity."""
import numpy as np
from scipy import ndimage as ndi


def _valid(rgb):
    x = np.asarray(rgb)
    if x.ndim != 3 or x.shape[2] != 3 or x.dtype != np.uint8:
        return 'expected_uint8_RGB'
    if min(x.shape[:2]) < 28:
        return 'too_small'
    if (x.max(2) < 14).mean() > .25 or (x.min(2) > 246).mean() > .25:
        return 'exposure_or_background'
    if np.std(x.astype(float), axis=(0, 1)).max() < 1.2:
        return 'insufficient_contrast'
    if np.percentile(np.ptp(x.astype(float), axis=2), 95) < 3:
        return 'missing_colour'
    return None


def _ridge(signal, sigma):
    """Elongated, positive curvature in log contrast. Penalize blobs."""
    # signal is log reflectance. The dark center of a putative vessel
    # has a positive second derivative in its transverse direction.
    def D(order):
        return ndi.gaussian_filter(signal, sigma, order=order, mode='reflect') * sigma**2
    a, b, c = D((2, 0)), D((0, 2)), D((1, 1))
    gap = np.hypot(a - b, 2*c)
    major = np.maximum(.5*(a + b + gap), 0.)
    minor = .5*(a + b - gap)
    return np.maximum(major - np.abs(minor), 0.)


def response(rgb):
    """Internal, unitless per-pixel response. Arrays never enter exported results."""
    r,g,b = np.moveaxis(np.asarray(rgb, np.float64), -1, 0)
    r,g,b = np.log(r + 8.),np.log(g + 8.),np.log(b + 8.)
    # Red decreases relative to green/blue for many superficial veins.
    # Partial cancellation discounts common-mode shading but retains dark ridges.
    chroma = r - .52*g - .28*b
    size = min(r.shape)
    base = max(1., size / 180.)
    scales = [base, 1.8*base, 3.2*base]
    readings = [_ridge(chroma, s) for s in scales]
    score = np.maximum.reduce(readings)
    # Require support over a neighbourhood rather than a single outlier.
    return ndi.gaussian_filter(score, .75*base)


def features(rgb):
    """Input an isolated, exposed limb crop. Return JSON-ready QC and contrast."""
    reason = _valid(rgb)
    if reason:
        return dict(vein_score=None, reason=reason)
    m = response(rgb)
    pad = max(3, int(round(.05 * min(m.shape))))
    inside = m[pad:-pad,pad:-pad]
    return dict(vein_score=float(np.percentile(inside, 95)),
                median_response=float(np.median(inside)),
                pixels=int(inside.size), units='log_contrast', reason=None)
