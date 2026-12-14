"""Measure v7 features plus label-free quality and pose descriptors for set models."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'v7'))
import geometry
import field
import media
import portrait


def describe(observations):
    checked = [portrait.assess(o) for o in observations]
    row = geometry.features(observations, checked)
    if row['contour'] is None:
        return row
    # Only eligible scales. Pose is relative to the shoulder-to-hip axis, not camera yaw.
    q, pose = [], []
    for o, check in zip(observations, checked, strict=True):
        if not check['accepted'] or check['outer'] is None:
            continue
        k = o['joints']
        q.append(check['quality'])
        pose.append([k[11, 0]-k[12, 0], k[11, 1]-k[12, 1], k[23, 1]-k[24, 1],
                     k[13, 0]+k[14, 0], k[13, 1]-k[14, 1]])
    if len(q) < field.MIN_PASSES or not np.isfinite(pose).all():
        raise ValueError('Incomplete view descriptors')
    row.update(technical=float(np.median(q)), pose=np.median(pose, axis=0).tolist())
    return row


def measure(rgb, detector):
    return describe([media.observe(view, detector) for view in field.sizes(rgb)])
