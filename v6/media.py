"""Local-only decoding, person selection and shoulder-to-hip alignment."""
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageOps

from localpose import Detector, Pose

MAX_EDGE = 960
FPS = 2
SECONDS = 30
UNIT = 160                 # grid pixels per shoulder-midpoint to hip-midpoint length
MID = 128
GRID = (2 * MID + 1, 193)
PHOTOS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp', '.bmp'}
VIDEOS = {'.mov', '.mp4', '.m4v', '.mkv', '.avi', '.webm'}


class SceneDetector(Detector):
    """Flag a second high-confidence, spatially separate detector peak."""

    def __init__(self, base):
        self.net, self.anchors = base.net, base.anchors
        self.ambiguous = False

    def forward(self, rgb):
        points, logits = super().forward(rgb)
        scores = logits.ravel()
        i = int(scores.argmax())
        centers = points[:, :2] + self.anchors
        radius = np.maximum(points[:, 2:4].mean(1), 1)
        distance = np.linalg.norm(centers - centers[i], axis=1)
        # logit(0.7). Neighboring anchors on the same detection are expected.
        self.ambiguous = bool(np.any((scores > .8473) &
                                     (distance > .65 * (radius + radius[i]))))
        return points, logits


def make_pose():
    pose = Pose()
    pose.det = SceneDetector(pose.det)
    return pose


def photo(path):
    with Image.open(path) as src:
        if getattr(src, 'n_frames', 1) != 1:
            raise ValueError('Expected a single still')
        rgb = ImageOps.exif_transpose(src).convert('RGB')
        rgb.thumbnail((MAX_EDGE, MAX_EDGE))
        return np.asarray(rgb)


def frames(path):
    """Yield bounded display-oriented RGB frames. A decode error voids the clip."""
    if not path.is_file() or path.suffix.lower() not in VIDEOS:
        raise ValueError('Expected local video')
    filt = (f'fps={FPS},scale=w=min(iw\\,{MAX_EDGE}):h=min(ih\\,{MAX_EDGE})'
            ':force_original_aspect_ratio=decrease:flags=area')
    cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-xerror', '-nostdin',
           '-threads', '2', '-filter_threads', '1', '-protocol_whitelist', 'file,pipe',
           '-format_whitelist', 'mov,matroska,webm,avi', '-i', str(path.resolve()),
           '-map', '0:v:0', '-an', '-sn', '-dn', '-t', str(SECONDS), '-vf', filt,
           '-frames:v', str(FPS * SECONDS), '-pix_fmt', 'rgb24', '-c:v', 'ppm',
           '-f', 'image2pipe', 'pipe:1']
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        stream = proc.stdout
        count = 0
        try:
            while marker := stream.readline():
                if marker.strip() != b'P6':
                    raise ValueError('Invalid frame header')
                w, h = map(int, stream.readline().split())
                if not (0 < min(w, h) <= max(w, h) <= MAX_EDGE and stream.readline().strip() == b'255'):
                    raise ValueError('Invalid frame size')
                raw = stream.read(w * h * 3)
                yield np.frombuffer(raw, np.uint8).reshape(h, w, 3)
                count += 1
            if proc.wait() or not count:
                raise ValueError('Video decode failed')
        finally:
            if proc.poll() is None:
                proc.kill()


def align(rgb, detection, ambiguous=False):
    """Keep a private fixed-size strip. x=0 on the spine, y=0 at shoulders, y=1 at hips."""
    if ambiguous:
        return dict(error='multiple_people')
    if detection is None:
        return dict(error='no_pose')
    joints, mask, det, conf = detection
    if (not np.isfinite(joints).all() or not np.isfinite(mask).all()
            or not np.isfinite([det, conf]).all()):
        return dict(error='invalid_pose')
    origin = joints[[11, 12], :2].mean(0)
    down = joints[[23, 24], :2].mean(0) - origin
    length = np.linalg.norm(down)
    if length < 48:
        return dict(error='torso_too_small')
    down /= length
    basis = np.array([[down[1], down[0]], [-down[0], down[1]]])
    xy = (joints[:, :2] - origin) @ basis / length
    k = UNIT / length
    matrix = np.c_[k * basis.T, [MID, 0] - k * (basis.T @ origin)]
    # Out-of-image pixels carry a negative sentinel and cannot become edges.
    p = cv2.warpAffine(mask, matrix, GRID, borderValue=-2)
    return dict(rgb=cv2.warpAffine(rgb, matrix, GRID),
                mask=np.rint(np.clip(p, -1, 1) * 255).astype(np.int16),
                joints=np.c_[xy, joints[:, 2:]], length=float(length),
                upright=float(down[1]), det=float(det), conf=float(conf))


def observe(rgb, pose):
    detection = pose.infer(rgb)
    return align(rgb, detection, pose.det.ambiguous)
