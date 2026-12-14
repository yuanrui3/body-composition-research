"""Independent image geometry audit. No body-fat data or participant identifiers."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import capture
import field_study
import media
import partial
import lower


def inspect(path):
    image = media.photo(path)
    row = capture.measure(image, field_study.detector())
    torso = row['contour'] is not None
    hip, thigh = [row['lower'][k] is not None for k in lower.REGIONS]
    return dict(torso=torso, hip=hip, thigh=thigh, both=hip and thigh,
                all_three=torso and hip and thigh, digest=sha256(image.tobytes()).digest())


def summarize(rows):
    return dict(n=len(rows), **{k: sum(int(x[k]) for x in rows)
                               for k in ('torso', 'hip', 'thigh', 'both', 'all_three')})


def run():
    people = sorted(partial.IMAGES.glob('*.jpg'), key=lambda p: sha256(b'partial-v7/'+p.read_bytes()).digest())
    directory = capture.HERE.parent/'samples/external/unidata'
    other = sorted(directory.glob('*/front_img.png'))+sorted(directory.glob('*/side_img.png'))
    if len(people) != 299 or len(other) != 12:
        raise ValueError('Unexpected geometry sample')
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(inspect, people+other))
    if len({r['digest'] for r in rows}) != len(rows):
        raise ValueError('Repeated inputs')
    return dict(scope='Independent geometry only, before numerical support checks',
                ara=summarize(rows[:299]), development=summarize(rows[:150]),
                held_out=summarize(rows[150:299]), unidata_front=summarize(rows[299:305]),
                unidata_side=summarize(rows[305:]))


if __name__ == '__main__':
    results = run()
    path = capture.HERE/'results/coverage.json'
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(results, indent=2)+'\n')
    print(results)
