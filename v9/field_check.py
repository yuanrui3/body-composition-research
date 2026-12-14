"""Aggregate geometry coverage on ARA images without outcome labels."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import regions
import field_study
import media
import partial


def inspect(path):
    rgb = media.photo(path)
    row = regions.measure(rgb,field_study.detector())
    full = row['contour'] is not None and row['portrait'] is not None
    n = regions.count(row['partial'])
    return dict(complete=full, native=row['native_count']>=2, partial=n>=2,
                lower=all(v is not None for v in row['partial'][3:]), key=sha256(rgb.tobytes()).digest())


def summarize(rows):
    return dict(n=len(rows), **{k:sum(int(x[k]) for x in rows)
                               for k in ('complete','native','partial','lower')})


def run():
    a = sorted(partial.IMAGES.glob('*.jpg'),key=lambda p: sha256(b'partial-v7/'+p.read_bytes()).digest())
    if len(a)!=299:
        raise ValueError('Unexpected geometry sample')
    with ProcessPoolExecutor(2) as pool:
        results = list(pool.map(inspect,a))
    if len({r['key'] for r in results})!=len(results):
        raise ValueError('Repeated pixels')
    return dict(scope='Image geometry only. No body-fat references.',ara=summarize(results),
                development=summarize(results[:150]),held_out=summarize(results[150:]))


if __name__=='__main__':
    out=Path(__file__).parent/'results'/'field_check.json'
    data=run()
    out.write_text(json.dumps(data,indent=2)+'\n')
    print(data)
