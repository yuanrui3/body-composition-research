"""Check the installed v6 CLI against freshly decoded local studio observations.

Keep outcomes internal. Scoring a training recording checks wiring only.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image

import anatomy
import capture
import guard
import media
import studio


def cli(path, *flags):
    result = subprocess.run([sys.executable, '-B', str(Path(__file__).with_name('predict.py')),
                             str(path), *flags], capture_output=True)
    if result.returncode != 0 or path.name.encode() in result.stdout:
        raise ValueError('CLI failed or exposed input path')
    return json.loads(result.stdout)


def verify(source, cache):
    items = studio.listing(cache, source)
    matched = studio.cohort(source)
    passed, declined = False, False
    for item in items:
        key, movie, _ = item
        if key not in matched:
            continue
        profiles, qc = anatomy.pool([anatomy.assess(obs) for obs in capture.read(item)])
        if 'video' not in profiles and not declined:
            out = cli(movie, '--research', '--studio')
            if (out['status'] != 'withheld' or 'outputs' in out or out['reasons'] != qc['reasons']
                    or out['diagnostics']['sampled'] != qc['sampled']):
                raise ValueError('Video refusal mismatch')
            declined = True
        elif 'video' in profiles and not passed:
            metadata = [matched[key][k] for k in ('age', 'female', 'h', 'w')]
            targets = {mode: guard.infer(profiles[mode], mode, research=True, studio=True)
                       for mode in ['video', 'photo']}
            if not all(t['status'] == 'research_only' for t in targets.values()):
                continue
            for mode in targets:
                adjusted = guard.infer(profiles[mode], mode, metadata=metadata,
                                       research=True, studio=True)
                if adjusted['status'] != 'research_only':
                    raise ValueError('Adjusted model failed the in-sample wiring check')
            out = cli(movie, '--research', '--studio', '--details')
            if (out.get('outputs') != targets['video']['outputs'] or
                    any(out['diagnostics'][k] != qc[k] for k in ['sampled', 'usable', 'retained', 'best_frame'])
                    or len(out['diagnostics']['views']) != qc['sampled']):
                raise ValueError('Independent video replay mismatch')
            with TemporaryDirectory(dir=cache) as folder:
                png = Path(folder)/'frame.png'
                for i, rgb in enumerate(media.frames(movie)):
                    if i == qc['best_frame']:
                        Image.fromarray(rgb).save(png)
                        break
                tested = cli(png, '--research', '--studio')
                if tested.get('outputs') != targets['photo']['outputs']:
                    raise ValueError('Independent frame replay mismatch')
                if cli(png)['status'] != 'quality_check_only':
                    raise ValueError('Default mode mismatch')
            passed = True
        if passed and declined:
            return dict(real_video_cli=True, rejected_video_cli=True, selected_png_cli=True,
                        adjusted_models=True, default_abstention=True,
                        purpose='In-sample wiring check only. Accuracy uses held-out participants.')
    raise ValueError('Insufficient cases for replay')


if __name__ == '__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('cache', type=Path)
    args = p.parse_args()
    print(json.dumps(verify(args.source, args.cache), indent=2))
