"""Build an offline evaluator from an explicit list, excluding all local study input."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
FILES = (
    'requirements.txt', 'v6/graph.py', 'v6/make_onnx.py', 'v6/pose_rebuild.md',
    'v6/media.py', 'v6/localpose.py', 'v6/anatomy.py', 'v6/portrait.py',
    'v6/fusion.py', 'v6/field.py', 'v6/guard.py', 'v6/results/portrait_weights.json',
    'v7/geometry.py', 'v8/auxiliary.py', 'v8/views.py', 'v9/regions.py', 'v9/external.py',
    'v10/change/change.py', 'v10/change/mosaic.py', 'v10/change/test_mosaic.py',
    'v10/change/METABOLICMOSAIC.md',
)


def build(out):
    members = {}
    for name in FILES:
        path = ROOT/name
        if path.resolve() != path or not path.is_file():
            raise ValueError('Expected local source files only')
        key = 'README.md' if name.endswith('METABOLICMOSAIC.md') else name
        members[key] = path.read_bytes()
    members['SHA256SUMS'] = ''.join(f'{sha256(data).hexdigest()}  {k}\n'
                                   for k, data in members.items()).encode()
    with ZipFile(out, 'x') as archive:
        for key, data in members.items():
            archive.writestr(ZipInfo(key), data, compress_type=ZIP_DEFLATED)
    with ZipFile(out) as archive:
        if archive.testzip() or set(archive.namelist()) != set(members):
            raise ValueError('Archive verification failed')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    build(parser.parse_args().out)
