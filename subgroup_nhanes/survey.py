"""Offline NHANES survey reader and fixed historical ridge comparator.

Use the twelve checksum-verified, public-use NHANES survey tables specified in
README.md. Keep all respondent-level data local. Only aggregate results are
written by the analysis programs.
"""
import csv
import hashlib
import io
import lzma
import math
from pathlib import Path

import numpy as np

# Counts for all ages from CDC DXDTOPF codebooks (total rows, nonmissing)
COUNTS = {'G': (5692, 4521), 'H': (6033, 5056), 'I': (5780, 4598), 'J': (5114, 3658)}
HASHES = {'BMX_G': 'b6fa0b5797b38822df0f1f3f5499f4451f52e65d6c402ebe200aa163ef2096e6',
 'BMX_H': '8b0cc53904526563fb13b1bb4c80c380bb1c8ffd7c137681ff3a712cadc02365',
 'BMX_I': '56278c14a51d8b6093cf17528285b7ad1c320603196965fda0ce404687a47cee',
 'BMX_J': '4f3f4fd85983231ba0188f8b646f77eebd5010d395cab2206f7f24281349b6b6',
 'DEMO_G': 'fc8043b0c94f68e0563c4683fb9f319455713289a42847c240b9bfa84c27c72c',
 'DEMO_H': '7735f97a377bae2217e59afdd3f057c25e6ebcbb1fa89967b782b83ab8ccaaf3',
 'DEMO_I': '15f292fb7978f7a84200987fc68e3358151d53654b7998e39df14d7e096b8a7b',
 'DEMO_J': '0b33b9726aede3b5f0ed923e82ac63ea7f4fe5ba61768603faf380e063e668dc',
 'DXX_G': '407d2663e076f90d42c849bd3fac5a2caa9f80610048e5fbb809d4edc93573ae',
 'DXX_H': 'b4dabcd821b1078c77eaafa216ecfefeb08c52f1356f9d653559cf909fd8afb6',
 'DXX_I': 'c259d8a781b3f41cf27ab28b629ec70585740f59048d32a66a952c3408fb089f',
 'DXX_J': '8d1e0121a5b64d35b8e0410594b080549a9f9ad915dd9eaf578f4a3e7cca28cf'}


def fetch(table, source):
    if table not in HASHES:
        raise ValueError('Unexpected survey table')
    data = (Path(source) / (table + '.csv.xz')).read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[table]:
        raise ValueError(f'Unexpected input bytes for {table}')
    with lzma.open(io.BytesIO(data), 'rt', encoding='utf-8', newline='') as f:
        records = {}
        for row in csv.DictReader(f):
            seq = float(row['SEQN'])
            if not seq.is_integer():
                raise ValueError('Invalid SEQN')
            key = int(seq)
            if key in records:
                raise ValueError(f'Duplicate SEQN within {table}')
            records[key] = row
    return records


def positive(v):
    if v in ('', 'NA', None):
        return False
    return math.isfinite(float(v)) and float(v) > 0


def process(source, audit=False):
    seen = set()
    for cycle, letter in zip([2011, 2013, 2015, 2017], 'GHIJ'):
        demo, bmx, dxx = (fetch(f'{base}_{letter}', source) for base in ('DEMO', 'BMX', 'DXX'))
        nonmissing = sum(positive(v['DXDTOPF']) for v in dxx.values())
        if (len(dxx), nonmissing) != COUNTS[letter]:
            raise ValueError(f'DXA coverage mismatch for {cycle}')
        eligible = count = with_sad = women = 0
        for key, scan in sorted(dxx.items()):
            d = demo[key]
            age = int(d['RIDAGEYR'])
            if age < 18 or age > 59 or d['RIAGENDR'] not in ('1', '2'):
                continue
            eligible += 1
            if scan['DXAEXSTS'] != '1' or not positive(scan['DXDTOPF']):
                continue
            b = bmx.get(key, {})
            core = [b.get(n) for n in ('BMXHT', 'BMXWT', 'BMXWAIST')]
            if not all(map(positive, core)):
                continue
            # SAD is optional. It was absent in 2017–2018 and occasionally
            # missing in the earlier cycles. Do not infer it from waist.
            sad = b.get('BMDAVSAD')
            if not positive(sad):
                sad = ''
            if key in seen:
                raise ValueError('Repeated SEQN across survey cycles')
            seen.add(key)
            count += 1
            with_sad += int(bool(sad))
            female = int(d['RIAGENDR'] == '2')
            women += female
            row = (cycle, age, female, *core, sad, scan['DXDTOPF'])
            if audit:
                row += tuple(d[field] for field in ('RIDRETH3', 'SDMVSTRA', 'SDMVPSU'))
            yield row
        print(f'{cycle}–{cycle+1}   adult DXA records {eligible}   retained {count}   female {women}   with SAD {with_sad}')


GROUPS = {
    1: 'Mexican American', 2: 'Other Hispanic', 3: 'Non-Hispanic White',
    4: 'Non-Hispanic Black', 6: 'Non-Hispanic Asian', 7: 'Other, including multiracial'
}


def error(x, y, test):
    """Ridge with unpenalized intercept, standardized only in the training cycles."""
    train = x[~test]
    z = (x - train.mean(0)) / train.std(0)
    y0 = y[~test].mean()
    a = z[~test]
    beta = np.linalg.solve(a.T @ a + 0.03 * len(a) * np.eye(a.shape[1]),
                           a.T @ (y[~test] - y0))
    return y0 + z[test] @ beta - y[test]
