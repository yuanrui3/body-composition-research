"""Aggregate, private study tables. No subject keys or prediction vectors."""
from anatomy import FAILURES

LABELS = {'v5': 'v5 clothing', 'v5_crop': 'v5 silhouette', 'photo': 'v6 selected frame',
          'video': 'v6 video', 'mean': 'Training mean', 'meta': 'Measurements',
          'vein_score': 'vessel', 'muscle_score': 'shading'}


def label(name):
    if name.startswith('meta_'):
        return 'Measurements + ' + label(name[5:])
    return ' + '.join(LABELS[k] for k in name.split('+'))


def change(rec):
    d = rec['delta_mae']
    low, high = d['ci95']
    return f"{d['mean']:+.3f} [{low:+.3f}, {high:+.3f}]"


def number(rec, key):
    return '—' if not rec else f"{rec[key]:.3f}"


def render(report):
    cohort = report['coverage']
    total = cohort['matched']
    video = report['video_coverage']['all']
    paired = report['video_coverage']['matched']
    lines = [
        '# Studio evaluation', '',
        f"Of {video['clips']} clips, {total} had complete matched adult references. "
        f"Those adults supplied {paired['selected']} usable single frames and "
        f"{paired['videos']} usable videos. No frame or participant was counted twice within a fit.", '',
        'All errors are percentage points against Tanita MC-980 BIA. MAE is mean absolute error. '
        'P90 is the 90th percentile of absolute error. Bias is prediction minus reference. '
        'The rightmost columns apply the fitted feature and output bounds inside each held-out fold.', '',
        '## Standalone cross-validation', '',
        '| Input | Eligible | MAE | P90 | Bias | In range | In-range MAE | In-range P90 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key, row in report['models'].items():
        if 'cv' not in row:
            continue
        cv = row['cv']
        lines.append(f"| {label(key)} | {row['n']}/{total} | {cv['mae']:.3f} | {cv['p90']:.3f} | "
                     f"{cv['bias']['mean']:+.3f} | {row['supported_n']}/{total} | "
                     f"{number(row['supported_cv'], 'mae')} | {number(row['supported_cv'], 'p90')} |")
    for cues in [False, True]:
        lines.extend(['', '## Arm cue comparisons' if cues else '## Matched comparisons', '',
                      'Negative change favors the candidate. Both fits use the same participants and '
                      'the original five folds. Brackets give 95% paired bootstrap intervals from '
                      '4,000 resamples of fixed held-out errors. The final column restricts to people '
                      'passing both models’ training-fold range checks.', '',
                      '| Candidate | Baseline | People | MAE | Baseline MAE | Change [95% interval] | Both in range, change |',
                      '|---|---|---:|---:|---:|---:|---:|'])
        for rec in report['comparisons'].values():
            if ('+' in rec['candidate']) != cues:
                continue
            name, base = label(rec['candidate']), label(rec['baseline'])
            if rec['status'] != 'evaluated':
                lines.append(f"| {name} | {base} | {rec['n']} | — | — | Insufficient coverage | — |")
                continue
            common = rec['supported_common']
            gated = f"{common['n']}, {change(common)}" if common['n'] else '—'
            lines.append(f"| {name} | {base} | {rec['n']} | {rec['candidate_error']['mae']:.3f} | "
                         f"{rec['baseline_error']['mae']:.3f} | {change(rec)} | {gated} |")
    lines.extend(['', 'Shading measures optical structure on arm strips. The frozen vessel detector '
                  'learned from two people. Neither cue enters the fitted inference models. Facial '
                  'geometry has zero paired observations because studio faces are obscured.', '',
                  '## Error by recorded survey response', '',
                  'Only supplied survey categories are used. Errors require at least 15 observations '
                  'in that group. No race or ethnicity field was available.', '',
                  '| Input | Reported group | Eligible | MAE | Bias [95% interval] | In range | In-range MAE |',
                  '|---|---|---:|---:|---:|---:|---:|'])
    for key, rec in report['models'].items():
        if not rec.get('cv'):
            continue
        for group, part in rec['by_recorded_sex'].items():
            bias = '—'
            if 'cv' in part:
                b = part['cv']['bias']
                low, high = b['ci95']
                bias = f"{b['mean']:+.2f} [{low:+.2f}, {high:+.2f}]"
            lines.append(f"| {label(key)} | {group} | {part['n']}/{part['matched']} | "
                         f"{number(part.get('cv'), 'mae')} | {bias} | {part['supported_n']}/{part['matched']} | "
                         f"{number(part.get('supported_cv'), 'mae')} |")
    lines.extend(['', '## Video quality checks', '',
                  '| Population | Clips | Frames sampled | Frames usable | Selected frames | Videos usable |',
                  '|---|---:|---:|---:|---:|---:|'])
    for key, rec in [('All recordings', video), ('Matched adults', paired)]:
        lines.append(f"| {key} | {rec['clips']} | {rec['sampled']} | {rec['usable']} | "
                     f"{rec['selected']} | {rec['videos']} |")
    lines.extend(['', 'A frame can have several rejection reasons. Counts include all recordings.', '',
                  '| Rejection | Frames | Clips |', '|---|---:|---:|'])
    for key, reason in FAILURES.items():
        a, b = video['frame_rejections'].get(key, 0), video['clip_rejections'].get(key, 0)
        if a or b:
            lines.append(f'| {reason} | {a} | {b} |')
    lines.extend(['', 'The photo model uses the highest-ranked eligible frame from each real recording. '
                  'The video model uses the median of consistent frontal frames. Sampling and selection '
                  'differ from v5. These are pipeline comparisons on one studio cohort. They do not '
                  'isolate a causal effect of segmentation. Intervals omit model refitting and '
                  'multiple-comparison adjustment.'])
    return '\n'.join(lines) + '\n'
