"""Build a rounded study summary from private reports. Never export folds or case data."""
import json
from pathlib import Path

CACHE = Path(__file__).resolve().parents[1] / 'rerun_v27'


def summary(initial, study, replay):
    def metric(row):
        if row['n'] < 10:
            raise ValueError('Insufficient aggregate support')
        return dict(n=row['n'], mae=round(row['mae'], 2))

    def comparison(key):
        before, after = (metric(replay[k][key]) for k in ('common26', 'common27'))
        if before['n'] != after['n']:
            raise ValueError('Different denominators')
        return dict(n=before['n'], v26=before['mae'], v27=after['mae'])

    def interval(key):
        row = replay['paired'][key]
        if row['n'] < 10:
            raise ValueError('Insufficient pairs')
        return dict(n=row['n'], **{k: round(row[k], 2) for k in ('change', 'low', 'high')})

    def counts(key):
        return {k: field[key][k] for k in ('native', 'resized', 'both')}

    field = study['ara']
    cases = study['cases']
    full = cases['full']['all']
    gaps = replay['matched_pairs']
    if not (study['n'] == initial['n'] == replay['offered'] == 106 and
            full['mae'] == replay['v27']['all']['mae'] and field['n'] == 299):
        raise ValueError('Unexpected study cohort')
    return dict(
        studio=dict(
            offered=study['n'],
            supported=dict(v26=replay['v26']['all']['n'], v27=full['n'], lost=replay['lost']),
            shared_mae=comparison('all'), lean_women_mae=comparison('lean'),
            additional_mae=metric(replay['gained']['all']),
            pair_gap=dict(n=gaps['n'], v26=round(gaps['v26'], 2), v27=round(gaps['v27'], 2)),
            differences={k: interval(k) for k in ('mae', 'gap', 'set_minus_first_mae')},
            first_fit=metric(initial['cases']['full']['all']),
            v27={k: metric(cases[k]['all']) for k in ('full', 'single', 'upper', 'complement', 'disjoint')},
            both_partial_views=study['both_partial_views'],
            training_mean_mae=round(full['constant'], 2),
            band_coverage_pct=round(100*full['in_band'], 1),
            mean_half_width=round(full['half_width'], 2)),
        field=dict(
            offered=field['n'],
            v26_inputs=counts('v26_inputs'), v26_appearance=counts('v26_torso_similarity'),
            v27_candidates=counts('v27_eligible'),
            combined=field['native_tiers']['combined'], upper=field['native_tiers']['upper'],
            common_evidence=field['common_evidence'],
            source_auc={k: round(field['source_upper_'+k]['within_fold_auc'], 2)
                        for k in ('rgb', 'geometry')}))


if __name__ == '__main__':
    reports = [json.loads((CACHE / name).read_text())
               for name in ('initial_results.json', 'results.json', 'resolution_results.json')]
    print(json.dumps(summary(*reports), indent=2, allow_nan=False))
