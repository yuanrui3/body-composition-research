"""Guarded inference using only artificial profiles and temporary weights."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import fusion
import guard


PROFILE = [.6] * 6
META = [28, 0, 180, 75]


def fixture():
    profiles = [[t] * 6 for t in (.5, .6, .7)] * 16
    metadata = [META, [27, 1, 175, 70], META, [29, 1, 190, 80]] * 12
    y = np.array([15., 20., 25.] * 16)
    models = {}
    for key in sorted(guard.MODELS):
        use_meta = key.startswith('meta_')
        fields = list(fusion.META if use_meta else ()) + list(fusion.SHAPE)
        rows = [dict(zip(fields, (m if use_meta else []) + p))
                for m, p in zip(metadata, profiles)]
        design = np.array([fusion.design(row, fields) for row in rows])
        model = fusion.fit(design, y, fields)
        model.update(kind=key.removeprefix('meta_'), cv=dict(n=len(y), mae=3., p90=6.),
                     reference_range=[15., 25.])
        models[key] = model
    return dict(schema=guard.SCHEMA, reference_method=guard.REFERENCE,
                cohort='Movement_NoFace', research_only=True, models=models)


class GuardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'mock.json'
        self.weights = fixture()

    def score(self, profile=PROFILE, kind='video', **kwargs):
        self.path.write_text(json.dumps(self.weights))
        result = guard.infer(profile, kind, research=True, studio=True,
                             weights_path=self.path, **kwargs)
        json.dumps(result, allow_nan=False)
        return result

    def withheld(self, result, reason):
        self.assertEqual(result, dict(status='withheld', reasons=[reason]))

    def test_opt_in_and_local_weights(self):
        self.assertEqual(guard.infer(PROFILE, 'video', weights_path=self.path)['status'],
                         'quality_check_only')
        self.withheld(guard.infer(PROFILE, 'photo', research=True), 'studio_protocol_required')
        self.withheld(guard.infer(PROFILE, 'photo', research=True, studio=True,
                                  weights_path=self.path), 'weights_unavailable')
        self.path.write_text('{')
        self.withheld(guard.infer(PROFILE, 'photo', research=True, studio=True,
                                  weights_path=self.path), 'incompatible_weights')

    def test_selects_exactly_one_model_and_exposes_no_metadata(self):
        for kind in ('photo', 'video'):
            for meta in (None, META):
                key = kind if meta is None else 'meta_' + kind
                r = self.score(kind=kind, metadata=meta)
                self.assertEqual(r['status'], 'research_only')
                self.assertEqual(r['outputs'], {key: dict(experimental_bia_pct=20.,
                    study_n=48, study_mae_pp=3., study_p90_absolute_error_pp=6.)})
                self.assertNotIn('180', json.dumps(r))
                if kind == 'photo':
                    self.assertIn('one selected studio frame', r['warning'])

    def test_bad_profile_and_mode(self):
        self.withheld(self.score(kind='clip'), 'unsupported_mode')
        self.withheld(self.score(None), 'no_usable_profile')
        for p in ([.5] * 7, [np.nan] * 6, [0] * 6, [[.5] * 6], ['.5'] * 6):
            self.withheld(self.score(p), 'invalid_profile')

    def test_metadata_never_imputed_or_dropped(self):
        for m in ([17, 0, 180, 75], [28, 2, 180, 75], [28, 1, 180, np.inf],
                  [28, 1, 0, 75], [28, 1, 1e-290, 75], [28, 1, 180]):
            self.withheld(self.score(metadata=m), 'invalid_metadata')
        self.withheld(self.score(metadata=[44, 0, 180, 75]), 'outside_training_range')
        del self.weights['models']['meta_video']
        self.withheld(self.score(metadata=META), 'model_unavailable')

    def test_ranges_include_endpoints_and_derived_terms(self):
        self.assertEqual(self.score([.5] * 6)['status'], 'research_only')
        self.withheld(self.score([.5] * 5 + [.71]), 'outside_training_range')
        # Raw measurements in range, derived BMI above training support.
        self.withheld(self.score(metadata=[28, 0, 175, 80]), 'outside_training_range')
        self.weights['models']['video']['coef'][0] = 1000.
        self.withheld(self.score([.7] * 6), 'outside_reference_range')

    def test_foreign_and_malformed_weights(self):
        for change in (dict(schema='cropped-torso-5'), dict(schema=fusion.SCHEMA),
                       dict(cohort='unknown'), dict(reference_method='other'),
                       dict(research_only=False)):
            self.weights = fixture()
            self.weights.update(change)
            self.withheld(self.score(), 'incompatible_weights')
        for change in (dict(kind='photo'), dict(fields=list(reversed(fusion.SHAPE))),
                       dict(fields=list(fusion.SHAPE) + ['vein_score']),
                       dict(experimental_cues=['face_ratio']), dict(coef=[1.]),
                       dict(low=[float('nan')] * 6), dict(scale=[0.] * 6),
                       dict(n=10), dict(reference_range=[10., 101.])):
            self.weights = fixture()
            self.weights['models']['video'].update(change)
            self.withheld(self.score(), 'incompatible_weights')


if __name__ == '__main__':
    unittest.main()
