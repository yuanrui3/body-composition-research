"""Local synthetic regression checks for multi-file membership, weighting and privacy."""
from contextlib import redirect_stdout
from io import StringIO
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import album
import anatomy
import field
import media
import predict


def view(value):
    if isinstance(value, str):
        return dict(accepted=False, reasons=[value], warnings=[], metrics={})
    return dict(accepted=True, reasons=[], warnings=[], metrics=dict(torso_px=120),
                quality=.8, widths=[value]*6)


class AlbumTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.a, self.b, self.c = [self.root/f'private_{i}.png' for i in range(3)]
        for i, path in enumerate((self.a, self.b, self.c)):
            Image.new('RGB', (960, 540), (i, 0, 0)).save(path)
        self.mov = self.root/'private_clip.mov'
        self.mov.touch()
        self.head = Mock()
        self.enterContext(patch.dict(sys.modules, multiview=self.head))
        self.enterContext(patch.object(media, 'make_pose', return_value=object()))
        self.enterContext(patch.object(media, 'observe', return_value={}))
        self.check = self.enterContext(patch.object(anatomy, 'assess', return_value=view(.9)))

    def test_cli_dispatch_passes_original_profiles_only_after_both_opt_ins(self):
        self.head.infer_album.return_value = dict(status='research_only', reasons=[], outputs={'album': {}})
        self.check.side_effect = [view(.87654321), view(.98765432)]
        dest = StringIO()
        with redirect_stdout(dest):
            self.assertEqual(predict.main([str(self.a), '--studio', str(self.b), '--research']), 0)
        result = json.loads(dest.getvalue())
        self.assertEqual(result['kind'], 'album')
        self.assertEqual(result['diagnostics']['usable'], 2)
        self.assertEqual(result['outputs'], {'album': {}})
        self.assertNotIn('private', dest.getvalue())
        self.head.infer_album.assert_called_once_with(
            [[.87654321]*6, [.98765432]*6], studio=True, research=True)

    def test_field_uses_still_consensus_and_never_scores(self):
        with patch.object(field, 'assess', side_effect=[view(.8), view(1.)]) as check:
            r = predict.analyze_album([self.a, self.b], field_photo=True, research=True, details=True)
        self.assertEqual(check.call_count, 2)
        self.check.assert_not_called()
        self.head.infer_album.assert_not_called()
        self.assertEqual(r['reasons'], ['no_paired_field_validation'])
        self.assertEqual(r['mean_pairwise_band_difference'], [.2]*6)
        self.assertEqual(r['visible_widths_per_shoulder_span'], [.9]*6)
        self.assertNotIn('outputs', r)

    def test_best_photo_fixed_before_range_check_and_never_falls_back(self):
        self.check.side_effect = [view(.9), dict(view(.8), quality=.92), view(.9)]
        withheld = dict(status='withheld', reasons=['outside_training_range'])
        with patch.object(album.guard, 'infer', return_value=withheld) as infer:
            result = predict.analyze_album([self.a, self.b, self.c], studio=True, research=True,
                                           best_photo=True)
        self.assertEqual(result['diagnostics']['best_photo_input'], 2)
        self.assertEqual(result['status'], 'withheld')
        infer.assert_called_once_with([.8]*6, 'photo', studio=True, research=True)
        self.head.infer_album.assert_not_called()

    def test_album_geometry_uses_every_pair_and_is_order_independent(self):
        profiles = np.random.default_rng(5).uniform(.6, 1.1, (9, 6))
        expected = np.mean([abs(a-b) for a, b in itertools.combinations(profiles, 2)], axis=0)
        result = album._geometry(profiles)
        self.assertEqual(result, album._geometry(profiles[::-1]))
        self.assertEqual(result['mean_pairwise_band_difference'], expected.round(5).tolist())
        with self.assertRaises(ValueError):
            album._geometry([[1]*6, [np.nan]*6])

    def test_duplicate_file_alias_and_pixels_never_add_votes(self):
        alias, copy = self.root/'alias.png', self.root/'copy.tif'
        os.link(self.a, alias)
        Image.new('RGB', (960, 540), 'black').save(copy)
        paths = [self.a, self.a, alias, copy]
        r = predict.analyze_album(paths)
        self.assertEqual(r['diagnostics']['duplicates'], 3)
        self.assertEqual(r['diagnostics']['usable'], 1)
        self.assertNotIn('visible_widths_per_shoulder_span', r)
        r = predict.analyze_album([*paths, self.b], studio=True, research=True)
        self.assertEqual(r['diagnostics']['usable'], 2)
        self.assertIn('duplicate_input', r['quality_explanations'])
        self.assertEqual(r['status'], 'withheld')
        self.head.infer_album.assert_not_called()

    def test_video_is_one_vote_and_repeated_decodes_are_ignored(self):
        copy = self.root/'clip_copy.mp4'
        copy.touch()
        frames = [np.full((20, 30, 3), i, np.uint8) for i in range(8)]
        self.check.side_effect = [view(.8)] + [view(1.)]*16
        with patch.object(media, 'frames', side_effect=lambda _: iter(frames)):
            r = predict.analyze_album([self.a, self.mov, copy], studio=True, research=True, details=True)
        self.assertEqual(r['diagnostics']['usable'], 2)
        self.assertEqual(r['diagnostics']['duplicates'], 1)
        self.assertEqual(r['diagnostics']['inputs'][1]['retained'], len(frames))
        self.assertEqual(r['visible_widths_per_shoulder_span'], [.9]*6)
        self.assertEqual(r['reasons'], ['album_model_requires_stills'])
        self.head.infer_album.assert_not_called()

    def test_rejection_and_ambiguity_do_not_silently_score_a_subset(self):
        for issue in ('arm_crossing', 'multiple_people'):
            self.check.side_effect = [view(.8), view(.9), view(issue)]
            r = predict.analyze_album([self.a, self.b, self.c], research=True, studio=True)
            self.assertEqual(r['status'], 'withheld')
            self.assertIn(issue, r['quality_explanations'])
            self.assertEqual('visible_widths_per_shoulder_span' in r, issue != 'multiple_people')
        self.head.infer_album.assert_not_called()

    def test_unsupported_options_and_studio_dimensions(self):
        for flags in ({}, dict(studio=True), dict(research=True), dict(research=True, studio=True,
                      metadata=[25, 1, 170, 65]), dict(studio=True, research=True, face_check=True),
                      dict(field_photo=True, studio=True, research=True)):
            self.assertNotIn('outputs', predict.analyze_album([self.a, self.b], **flags))
        Image.new('RGB', (540, 960)).save(self.c)
        r = predict.analyze_album([self.a, self.c], studio=True, research=True)
        self.assertEqual(r['reasons'], ['studio_frame_format_required'])
        self.head.infer_album.assert_not_called()

    def test_malformed_or_missing_input_voids_album_without_paths(self):
        for path in (self.root/'private_missing.jpg', self.root/'private_broken.jpg'):
            if 'broken' in path.stem:
                path.write_bytes(b'invalid')
            dest = StringIO()
            with redirect_stdout(dest):
                self.assertEqual(predict.main([str(self.a), str(self.b), str(path), '--studio', '--research']), 2)
            self.assertEqual(json.loads(dest.getvalue())['status'], 'withheld')
            self.assertNotIn('private', dest.getvalue())
        self.head.infer_album.assert_not_called()
