"""Local decoder, command-line privacy and guard integration checks."""
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import anatomy_tests
import guard_tests
import media
import predict


class CLITests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.still = self.root/'private_label.png'
        Image.new('RGB', (960, 540)).save(self.still)
        self.weights = self.root/'mock.json'
        weights = guard_tests.fixture()
        for model in weights['models'].values():
            model['high'][-6:] = [1.] * 6
            model['coef'] = [0.] * len(model['coef'])
        self.weights.write_text(json.dumps(weights))

    def test_photo_gates_and_private_json(self):
        with patch.object(media, 'observe', return_value=anatomy_tests.scene()):
            def check(**kw):
                return predict.analyze(self.still, pose=object(), weights_path=self.weights, **kw)
            self.assertEqual(check()['status'], 'quality_check_only')
            self.assertEqual(check(research=True)['reasons'], ['studio_protocol_required'])
            approved = check(research=True, studio=True)
            self.assertIn('photo', approved['outputs'])
            self.assertNotIn(self.still.stem, json.dumps(approved, allow_nan=False))
            Image.new('RGB', (540, 960)).save(self.still)
            unsupported = check(research=True, studio=True)
            self.assertEqual(unsupported['reasons'], ['studio_frame_format_required'])
            self.assertNotIn('outputs', unsupported)

    def test_no_face_processing_on_ambiguous_selection(self):
        with patch.object(media, 'observe', return_value={'error': 'multiple_people'}), \
                patch.object(predict, '_face', side_effect=AssertionError):
            out = predict.analyze(self.still, pose=object(), face_check=True)
        self.assertEqual(out['diagnostics']['face_diagnostic']['status'], 'ambiguous_subject')
        self.assertNotIn('outputs', out)

    def test_command_rejects_path_without_echo(self):
        dest = StringIO()
        with redirect_stdout(dest):
            code = predict.main([str(self.root/'private_missing.jpg')])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(dest.getvalue())['status'], 'withheld')
        self.assertNotIn('private_missing', dest.getvalue())

    def test_exif_and_animated_file(self):
        path = self.root/'oriented.jpg'
        exif = Image.Exif()
        exif[274] = 6
        Image.new('RGB', (1200, 600)).save(path, exif=exif)
        self.assertEqual(media.photo(path).shape, (960, 480, 3))
        path = self.root/'pages.tif'
        Image.new('RGB', (10, 10)).save(path, save_all=True,
                                        append_images=[Image.new('RGB', (10, 10))])
        with self.assertRaises(ValueError):
            media.photo(path)

    def test_truncated_ppm_or_failed_decoder(self):
        path = self.root/'local.mov'
        path.touch()

        class Decoder:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def wait(self):
                return 1
            def poll(self):
                return 1

        for body in [b'', b'bad', b'P6\n1 1\n255\n12', b'P6\n1 1\n255\n123']:
            proc = Decoder()
            proc.stdout = BytesIO(body)
            with patch.object(media.subprocess, 'Popen', return_value=proc), self.assertRaises(ValueError):
                list(media.frames(path))


if __name__ == '__main__':
    unittest.main()
