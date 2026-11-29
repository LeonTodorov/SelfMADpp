import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from utils.preprocessing import crop


class CropGeometryTest(unittest.TestCase):
    def test_six_percent_pads_all_four_edges_before_lanczos_resize(self):
        image = np.random.default_rng(1).integers(256, size=(89, 141, 3), dtype=np.uint8)
        points = np.tile([5, 3], (81, 1))
        points[-1] = [136, 86]

        # 6% of 131 is 7.86 pixels and 6% of 83 is 4.98 pixels.
        # Rounding outward gives the half-open rectangle (-3, -2, 144, 91).
        padded = cv2.copyMakeBorder(image, 2, 2, 3, 3, cv2.BORDER_CONSTANT, value=0)
        expected = cv2.resize(padded, (512, 512), interpolation=cv2.INTER_LANCZOS4)
        np.testing.assert_array_equal(crop.crop_isotropic(image, points), expected)

    def test_landmark_predictor_must_supply_81_points(self):
        with self.assertRaisesRegex(ValueError, "81 x 2"):
            crop.crop_isotropic(np.zeros((20, 20, 3), np.uint8), np.zeros((68, 2)))


class CropOutputTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.dataset = root / "input"
        self.output = root / "input_cropped"
        self.subset = self.dataset / "raw"
        self.subset.mkdir(parents=True)

    def test_one_png_per_source_including_same_stem_and_nested_names(self):
        for name in ("a.jpg", "a.png", "a.jpg.png", "b.JPEG", "info.txt"):
            (self.subset / name).touch()
        jobs = dict(crop.crop_jobs(self.dataset, self.output))
        expected = {"a.jpg": "a.jpg.png.png", "a.png": "a.png",
                    "a.jpg.png": "a.jpg.png", "b.JPEG": "b.png"}
        self.assertEqual(jobs, {self.subset / src: self.output / "raw" / dest
                                for src, dest in expected.items()})

    def test_input_cannot_be_overwritten(self):
        image = self.subset / "a.png"
        image.touch()
        with self.assertRaisesRegex(ValueError, "overwrite"):
            crop.crop_jobs(image, image)
        with self.assertRaisesRegex(ValueError, "separate"):
            crop.crop_jobs(self.dataset, self.dataset / "crops")

    def test_old_jpeg_crop_requires_fresh_output_but_allows_dry_run(self):
        (self.subset / "a.jpg").touch()
        (self.output / "raw").mkdir(parents=True)
        (self.output / "raw/a.jpg").touch()
        with self.assertRaisesRegex(ValueError, "fresh output"):
            crop.crop_jobs(self.dataset, self.output)
        self.assertEqual(len(crop.crop_jobs(self.dataset, self.output, forget=True)), 1)

    def test_failed_png_write_keeps_previous_crop(self):
        path = self.subset / "file.png"
        self.assertTrue(cv2.imwrite(str(path), np.zeros((20, 20, 3), np.uint8)))
        destination = self.output / "file.png"
        self.output.mkdir()
        destination.write_bytes(b"previous crop")
        points = np.tile([4, 4], (81, 1))
        points[-1] = [15, 15]
        with patch.object(crop, "detect_primary_face"), \
             patch.object(crop, "predict_landmarks", return_value=points), \
             patch.object(cv2, "imwrite", return_value=False):
            with self.assertRaisesRegex(OSError, "could not write"):
                crop.process_image(path, destination, None, None, 0.06, 512, False)
        self.assertEqual(list(self.output.iterdir()), [destination])
        self.assertEqual(destination.read_bytes(), b"previous crop")


if __name__ == "__main__":
    unittest.main()
