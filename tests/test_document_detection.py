"""Regression checks using the supplied benchmark images and synthetic photos."""
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.mrz_detect import detect_passport_mrz, detect_passport_page
from unittest.mock import patch


class DocumentDetectionTests(unittest.TestCase):
    def setUp(self):
        self.image = cv2.imread(str(Path(__file__).resolve().parents[1] / 'data/samples/passport_sample.jpeg'))

    def assert_mrz(self, result):
        self.assertEqual(result['candidates'][0]['lines_count'], 2)
        x, y, w, h = result['box']
        self.assertGreater(w / result['image'].shape[1], 0.75)
        self.assertGreater(y / result['image'].shape[0], 0.7)
        self.assertGreater(h, 0)

    def test_existing_tight_crop(self):
        self.assert_mrz(detect_passport_mrz(self.image))

    def test_page_detection_without_any_text(self):
        photo = np.full((1100, 1500, 3), (40, 60, 45), dtype=np.uint8)
        cv2.rectangle(photo, (200, 150), (1100, 780), (230, 230, 230), -1)
        # Page localization must work even when the MRZ detector cannot be called.
        with patch('src.mrz_detect.find_mrz_candidate', side_effect=AssertionError('MRZ called')):
            result = detect_passport_page(photo)
        self.assertEqual(result['mode'], 'document')
        expected = np.float32([[200, 150], [1100, 150], [1100, 780], [200, 780]])
        self.assertLess(np.max(np.linalg.norm(result['polygon'] - expected, axis=1)), 12)

    def test_background_below_and_beside_passport(self):
        photo = cv2.copyMakeBorder(self.image, 80, 900, 150, 1000,
                                   cv2.BORDER_CONSTANT, value=(45, 65, 50))
        result = detect_passport_mrz(photo)
        self.assertEqual(result['mode'], 'document')
        self.assert_mrz(result)

    def test_perspective_and_rotation(self):
        h, w = self.image.shape[:2]
        source = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
        target = np.float32([[180, 90], [1020, 160], [940, 760], [130, 690]])
        photo = cv2.warpPerspective(self.image, cv2.getPerspectiveTransform(source, target),
                                    (1400, 1400), borderValue=(45, 65, 50))
        result = detect_passport_mrz(cv2.rotate(photo, cv2.ROTATE_90_CLOCKWISE))
        self.assertEqual(result['mode'], 'document')
        self.assert_mrz(result)


if __name__ == '__main__':
    unittest.main()
