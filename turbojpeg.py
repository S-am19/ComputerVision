"""Small OpenCV-backed fallback for PyTurboJPEG's API.

The OCR engine only needs JPEG encode/decode. This keeps the project runnable
when the optional native libjpeg-turbo DLL is unavailable on Windows.
"""
import cv2
import numpy as np


class TurboJPEG:
    def encode(self, image, quality=90, *args, **kwargs):
        params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
        ok, encoded = cv2.imencode('.jpg', image, params)
        if not ok:
            raise ValueError('OpenCV could not encode the image as JPEG')
        return encoded.tobytes()

    def decode(self, data, *args, **kwargs):
        array = np.frombuffer(data, dtype=np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('OpenCV could not decode the JPEG data')
        return image
