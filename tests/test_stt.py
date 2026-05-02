# tests/test_stt.py
# Unit test for STT component

import unittest
from vosk import Model, KaldiRecognizer

class TestSTT(unittest.TestCase):
    def test_vosk_recognition(self):
        model = Model("vosk-model-small-hi-0.22")
        rec = KaldiRecognizer(model, 16000)
        # Add actual test with audio data
        self.assertIsNotNone(rec)

if __name__ == "__main__":
    unittest.main()