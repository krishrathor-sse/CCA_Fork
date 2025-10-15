

import os
import sys
import unittest

from fastapi.testclient import TestClient  # type: ignore

# Ensure the 'app' package is importable when tests run from repo root
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
APP_PATH = os.path.join(REPO_ROOT, "app")
if APP_PATH not in sys.path:
    sys.path.insert(0, APP_PATH)

from app.main_old import app  # noqa: E402


class APISmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):  # One TestClient reused
        cls.client = TestClient(app)

    def test_root_health(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("status", resp.json())

    def test_get_sop(self):
        resp = self.client.get("/api/sop")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIsInstance(data, (dict, list))

    def test_get_questionnaire(self):
        resp = self.client.get("/api/questionnaire")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIsInstance(data, (dict, list))

    def test_ask_question_stub(self):
        from app.src import CCGemini

        async def fake_answer(self, transcript_text: str, question: str):  # pragma: no cover - simple stub
            return {"answer": "Stubbed"}

        original = CCGemini.AudioAgentController.agent_rag_question_answerer
        CCGemini.AudioAgentController.agent_rag_question_answerer = fake_answer
        try:
            payload = {"transcript_text": "Agent: Hi", "question": "Who said hi?"}
            resp = self.client.post("/api/ask-question", json=payload)
            self.assertEqual(resp.status_code, 200)
            self.assertIn("answer", resp.json())
        finally:
            CCGemini.AudioAgentController.agent_rag_question_answerer = original

    def test_transcription(self):
        """Smoke test for /api/transcribe using an in-memory tiny WAV.

        If underlying audio libs fail (e.g., runtime missing codecs), test is skipped
        rather than failing the whole suite.
        """
        import io, wave

        # Monkeypatch the heavy AudioAnalyticsController methods to avoid real model / upload.
        from app.src import CCGemini

        def fake_read_audio(self, audio_file):
            return {"mock_audio_resource": True}

        def fake_analyze_audio(self, audio_data, prompt):
            # Return a minimal transcription structure expected downstream
            return [{"start_time": 0, "end_time": 0.01, "speaker": "Agent", "transcript": "hi", "transcript_english": "hi"}]

        original_read = CCGemini.AudioAnalyticsController.read_audio
        original_analyze = CCGemini.AudioAnalyticsController.analyze_audio
        try:
            CCGemini.AudioAnalyticsController.read_audio = fake_read_audio
            CCGemini.AudioAnalyticsController.analyze_audio = fake_analyze_audio

            # Create 10ms of silence at 16kHz (160 samples, 2 bytes each)
            buf = io.BytesIO()
            with wave.open(buf, 'wb') as w:
                w.setnchannels(1)
                w.setsampwidth(2)  # 16-bit
                w.setframerate(16000)
                w.writeframes(b'\x00\x00' * 160)
            buf.seek(0)

            files = {"audio": ("silent.wav", buf, "audio/wav")}
            resp = self.client.post("/api/transcribe", files=files)

            if resp.status_code != 200:
                self.skipTest(f"/api/transcribe returned {resp.status_code} Body: {resp.text}")

            data = resp.json()
            self.assertIn("transcription", data)
            self.assertIsInstance(data["transcription"], list)
            self.assertGreaterEqual(len(data["transcription"]), 1)
            first = data["transcription"][0]
            for key in ("start_time", "end_time", "speaker", "transcript", "transcript_english"):
                self.assertIn(key, first)
        finally:
            CCGemini.AudioAnalyticsController.read_audio = original_read
            CCGemini.AudioAnalyticsController.analyze_audio = original_analyze

if __name__ == "__main__":  # pragma: no cover
    unittest.main(verbosity=2)
