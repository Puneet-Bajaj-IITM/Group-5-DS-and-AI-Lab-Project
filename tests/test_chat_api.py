"""API contract and conversational retrieval regressions, using the offline RAG fixtures."""

import io
import json
import unittest

from serpentguard.chat_api import make_app
from serpentguard.rag.chat import ChatPipeline
from serpentguard.rag.generate import ScriptedGenerator
from test_rag import LINKER, small_index


class ChatApiTests(unittest.TestCase):
    def setUp(self):
        self.generator = ScriptedGenerator(default="Use a torch when walking at night. [1]")
        self.pipeline = ChatPipeline(small_index(), LINKER, self.generator, cards=[{
            "title": "Source card", "text": "Pinned extract", "source_url": "https://example.org",
        }])
        self.app = make_app(self.pipeline)
        self.payload = {"conversation_id": "chat-1", "message_id": "turn-1",
                        "question": "How to prevent bites at night?", "history": []}

    def request(self, payload=None, path="/chat", method="POST"):
        body = json.dumps(self.payload if payload is None else payload).encode()
        status = []
        result = self.app({"PATH_INFO": path, "REQUEST_METHOD": method,
                           "CONTENT_TYPE": "application/json", "CONTENT_LENGTH": str(len(body)),
                           "wsgi.input": io.BytesIO(body)}, lambda value, headers: status.append(value))
        return int(status[0].split()[0]), json.loads(b"".join(result))

    def test_answer_contains_matching_ids_and_sources_and_retry_is_cached(self):
        status, reply = self.request()
        self.assertEqual(status, 200)
        self.assertEqual(reply["message_id"], "turn-1")
        self.assertTrue(reply["answer"])
        self.assertTrue(reply["citations"])
        calls = len(self.generator.calls)
        self.assertEqual(self.request()[1], reply)
        self.assertEqual(len(self.generator.calls), calls)
        self.assertEqual(self.request({**self.payload, "question": "different"})[0], 409)

    def test_emergency_cards_bypass_generation_and_translation(self):
        status, reply = self.request({**self.payload, "question": "मेरी माँ को सांप ने काट लिया"})
        self.assertEqual(status, 200)
        self.assertEqual(reply["route"], "emergency")
        self.assertEqual(reply["cards"][0]["text"], "Pinned extract")
        self.assertEqual(self.generator.calls, [])

    def test_invalid_history_roles_and_unknown_species_are_rejected(self):
        self.assertEqual(self.request({**self.payload, "history": [{"role": "system", "content": "x"}]})[0], 400)
        self.assertEqual(self.request({**self.payload, "identification": {"species_id": 9999}})[0], 400)
        self.assertEqual(self.request({**self.payload, "question": " "})[0], 400)

    def test_health_and_out_of_scope(self):
        self.assertTrue(self.request(path="/health", method="GET")[1]["ready"])
        reply = self.request({**self.payload, "question": "Tell me a cricket joke"})[1]
        self.assertEqual(reply["route"], "out_of_scope")
        self.assertEqual(self.generator.calls, [])

    def test_unavailable_model_returns_cited_extracts(self):
        self.generator.default = None
        reply = self.request()[1]
        self.assertTrue(reply["fallback_used"])
        self.assertTrue(reply["citations"])

    def test_followup_uses_history_before_retrieval_and_new_species_overrides(self):
        history = [{"role": "user", "content": "Tell me about the common krait"}]
        result = self.pipeline.answer("Where does it live?", history=history)
        self.assertEqual(result.query["species_ids"], [29])
        self.assertIn("Bungarus caeruleus", result.query["english"])
        result = self.pipeline.answer("Tell me about Naja naja instead", history=history)
        self.assertEqual(result.query["species_ids"], [8])

    def test_identification_context_is_preserved_as_uncertain(self):
        result = self.pipeline.answer("Explain my identification", identification={
            "species_id": 29, "confidence": 0.7, "is_demo": True,
        })
        self.assertEqual(result.query["species_ids"], [29])
        self.assertIn("uncertain model suggestion", result.query["original"])


if __name__ == "__main__":
    unittest.main()
