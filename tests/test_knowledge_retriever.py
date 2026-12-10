import json
import tempfile
import unittest
from pathlib import Path

from src.llm.knowledge_retriever import (
    DEFAULT_KNOWLEDGE_PATH,
    MaintenanceKnowledgeRetriever,
)


class TestMaintenanceKnowledgeRetriever(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.temp_path = Path(self.temp_dir.name) / "knowledge.json"

        self.documents = [
            {
                "id": "specimen_validation",
                "topic": "specimen validation",
                "source": "evaluation_report.md",
                "section": "Section 8",
                "content": (
                    "Recording independent validation does not prove "
                    "generalization to entirely unseen physical bearings. "
                    "Physical specimens can occur in both training and "
                    "testing datasets."
                ),
            },
            {
                "id": "streaming_normalization",
                "topic": "offline normalization",
                "source": "evaluation_report.md",
                "section": "Section 10",
                "content": (
                    "The RMS normalization reference is calculated from "
                    "the complete recording. This offline calculation "
                    "is not equivalent to real-time streaming."
                ),
            },
        ]

        self.write_documents(self.documents)

    def write_documents(self, documents):
        self.temp_path.write_text(
            json.dumps(documents),
            encoding="utf-8",
        )

    def make_retriever(self):
        return MaintenanceKnowledgeRetriever(self.temp_path)

    def test_default_knowledge_collection_loads_all_eleven_documents(self):
        retriever = MaintenanceKnowledgeRetriever()

        document_ids = {
            document["id"]
            for document in retriever.documents
        }

        expected_manufacturer_documents = {
            "manufacturer_bearing_inspection",
            "manufacturer_outer_raceway_damage",
            "manufacturer_flaking_spalling",
            "manufacturer_operational_monitoring",
            "manufacturer_dismounted_bearing_assessment",
        }

        self.assertEqual(len(retriever.documents), 11)
        self.assertTrue(
            expected_manufacturer_documents.issubset(document_ids)
        )
        self.assertEqual(len(document_ids), 11)
        self.assertTrue(DEFAULT_KNOWLEDGE_PATH.is_file())

    def test_specimen_validation_query_retrieves_correct_document(self):
        retriever = self.make_retriever()

        results = retriever.search(
            "Does recording independent validation prove unseen bearing generalization?",
            top_k=2,
        )

        self.assertTrue(results)
        self.assertEqual(results[0]["id"], "specimen_validation")

    def test_streaming_query_retrieves_correct_document(self):
        retriever = self.make_retriever()

        results = retriever.search(
            "Can RMS normalization using the complete recording work in real-time streaming?",
            top_k=2,
        )

        self.assertTrue(results)
        self.assertEqual(results[0]["id"], "streaming_normalization")

    def test_results_include_source_provenance(self):
        retriever = self.make_retriever()

        results = retriever.search("unseen physical bearings")

        self.assertTrue(results)

        result = results[0]

        self.assertEqual(result["source"], "evaluation_report.md")
        self.assertEqual(result["section"], "Section 8")
        self.assertIsInstance(result["score"], float)
        self.assertGreater(result["score"], 0)
        self.assertIn("content", result)

    def test_top_k_limits_result_count(self):
        retriever = self.make_retriever()

        results = retriever.search(
            "recording physical validation normalization",
            top_k=1,
            min_score=0,
        )

        self.assertEqual(len(results), 1)

    def test_minimum_score_filters_weak_results(self):
        retriever = self.make_retriever()

        results = retriever.search(
            "recording physical validation normalization",
            top_k=5,
            min_score=0.5,
        )

        self.assertTrue(
            all(result["score"] >= 0.5 for result in results)
        )

    def test_unknown_vocabulary_returns_empty_list(self):
        retriever = self.make_retriever()

        results = retriever.search("xyzqv blorptastic")

        self.assertEqual(results, [])

    def test_empty_query_is_rejected(self):
        retriever = self.make_retriever()

        for query in ("", "   ", None, 123):
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    retriever.search(query)

    def test_invalid_top_k_is_rejected(self):
        retriever = self.make_retriever()

        for top_k in (0, -1, 1.5, True, "2"):
            with self.subTest(top_k=top_k):
                with self.assertRaises(ValueError):
                    retriever.search("bearing", top_k=top_k)

    def test_invalid_minimum_score_is_rejected(self):
        retriever = self.make_retriever()

        for min_score in (-0.1, 1.1, True, "0.5", None):
            with self.subTest(min_score=min_score):
                with self.assertRaises(ValueError):
                    retriever.search(
                        "bearing",
                        min_score=min_score,
                    )

    def test_missing_knowledge_file_is_rejected(self):
        missing_path = Path(self.temp_dir.name) / "missing.json"

        with self.assertRaises(FileNotFoundError):
            MaintenanceKnowledgeRetriever(missing_path)

    def test_empty_knowledge_collection_is_rejected(self):
        self.write_documents([])

        with self.assertRaises(ValueError):
            self.make_retriever()

    def test_malformed_json_is_rejected(self):
        self.temp_path.write_text(
            '{"invalid": ',
            encoding="utf-8",
        )

        with self.assertRaises(json.JSONDecodeError):
            self.make_retriever()

    def test_non_object_document_is_rejected(self):
        self.write_documents(["not a document"])

        with self.assertRaises(ValueError):
            self.make_retriever()

    def test_missing_document_field_is_rejected(self):
        invalid_document = dict(self.documents[0])
        del invalid_document["source"]

        self.write_documents([invalid_document])

        with self.assertRaises(ValueError):
            self.make_retriever()

    def test_empty_document_field_is_rejected(self):
        invalid_document = dict(self.documents[0])
        invalid_document["content"] = "   "

        self.write_documents([invalid_document])

        with self.assertRaises(ValueError):
            self.make_retriever()

    def test_duplicate_document_ids_are_rejected(self):
        duplicate_documents = [
            self.documents[0],
            dict(self.documents[0]),
        ]

        self.write_documents(duplicate_documents)

        with self.assertRaises(ValueError):
            self.make_retriever()


if __name__ == "__main__":
    unittest.main()
