"""Local TF-IDF retrieval for Industrial Intelligence project knowledge."""

import json
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DEFAULT_KNOWLEDGE_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "knowledge"
    / "maintenance_knowledge.json"
)


class MaintenanceKnowledgeRetriever:
    """Retrieve traceable project-specific maintenance evidence."""

    REQUIRED_FIELDS = {
        "id",
        "topic",
        "source",
        "section",
        "content",
    }

    def __init__(self, knowledge_path=None):
        self.knowledge_path = Path(
            knowledge_path or DEFAULT_KNOWLEDGE_PATH
        )

        self.documents = self._load_documents()

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
        )

        self.document_matrix = self.vectorizer.fit_transform(
            [document["content"] for document in self.documents]
        )

    def _load_documents(self) -> list[dict[str, str]]:
        if not self.knowledge_path.is_file():
            raise FileNotFoundError(
                f"Knowledge collection not found: {self.knowledge_path}"
            )

        with self.knowledge_path.open(encoding="utf-8") as file:
            documents = json.load(file)

        if not isinstance(documents, list) or not documents:
            raise ValueError("Knowledge collection must be a non-empty list.")

        seen_ids = set()

        for index, document in enumerate(documents):
            if not isinstance(document, dict):
                raise ValueError(
                    f"Document at index {index} must be an object."
                )

            if set(document) != self.REQUIRED_FIELDS:
                raise ValueError(
                    f"Document at index {index} has invalid fields."
                )

            for field in self.REQUIRED_FIELDS:
                value = document[field]

                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"Document at index {index} has invalid {field}."
                    )

            if document["id"] in seen_ids:
                raise ValueError(
                    f"Duplicate knowledge document ID: {document['id']}"
                )

            seen_ids.add(document["id"])

        return documents

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.05,
    ) -> list[dict[str, Any]]:
        """Return relevant documents with source provenance."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError("top_k must be an integer.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        if (
            isinstance(min_score, bool)
            or not isinstance(min_score, (int, float))
            or not 0 <= min_score <= 1
        ):
            raise ValueError("min_score must be between 0 and 1.")

        query_vector = self.vectorizer.transform([query])

        if query_vector.nnz == 0:
            return []

        scores = cosine_similarity(
            query_vector,
            self.document_matrix,
        ).ravel()

        ranked_indices = scores.argsort()[::-1]

        results = []

        for index in ranked_indices:
            score = float(scores[index])

            if score < min_score or score <= 0:
                break

            document = self.documents[index]

            results.append(
                {
                    "id": document["id"],
                    "topic": document["topic"],
                    "source": document["source"],
                    "section": document["section"],
                    "score": score,
                    "content": document["content"],
                }
            )

            if len(results) >= top_k:
                break

        return results
