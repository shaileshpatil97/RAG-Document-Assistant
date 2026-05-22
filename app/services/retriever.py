"""FAISS-backed retrieval with query expansion and similarity filtering."""

from __future__ import annotations

import os
from pathlib import Path

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings


class RetrieverService:
    """Loads a FAISS index and returns relevant chunks for a query."""

    def __init__(
        self,
        vectorstore_dir: str | Path = "./vectorstore",
        embedding_model_name: str = "all-MiniLM-L6-v2",
        similarity_threshold: float = 0.40,
    ) -> None:
        self._vectorstore_dir = Path(vectorstore_dir)
        self._similarity_threshold = similarity_threshold
        self._embeddings = self._load_embeddings(embedding_model_name)
        self._vectorstore: FAISS | None = None

    def _load_embeddings(self, embedding_model_name: str):
        provider = os.getenv("EMBEDDING_PROVIDER", "ollama").strip().lower()
        if provider == "ollama":
            return OllamaEmbeddings(
                model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
                base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            )

        return HuggingFaceEmbeddings(
            model_name=embedding_model_name,
            encode_kwargs={"normalize_embeddings": True},
        )

    def has_index(self) -> bool:
        return (self._vectorstore_dir / "index.faiss").exists() and (
            self._vectorstore_dir / "index.pkl"
        ).exists()

    def load_index(self, force_reload: bool = False) -> bool:
        if self._vectorstore is not None and not force_reload:
            return True

        if not self.has_index():
            self._vectorstore = None
            return False

        self._vectorstore = FAISS.load_local(
            str(self._vectorstore_dir),
            self._embeddings,
            allow_dangerous_deserialization=True,
        )
        return True

    def get_relevant_chunks(self, query: str, k: int = 5) -> list[dict[str, str | int | float]]:
        if not query.strip():
            return []

        if self._vectorstore is None and not self.load_index():
            return []

        if self._vectorstore is None:
            return []

        merged_results: dict[str, dict[str, str | int | float]] = {}
        expanded_queries = self._expand_query(query)

        for expanded_query in expanded_queries:
            query_results = self._vectorstore.similarity_search_with_relevance_scores(
                expanded_query,
                k=k,
            )
            for doc, raw_score in query_results:
                similarity_score = self._normalize_score(raw_score)
                if similarity_score < self._similarity_threshold:
                    continue

                metadata = doc.metadata
                doc_name = str(metadata.get("doc_name") or metadata.get("source") or "unknown")

                page_value = metadata.get("page_number", metadata.get("page", -1))
                if isinstance(page_value, int):
                    page = page_value if "page_number" in metadata else page_value + 1
                else:
                    page = -1

                chunk_value = metadata.get("chunk_index", -1)
                chunk_index = chunk_value if isinstance(chunk_value, int) else -1

                result = {
                    "chunk_text": doc.page_content,
                    "doc_name": doc_name,
                    "page": page,
                    "chunk_index": chunk_index,
                    "similarity_score": similarity_score,
                }

                dedupe_key = self._build_dedupe_key(result)
                existing = merged_results.get(dedupe_key)
                if existing is None or float(result["similarity_score"]) > float(
                    existing["similarity_score"]
                ):
                    merged_results[dedupe_key] = result

        sorted_results = sorted(
            merged_results.values(),
            key=lambda item: float(item["similarity_score"]),
            reverse=True,
        )
        return sorted_results[:k]

    def list_indexed_documents(self) -> list[str]:
        if self._vectorstore is None and not self.load_index():
            return []

        if self._vectorstore is None:
            return []

        doc_names: set[str] = set()
        store_dict = getattr(getattr(self._vectorstore, "docstore", None), "_dict", {})
        if isinstance(store_dict, dict):
            for stored_doc in store_dict.values():
                metadata = getattr(stored_doc, "metadata", {})
                if isinstance(metadata, dict):
                    doc_name = metadata.get("doc_name") or metadata.get("source")
                    if isinstance(doc_name, str) and doc_name.strip():
                        doc_names.add(doc_name.strip())

        return sorted(doc_names)

    def _expand_query(self, query: str) -> list[str]:
        cleaned_query = " ".join(query.split())
        variant_1 = f"Explain the core details of: {cleaned_query}"
        variant_2 = f"Key facts and evidence about: {cleaned_query}"
        return [cleaned_query, variant_1, variant_2]

    def _build_dedupe_key(self, result: dict[str, str | int | float]) -> str:
        return "::".join(
            [
                str(result["doc_name"]),
                str(result["page"]),
                str(result["chunk_index"]),
                str(result["chunk_text"]),
            ]
        )

    def _normalize_score(self, raw_score: float) -> float:
        score = float(raw_score)
        if score < 0:
            score = 0.0
        if score > 1:
            score = 1.0
        return round(score, 4)
