"""Ingest a PDF into a FAISS vector store.

This script:
1. Accepts a PDF file path.
2. Extracts text with PyPDFLoader.
3. Splits text with SemanticChunker.
4. Adds metadata to each chunk.
5. Generates embeddings using HuggingFaceEmbeddings.
6. Saves or updates a FAISS index in ./vectorstore.
7. Returns an ingestion summary with document name and chunk count.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_VECTORSTORE_DIR = Path("./vectorstore")
DEFAULT_SEMANTIC_PERCENTILE = 95.0
DEFAULT_SEMANTIC_MIN_CHUNK_SIZE = 200


def ingest_pdf(
	pdf_path: str | Path,
	vectorstore_dir: str | Path = DEFAULT_VECTORSTORE_DIR,
) -> dict[str, str | int]:
	"""Ingest a single PDF and merge it into a FAISS index if it already exists."""
	pdf_file = Path(pdf_path).expanduser().resolve()
	if not pdf_file.exists() or not pdf_file.is_file():
		raise FileNotFoundError(f"PDF file not found: {pdf_file}")
	if pdf_file.suffix.lower() != ".pdf":
		raise ValueError(f"Expected a .pdf file, got: {pdf_file.name}")

	loader = PyPDFLoader(str(pdf_file))
	pages = loader.load()
	if not pages:
		raise ValueError(f"No text content could be extracted from: {pdf_file.name}")

	embeddings = _load_embeddings(EMBEDDING_MODEL_NAME)
	splitter = _build_splitter(embeddings)
	chunks = splitter.split_documents(pages)
	if not chunks:
		raise ValueError(f"No chunks were created from: {pdf_file.name}")

	_annotate_chunk_metadata(chunks=chunks, doc_name=pdf_file.name)

	store_dir = Path(vectorstore_dir)
	store_dir.mkdir(parents=True, exist_ok=True)

	index_file = store_dir / "index.faiss"
	metadata_file = store_dir / "index.pkl"

	if index_file.exists() and metadata_file.exists():
		# Merge new document chunks into an existing FAISS index.
		try:
			vectorstore = FAISS.load_local(
				str(store_dir),
				embeddings,
				allow_dangerous_deserialization=True,
			)
			vectorstore.add_documents(chunks)
		except Exception:  # noqa: BLE001
			# Fallback: rebuild index when embedding dimensions/provider changed.
			vectorstore = FAISS.from_documents(chunks, embeddings)
	else:
		vectorstore = FAISS.from_documents(chunks, embeddings)

	vectorstore.save_local(str(store_dir))

	return {
		"doc_name": pdf_file.name,
		"chunks_created": len(chunks),
	}


def _annotate_chunk_metadata(chunks: list[Document], doc_name: str) -> None:
	for chunk_index, chunk in enumerate(chunks):
		page_raw = chunk.metadata.get("page")
		page_number = _to_page_number(page_raw)

		chunk.metadata["doc_name"] = doc_name
		chunk.metadata["page_number"] = page_number
		chunk.metadata["chunk_index"] = chunk_index



def _build_splitter(embeddings):
	percentile = _get_env_float("SEMANTIC_CHUNKER_PERCENTILE", DEFAULT_SEMANTIC_PERCENTILE)
	min_chunk_size = _get_env_int("SEMANTIC_CHUNKER_MIN_SIZE", DEFAULT_SEMANTIC_MIN_CHUNK_SIZE)
	return SemanticChunker(
		embeddings,
		breakpoint_threshold_type="percentile",
		breakpoint_threshold_amount=percentile,
		min_chunk_size=min_chunk_size,
	)


def _load_embeddings(embedding_model_name: str):
	provider = os.getenv("EMBEDDING_PROVIDER", "ollama").strip().lower()
	if provider == "ollama":
		return OllamaEmbeddings(
			model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
			base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
		)

	return HuggingFaceEmbeddings(model_name=embedding_model_name)


def _get_env_float(name: str, default: float) -> float:
	value = os.getenv(name)
	if value is None:
		return default
	try:
		return float(value)
	except ValueError:
		return default


def _get_env_int(name: str, default: int) -> int:
	value = os.getenv(name)
	if value is None:
		return default
	try:
		return int(value)
	except ValueError:
		return default


def _to_page_number(page_value: object) -> int:
	if isinstance(page_value, int):
		return page_value + 1

	try:
		return int(str(page_value)) + 1
	except (TypeError, ValueError):
		return -1


def _build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Ingest a PDF into a FAISS vector store.")
	parser.add_argument("pdf_path", type=str, help="Path to the PDF file to ingest.")
	parser.add_argument(
		"--vectorstore-dir",
		type=str,
		default=str(DEFAULT_VECTORSTORE_DIR),
		help="Directory for FAISS index files (default: ./vectorstore).",
	)
	return parser


def main() -> None:
	parser = _build_parser()
	args = parser.parse_args()

	result = ingest_pdf(pdf_path=args.pdf_path, vectorstore_dir=args.vectorstore_dir)
	print(result)


if __name__ == "__main__":
	main()
