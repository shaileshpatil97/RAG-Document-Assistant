"""FastAPI application for RAG document upload and Q&A."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from queue import Queue
from threading import Thread

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.models.models import AnswerResponse, ChatHistoryItem, QuestionRequest, UploadResponse
from app.services.chain import QAChainService
from app.services.history import ChatHistoryService
from app.services.retriever import RetrieverService
from app.utils.ollama import ensure_ollama_running
from scripts.ingest import ingest_pdf

LOGGER = logging.getLogger("rag_assistant")

BASE_DIR = Path(".")
DOCUMENTS_DIR = BASE_DIR / "documents"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
FRONTEND_DIR = BASE_DIR / "frontend"

retriever_service = RetrieverService(vectorstore_dir=VECTORSTORE_DIR)
history_service = ChatHistoryService(max_turns=10)
qa_chain_service = QAChainService()

app = FastAPI(title="RAG Document Assistant", version="1.0.0")

app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request, call_next):
	start = time.perf_counter()
	response = await call_next(request)
	duration_ms = (time.perf_counter() - start) * 1000
	LOGGER.info(
		"%s %s -> %s (%.2fms)",
		request.method,
		request.url.path,
		response.status_code,
		duration_ms,
	)
	return response


@app.on_event("startup")
async def startup_event() -> None:
	logging.basicConfig(level=logging.INFO)
	DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
	VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
	FRONTEND_DIR.mkdir(parents=True, exist_ok=True)

	if not ensure_ollama_running():
		LOGGER.warning("Ollama is not available. Ingestion and Q&A may fail.")

	if retriever_service.load_index(force_reload=True):
		LOGGER.info("Loaded FAISS index from %s", VECTORSTORE_DIR)
	else:
		LOGGER.info("No FAISS index found at startup.")


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
	filename = (file.filename or "").strip()
	if not filename.lower().endswith(".pdf"):
		raise HTTPException(status_code=400, detail="Only PDF files are supported.")

	if not ensure_ollama_running():
		raise HTTPException(
			status_code=503,
			detail="Ollama is not running. Please start Ollama and try again.",
		)

	output_path = DOCUMENTS_DIR / Path(filename).name
	content = await file.read()
	if not content:
		raise HTTPException(status_code=400, detail="Uploaded file is empty.")

	output_path.write_bytes(content)

	try:
		result = ingest_pdf(pdf_path=output_path, vectorstore_dir=VECTORSTORE_DIR)
	except Exception as exc:  # noqa: BLE001
		raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc
	finally:
		await file.close()

	retriever_service.load_index(force_reload=True)

	return UploadResponse(
		message="Document uploaded and ingested successfully.",
		doc_name=str(result["doc_name"]),
		chunks_created=int(result["chunks_created"]),
	)


@app.post("/ask", response_model=AnswerResponse)
async def ask_question(
	request: QuestionRequest,
	stream: bool = Query(default=False),
):
	if not ensure_ollama_running():
		raise HTTPException(
			status_code=503,
			detail="Ollama is not running. Please start Ollama and try again.",
		)
	try:
		history_service.add_message(request.session_id, "user", request.question)
	except ValueError as exc:
		raise HTTPException(status_code=400, detail=str(exc)) from exc

	chat_history = history_service.get_history(request.session_id, last_n=10)
	retrieved_chunks = retriever_service.get_relevant_chunks(request.question, k=5)

	if not stream:
		try:
			response = qa_chain_service.generate_answer(
				question=request.question,
				retrieved_chunks=retrieved_chunks,
				chat_history=chat_history,
				stream=False,
			)
		except Exception as exc:  # noqa: BLE001
			raise HTTPException(status_code=500, detail=f"Answer generation failed: {exc}") from exc

		history_service.add_message(request.session_id, "assistant", response.answer)
		return response

	def event_stream():
		events: Queue[tuple[str, str | AnswerResponse]] = Queue()

		def token_callback(token: str) -> None:
			events.put(("token", token))

		def worker() -> None:
			try:
				final_response = qa_chain_service.generate_answer(
					question=request.question,
					retrieved_chunks=retrieved_chunks,
					chat_history=chat_history,
					stream=True,
					token_callback=token_callback,
				)
				events.put(("done", final_response))
			except Exception as exc:  # noqa: BLE001
				events.put(("error", str(exc)))
			finally:
				events.put(("end", ""))

		Thread(target=worker, daemon=True).start()

		while True:
			event_type, payload = events.get()

			if event_type == "token":
				token_payload = json.dumps({"token": str(payload)})
				yield f"event: token\ndata: {token_payload}\n\n"
				continue

			if event_type == "done":
				answer_payload = payload
				if isinstance(answer_payload, AnswerResponse):
					history_service.add_message(
						request.session_id,
						"assistant",
						answer_payload.answer,
					)
					yield f"event: done\ndata: {answer_payload.model_dump_json()}\n\n"
				continue

			if event_type == "error":
				error_payload = json.dumps({"detail": str(payload)})
				yield f"event: error\ndata: {error_payload}\n\n"
				continue

			if event_type == "end":
				break

	return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/history/{session_id}", response_model=list[ChatHistoryItem])
async def get_history(session_id: str):
	try:
		return history_service.get_history(session_id, last_n=10)
	except ValueError as exc:
		raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/sessions")
async def list_sessions() -> dict[str, list[dict[str, str | int]]]:
	return {"sessions": history_service.list_sessions()}


@app.delete("/history/{session_id}")
async def clear_history(session_id: str) -> dict[str, str | bool]:
	try:
		cleared = history_service.clear_session(session_id)
	except ValueError as exc:
		raise HTTPException(status_code=400, detail=str(exc)) from exc
	return {"session_id": session_id, "cleared": cleared}


@app.get("/documents")
async def list_documents() -> dict[str, list[str]]:
	uploaded = {path.name for path in DOCUMENTS_DIR.glob("*.pdf")}
	indexed = set(retriever_service.list_indexed_documents())
	documents = sorted(uploaded.union(indexed))
	return {"documents": documents}


@app.get("/health")
async def health() -> dict[str, str]:
	return {"status": "ok"}


app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
