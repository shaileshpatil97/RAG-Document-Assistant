"""LangChain answer generation chain with provider-based model loading."""

from __future__ import annotations

import json
import os
from typing import Callable

from langchain_core.messages import HumanMessage, SystemMessage

from app.models.models import AnswerResponse, ChatHistoryItem, SourceCitation

SYSTEM_PROMPT = (
    "You are a document-grounded Q&A assistant. Answer ONLY from the provided context. "
    "If the answer is not in the context, say: I could not find this in the uploaded documents. "
    "Always cite sources with doc_name, page number, and a direct quote. "
    "Rate your confidence as High/Medium/Low."
)

FALLBACK_ANSWER = "I could not find this in the uploaded documents."
CONFIDENCE_RANK: dict[str, int] = {"Low": 0, "Medium": 1, "High": 2}
UNCERTAIN_MARKERS = (
    "i could not find",
    "not found in the uploaded documents",
    "cannot determine",
    "not enough information",
    "i am not sure",
    "unclear",
)


class QAChainService:
    """Generates grounded answers from retrieved chunks and chat history."""

    def __init__(self, provider: str | None = None) -> None:
        self._provider = (provider or os.getenv("MODEL_PROVIDER", "ollama")).strip().lower()

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[dict[str, str | int | float]],
        chat_history: list[ChatHistoryItem],
        stream: bool = False,
        token_callback: Callable[[str], None] | None = None,
    ) -> AnswerResponse:
        if not retrieved_chunks:
            return AnswerResponse(answer=FALLBACK_ANSWER, sources=[], confidence="Low")

        llm = self._load_llm(stream=stream)
        context = self._format_retrieved_chunks(retrieved_chunks)
        history_text = self._format_history(chat_history)
        user_prompt = (
            "Question:\n"
            f"{question}\n\n"
            "Chat History:\n"
            f"{history_text}\n\n"
            "Context:\n"
            f"{context}\n\n"
            "Return JSON with keys: answer and confidence. "
            "confidence must be exactly one of High, Medium, Low."
        )

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        if stream:
            raw_output = self._stream_llm_response(
                llm=llm,
                messages=messages,
                token_callback=token_callback,
            )
        else:
            response = llm.invoke(messages)
            raw_output = self._extract_text(response.content)

        answer_text, model_confidence = self._parse_answer_and_confidence(raw_output)
        evidence_confidence = self._derive_evidence_confidence(
            answer=answer_text,
            retrieved_chunks=retrieved_chunks,
        )
        confidence = self._resolve_confidence(
            evidence_confidence=evidence_confidence,
            model_confidence=model_confidence,
        )

        return AnswerResponse(
            answer=answer_text,
            sources=self._to_citations(retrieved_chunks),
            confidence=confidence,
        )

    def _load_llm(self, stream: bool):
        if self._provider == "openai":
            from langchain_openai import ChatOpenAI

            api_key = os.getenv("OPENAI_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY is required when MODEL_PROVIDER=openai.")

            return ChatOpenAI(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                api_key=api_key,
                temperature=0,
                streaming=stream,
            )

        if self._provider in {"google", "gemini"}:
            from langchain_google_genai import ChatGoogleGenerativeAI

            api_key = os.getenv("GOOGLE_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError("GOOGLE_API_KEY is required when MODEL_PROVIDER=google.")

            return ChatGoogleGenerativeAI(
                model=os.getenv("GOOGLE_MODEL", "gemini-1.5-flash"),
                google_api_key=api_key,
                temperature=0,
            )

        if self._provider == "ollama":
            from langchain_ollama import ChatOllama

            return ChatOllama(
                model=os.getenv("OLLAMA_CHAT_MODEL", "gemma4:e2b"),
                base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
                temperature=0,
            )

        raise RuntimeError(
            "Unsupported MODEL_PROVIDER. Use one of: openai, google, ollama."
        )

    def _stream_llm_response(self, llm, messages, token_callback: Callable[[str], None] | None) -> str:
        collected_tokens: list[str] = []
        for chunk in llm.stream(messages):
            token = self._extract_text(getattr(chunk, "content", ""))
            if not token:
                continue
            collected_tokens.append(token)
            if token_callback is not None:
                token_callback(token)

        return "".join(collected_tokens)

    def _format_retrieved_chunks(self, chunks: list[dict[str, str | int | float]]) -> str:
        lines: list[str] = []
        for idx, item in enumerate(chunks, start=1):
            lines.append(
                f"[Chunk {idx}] doc_name={item['doc_name']}, page={item['page']}, "
                f"chunk_index={item['chunk_index']}, similarity={item['similarity_score']}\n"
                f"{item['chunk_text']}"
            )
        return "\n\n".join(lines)

    def _format_history(self, chat_history: list[ChatHistoryItem]) -> str:
        if not chat_history:
            return "No previous chat history."
        return "\n".join(f"{item.role}: {item.content}" for item in chat_history)

    def _to_citations(
        self, chunks: list[dict[str, str | int | float]]
    ) -> list[SourceCitation]:
        citations: list[SourceCitation] = []
        for item in chunks:
            quote = str(item["chunk_text"]).strip()
            if len(quote) > 400:
                quote = f"{quote[:397]}..."

            citations.append(
                SourceCitation(
                    doc_name=str(item["doc_name"]),
                    page=int(item["page"]),
                    chunk_index=int(item["chunk_index"]),
                    quote=quote,
                    similarity_score=float(item["similarity_score"]),
                )
            )
        return citations

    def _parse_answer_and_confidence(self, raw_output: str) -> tuple[str, str | None]:
        cleaned_output = self._strip_markdown_fences(raw_output.strip())

        answer = cleaned_output
        model_confidence: str | None = None

        try:
            payload = json.loads(cleaned_output)
            candidate_answer = str(payload.get("answer", "")).strip()
            candidate_confidence = str(payload.get("confidence", "")).strip()
            if candidate_answer:
                answer = candidate_answer
            if candidate_confidence.lower() in {"high", "medium", "low"}:
                model_confidence = candidate_confidence.capitalize()
        except json.JSONDecodeError:
            if FALLBACK_ANSWER.lower() in cleaned_output.lower():
                answer = FALLBACK_ANSWER
                model_confidence = "Low"

        if not answer:
            answer = FALLBACK_ANSWER
            model_confidence = "Low"

        if answer.strip().lower() == FALLBACK_ANSWER.lower():
            model_confidence = "Low"

        return answer, model_confidence

    def _derive_evidence_confidence(
        self,
        answer: str,
        retrieved_chunks: list[dict[str, str | int | float]],
    ) -> str:
        if not retrieved_chunks:
            return "Low"

        normalized_answer = answer.strip().lower()
        if not normalized_answer:
            return "Low"

        if normalized_answer == FALLBACK_ANSWER.lower():
            return "Low"

        if any(marker in normalized_answer for marker in UNCERTAIN_MARKERS):
            return "Low"

        similarity_scores = sorted(
            (float(item.get("similarity_score", 0.0)) for item in retrieved_chunks),
            reverse=True,
        )
        if not similarity_scores:
            return "Low"

        source_count = len(similarity_scores)
        top_score = similarity_scores[0]
        top_n = similarity_scores[:3]
        top_avg = sum(top_n) / len(top_n)

        unique_docs = {
            str(item.get("doc_name", "")).strip().lower()
            for item in retrieved_chunks
            if str(item.get("doc_name", "")).strip()
        }

        confidence_points = 0

        if top_score >= 0.85:
            confidence_points += 3
        elif top_score >= 0.72:
            confidence_points += 2
        elif top_score >= 0.60:
            confidence_points += 1

        if top_avg >= 0.75:
            confidence_points += 2
        elif top_avg >= 0.62:
            confidence_points += 1

        if source_count >= 3:
            confidence_points += 1

        if len(unique_docs) >= 2:
            confidence_points += 1

        if len(answer.strip()) < 25:
            confidence_points -= 1

        if source_count == 1 and top_score < 0.75:
            confidence_points -= 1

        if confidence_points >= 6:
            return "High"

        if confidence_points >= 3:
            return "Medium"

        return "Low"

    def _resolve_confidence(self, evidence_confidence: str, model_confidence: str | None) -> str:
        if model_confidence not in CONFIDENCE_RANK:
            return evidence_confidence

        if evidence_confidence not in CONFIDENCE_RANK:
            return model_confidence

        return min(
            (evidence_confidence, model_confidence),
            key=lambda confidence: CONFIDENCE_RANK[confidence],
        )

    def _strip_markdown_fences(self, text: str) -> str:
        if text.startswith("```") and text.endswith("```"):
            parts = text.split("\n", 1)
            if len(parts) == 2:
                text = parts[1]
            text = text[:-3].strip()
        return text

    def _extract_text(self, content) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            fragments: list[str] = []
            for item in content:
                if isinstance(item, str):
                    fragments.append(item)
                elif isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str):
                        fragments.append(text)
            return "".join(fragments)
        return str(content)
