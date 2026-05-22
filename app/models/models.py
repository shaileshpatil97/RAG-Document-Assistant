"""Pydantic v2 request and response models for the RAG API."""

from pydantic import BaseModel


class QuestionRequest(BaseModel):
    question: str
    session_id: str


class SourceCitation(BaseModel):
    doc_name: str
    page: int
    chunk_index: int
    quote: str
    similarity_score: float


class AnswerResponse(BaseModel):
    answer: str
    sources: list[SourceCitation]
    confidence: str


class UploadResponse(BaseModel):
    message: str
    doc_name: str
    chunks_created: int


class ChatHistoryItem(BaseModel):
    role: str
    content: str
    timestamp: str
