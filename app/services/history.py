"""In-memory chat history management keyed by session UUID."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import UUID

from app.models.models import ChatHistoryItem


class ChatHistoryService:
    """Stores and manages chat history for active sessions."""

    def __init__(self, max_turns: int = 10) -> None:
        self._max_turns = max_turns
        self._sessions: dict[str, list[ChatHistoryItem]] = {}
        self._summaries: dict[str, str] = {}

    def add_message(self, session_id: str, role: str, content: str) -> ChatHistoryItem:
        normalized_session_id = self._normalize_session_id(session_id)
        message = ChatHistoryItem(
            role=role,
            content=content,
            timestamp=datetime.now(tz=timezone.utc).isoformat(),
        )
        self._sessions.setdefault(normalized_session_id, []).append(message)
        self._compress_if_needed(normalized_session_id)
        return message

    def get_history(self, session_id: str, last_n: int = 10) -> list[ChatHistoryItem]:
        normalized_session_id = self._normalize_session_id(session_id)
        messages = self._sessions.get(normalized_session_id, [])
        if not messages:
            return []

        recent_messages = messages[-last_n:]
        summary_text = self._summaries.get(normalized_session_id, "").strip()

        if not summary_text:
            return recent_messages

        summary_item = ChatHistoryItem(
            role="system",
            content=summary_text,
            timestamp=datetime.now(tz=timezone.utc).isoformat(),
        )

        return [summary_item, *recent_messages]

    def clear_session(self, session_id: str) -> bool:
        normalized_session_id = self._normalize_session_id(session_id)
        if normalized_session_id in self._sessions:
            del self._sessions[normalized_session_id]
            self._summaries.pop(normalized_session_id, None)
            return True
        return False

    def list_sessions(self) -> list[dict[str, str | int]]:
        sessions: list[dict[str, str | int]] = []
        for session_id, messages in self._sessions.items():
            if not messages:
                continue

            sessions.append(
                {
                    "session_id": session_id,
                    "message_count": len(messages),
                    "last_updated": messages[-1].timestamp,
                    "preview": self._build_preview(messages),
                }
            )

        sessions.sort(key=lambda item: str(item["last_updated"]), reverse=True)
        return sessions

    def _build_preview(self, messages: list[ChatHistoryItem]) -> str:
        preview = next(
            (
                item.content.strip()
                for item in messages
                if item.role == "user" and item.content.strip()
            ),
            "",
        )
        if not preview:
            preview = messages[-1].content.strip()

        if len(preview) > 80:
            return f"{preview[:77]}..."

        return preview or "Empty session"

    def _summarize_messages(self, messages: list[ChatHistoryItem]) -> str:
        summary_parts: list[str] = []
        for item in messages:
            snippet = item.content.strip().replace("\n", " ")
            if len(snippet) > 120:
                snippet = f"{snippet[:117]}..."
            summary_parts.append(f"{item.role}: {snippet}")

        summary_text = " | ".join(summary_parts)
        return f"Summary of earlier conversation: {summary_text}"

    def _compress_if_needed(self, session_id: str) -> None:
        messages = self._sessions.get(session_id, [])
        if len(messages) <= self._max_turns:
            return

        older_messages = messages[:-self._max_turns]
        recent_messages = messages[-self._max_turns :]

        new_summary = self._summarize_messages(older_messages)
        existing_summary = self._summaries.get(session_id, "").strip()
        if existing_summary:
            combined_summary = f"{existing_summary} | {new_summary}"
        else:
            combined_summary = new_summary

        self._summaries[session_id] = combined_summary
        self._sessions[session_id] = recent_messages

    def _normalize_session_id(self, session_id: str) -> str:
        try:
            return str(UUID(session_id))
        except ValueError as exc:
            raise ValueError("session_id must be a valid UUID string.") from exc
