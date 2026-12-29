"""Request correlation for safe operational logs."""

from contextvars import ContextVar


request_id: ContextVar[str] = ContextVar("request_id", default="-")
