import base64
from datetime import datetime
import json
from uuid import UUID

from exceptions.app_exception import BadRequestException


def encode_keyset_cursor(ts: datetime, record_id: UUID) -> str:
    """Encode a `(timestamp, uuid)` keyset pair into an opaque URL-safe Base64 cursor."""
    payload = json.dumps(
        {"ts": ts.isoformat(), "id": str(record_id)},
        separators=(",", ":"),
    ).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def decode_keyset_cursor(cursor: str) -> tuple[datetime, UUID]:
    """Decode an opaque URL-safe Base64 keyset cursor back into `(timestamp, uuid)`."""
    raw = (cursor or "").strip()
    if not raw:
        raise BadRequestException(
            message="Pagination cursor must not be empty.",
            error_code="INVALID_PAGINATION_CURSOR",
        )
    try:
        padding = "=" * (-len(raw) % 4)
        decoded = base64.urlsafe_b64decode((raw + padding).encode("ascii"))
        data = json.loads(decoded.decode("utf-8"))
        if not isinstance(data, dict) or "ts" not in data or "id" not in data:
            raise ValueError("Missing ts or id in cursor.")
        ts = datetime.fromisoformat(str(data["ts"]))
        record_id = UUID(str(data["id"]))
        return ts, record_id
    except Exception as exc:
        raise BadRequestException(
            message="Invalid pagination cursor.",
            error_code="INVALID_PAGINATION_CURSOR",
        ) from exc


__all__ = ["encode_keyset_cursor", "decode_keyset_cursor"]
