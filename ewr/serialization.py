"""JSON serialization, canonical hashing, and schema export for EWR."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from ewr.schema import EWR


def ewr_to_json(ewr: EWR, *, indent: int | None = 2) -> str:
    """Serialize an EWR model into canonical JSON text."""
    return ewr.model_dump_json(indent=indent)


def ewr_from_json(raw: str | dict[str, Any]) -> EWR:
    """Parse and validate an EWR instance from JSON text or a Python dict."""
    if isinstance(raw, str):
        return EWR.model_validate_json(raw)
    return EWR.model_validate(raw)


def ewr_json_schema() -> dict[str, Any]:
    """Return the JSON Schema dictionary for the fixed EWR contract."""
    return EWR.model_json_schema()


def ewr_hash(ewr: EWR) -> str:
    """Compute a deterministic SHA-256 hex digest of an EWR instance."""
    canonical = json.dumps(ewr.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
