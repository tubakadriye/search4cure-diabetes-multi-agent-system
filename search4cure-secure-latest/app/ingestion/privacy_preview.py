from __future__ import annotations

import io
import json
from pathlib import Path
import pandas as pd

from app.security.privacy_guard import assert_no_direct_identifier_columns


def validate_tabular_headers(filename: str, content: bytes) -> None:
    """Inspect tabular headers before queueing; does not certify data anonymity."""
    suffix = Path(filename).suffix.lower()
    try:
        if suffix == ".csv":
            frame = pd.read_csv(io.BytesIO(content), nrows=0)
        elif suffix in {".xlsx", ".xls"}:
            frame = pd.read_excel(io.BytesIO(content), nrows=0)
        else:
            frame = None
    except Exception:
        raise ValueError("Could not safely inspect the tabular column headers; upload rejected") from None
    if frame is not None:
        assert_no_direct_identifier_columns(frame.columns)
        return
    elif suffix == ".json":
        try:
            parsed = json.loads(content.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            parsed = None
        if isinstance(parsed, list):
            columns = list(parsed[0].keys()) if parsed and isinstance(parsed[0], dict) else []
        elif isinstance(parsed, dict):
            columns = list(parsed.keys())
        else:
            # JSON Lines: inspect the first valid record only; worker validates the full file.
            try:
                first = content.decode("utf-8-sig").splitlines()[0] if content else "{}"
                record = json.loads(first)
            except (UnicodeDecodeError, json.JSONDecodeError, IndexError):
                raise ValueError("Could not safely inspect JSON column headers; upload rejected") from None
            columns = list(record.keys()) if isinstance(record, dict) else []
        assert_no_direct_identifier_columns(columns)
        return

