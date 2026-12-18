from __future__ import annotations
import json
from typing import Any

def as_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)
