from __future__ import annotations

import json
import re
import warnings
import zipfile
from pathlib import Path, PurePosixPath
from io import BytesIO
from PIL import Image, UnidentifiedImageError

from app.config import MAX_XLSX_UNCOMPRESSED_MB


def safe_stem(filename: str) -> str:
    """Return a filesystem-safe stem; never retain a user-supplied path."""
    name = Path(filename).name
    if name in {"", ".", ".."}:
        return "upload"
    stem = Path(name).stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem)[:100]
    return cleaned if cleaned not in {"", ".", ".."} else "upload"


def _validate_xlsx_archive(content: bytes) -> None:
    try:
        with zipfile.ZipFile(BytesIO(content)) as archive:
            members = archive.infolist()
            if len(members) > 1000:
                raise ValueError("Spreadsheet archive contains too many entries")
            expanded = sum(item.file_size for item in members)
            if expanded > MAX_XLSX_UNCOMPRESSED_MB * 1024 * 1024:
                raise ValueError("Spreadsheet expands beyond the configured size limit")
            for item in members:
                path = PurePosixPath(item.filename)
                if path.is_absolute() or ".." in path.parts or item.flag_bits & 0x1:
                    raise ValueError("Spreadsheet archive contains an unsafe entry")
                if item.file_size > max(item.compress_size, 1) * 200:
                    raise ValueError("Spreadsheet archive has an unsafe compression ratio")
            if "[Content_Types].xml" not in archive.namelist() or "xl/workbook.xml" not in archive.namelist():
                raise ValueError("Invalid XLSX workbook")
    except zipfile.BadZipFile as exc:
        raise ValueError("Invalid XLSX archive") from exc


def validate_upload_payload(filename: str, content: bytes, max_image_pixels: int = 20_000_000) -> str:
    """Validate extension, file signature and parser limits before ingestion."""
    suffix = Path(filename).suffix.lower()
    if not content:
        raise ValueError("The file is empty")
    if suffix == ".pdf":
        if not content.startswith(b"%PDF-"):
            raise ValueError("File signature does not match PDF")
        return "pdf"
    if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(BytesIO(content)) as image:
                    expected = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}[suffix]
                    if image.format != expected:
                        raise ValueError("Image signature does not match file extension")
                    if image.width < 1 or image.height < 1 or image.width * image.height > max_image_pixels:
                        raise ValueError("Image dimensions exceed the configured limit")
                    image.verify()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise ValueError("Invalid or unsafe image file") from exc
        return "image"
    if suffix == ".xlsx":
        if not content.startswith(b"PK\x03\x04"):
            raise ValueError("File signature does not match XLSX")
        _validate_xlsx_archive(content)
        return "tabular"
    if suffix == ".xls":
        if not content.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
            raise ValueError("File signature does not match XLS")
        return "tabular"
    if suffix == ".json":
        try:
            parsed = json.loads(content.decode("utf-8-sig"))
            if not isinstance(parsed, (dict, list)):
                raise ValueError("JSON must contain an object or array")
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid UTF-8 JSON file") from exc
        return "tabular"
    if suffix == ".csv":
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("CSV must be UTF-8 encoded") from exc
        if "\x00" in text:
            raise ValueError("CSV contains invalid null bytes")
        return "tabular"
    raise ValueError("Unsupported file type")
