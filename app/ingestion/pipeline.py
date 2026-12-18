from __future__ import annotations

import io
import json
import uuid
from pathlib import Path
from typing import Iterable
import fitz
import pandas as pd
from PIL import Image
from sqlalchemy import select
from app.config import (
    PAGE_DIR, MAX_PDF_PAGES, MAX_PDF_TOTAL_PIXELS, MAX_PDF_RENDERED_MB,
    MAX_TABULAR_ROWS, MAX_IMAGE_PIXELS, MAX_UPLOAD_MB,
)
from app.db.models import Document, ArticlePage, Dataset, DataRow
from app.db.session import get_db
from app.services.embeddings import embed_text, embed_texts, embed_clip_text, embed_clip_image
from app.ingestion.file_utils import safe_stem
from app.security.privacy_guard import assert_no_direct_identifier_columns


def ingest_pdf_bytes(filename: str, content: bytes, source_url: str | None = None, external_id: str | None = None, owner_user_id=None) -> dict:
    if not content.startswith(b"%PDF-"):
        raise ValueError("The uploaded file is not a valid PDF")
    pdf = fitz.open(stream=content, filetype="pdf")
    if pdf.page_count < 1:
        pdf.close()
        raise ValueError("PDF contains no pages")
    if pdf.page_count > MAX_PDF_PAGES:
        pdf.close()
        raise ValueError(f"PDF has {pdf.page_count} pages; limit is {MAX_PDF_PAGES}")
    doc_id = uuid.uuid4()
    page_records = []
    written_paths: list[Path] = []
    total_pixels = 0
    total_rendered_bytes = 0
    rendered_byte_limit = MAX_PDF_RENDERED_MB * 1024 * 1024
    try:
        for page_index in range(pdf.page_count):
            page = pdf.load_page(page_index)
            rect = page.rect
            if rect.width <= 0 or rect.height <= 0:
                raise ValueError("PDF page has invalid dimensions")
            page_pixels = int(rect.width * 1.5 + 0.999) * int(rect.height * 1.5 + 0.999)
            if page_pixels > MAX_IMAGE_PIXELS:
                raise ValueError("PDF page dimensions exceed the rendering safety limit")
            total_pixels += page_pixels
            if total_pixels > MAX_PDF_TOTAL_PIXELS:
                raise ValueError("PDF exceeds the aggregate rendered-pixel budget")

            text = page.get_text("text") or ""
            pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
            image_bytes = pix.tobytes("png")
            total_rendered_bytes += len(image_bytes)
            if total_rendered_bytes > rendered_byte_limit:
                raise ValueError("PDF page images exceed the aggregate storage budget")
            image_path = PAGE_DIR / f"{doc_id}_{page_index + 1}.png"
            image_path.write_bytes(image_bytes)
            written_paths.append(image_path)
            page_records.append({
                "page_number": page_index + 1,
                "page_text": text,
                "image_path": str(image_path),
                "image_bytes": image_bytes,
            })

        # Batch text embedding is much faster than one inference call per page.
        texts = [p["page_text"][:12000] for p in page_records]
        sbert_vectors = embed_texts(texts)
        clip_text_vectors = [embed_clip_text(t[:1000]) if t.strip() else None for t in texts]
        clip_image_vectors = []
        for page_record in page_records:
            with Image.open(io.BytesIO(page_record["image_bytes"])) as image:
                clip_image_vectors.append(embed_clip_image(image))

        if owner_user_id is None:
            raise ValueError("An authenticated owner is required for document ingestion")
        with get_db(user_id=owner_user_id) as db:
            document = Document(source_name=filename, source_url=source_url,
                                external_id=external_id, source_type="pdf", owner_user_id=owner_user_id)
            db.add(document)
            db.flush()
            for idx, page_record in enumerate(page_records):
                db.add(ArticlePage(document_id=document.id, owner_user_id=owner_user_id,
                                   page_number=page_record["page_number"], page_text=page_record["page_text"],
                                   image_path=page_record["image_path"],
                                   sbert_embedding=sbert_vectors[idx],
                                   clip_text_embedding=clip_text_vectors[idx],
                                   clip_image_embedding=clip_image_vectors[idx]))
            stored_document_id = str(document.id)
        return {"document_id": stored_document_id, "file_name": filename, "pages_indexed": len(page_records)}
    except Exception:
        # Avoid orphaned images if parsing, embedding or the database transaction fails.
        for stored_path in written_paths:
            try:
                stored_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    finally:
        pdf.close()

def ingest_image_bytes(filename: str, content: bytes, owner_user_id=None) -> dict:
    image_id = uuid.uuid4()
    path = PAGE_DIR / f"{image_id}.png"
    try:
        with Image.open(io.BytesIO(content)) as im:
            im.verify()
        with Image.open(io.BytesIO(content)) as im:
            if im.width * im.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image dimensions exceed the configured pixel limit")
            image = im.convert("RGB")
            image.save(path, format="PNG")
            vector = embed_clip_image(image)
        if owner_user_id is None:
            raise ValueError("An authenticated owner is required for image ingestion")
        with get_db(user_id=owner_user_id) as db:
            document = Document(source_name=filename, source_type="image", owner_user_id=owner_user_id)
            db.add(document)
            db.flush()
            db.add(ArticlePage(document_id=document.id, owner_user_id=owner_user_id,
                               page_number=1, page_text="", image_path=str(path),
                               clip_image_embedding=vector))
            document_id = str(document.id)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return {"document_id": document_id, "file_name": filename, "images_indexed": 1}

def _clean_value(value):
    # Nested JSON cells need to be checked before pd.isna: for lists/arrays it
    # returns an array rather than a single boolean.
    if isinstance(value, (dict, list)):
        return value
    if value is None:
        return None
    try:
        missing = pd.isna(value)
        if isinstance(missing, bool) and missing:
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    return value if isinstance(value, (str, int, float, bool)) else str(value)

def ingest_tabular_bytes(filename: str, content: bytes, owner_user_id=None) -> dict:
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(io.BytesIO(content))
    elif suffix in (".xlsx", ".xls"):
        frame = pd.read_excel(io.BytesIO(content))
    elif suffix == ".json":
        try: frame = pd.read_json(io.BytesIO(content), lines=True)
        except ValueError: frame = pd.read_json(io.BytesIO(content))
    else:
        raise ValueError("Supported tabular formats: CSV, XLSX, XLS, JSON")
    # Fail closed on common direct-identifier fields before embedding or persisting rows.
    # This is a header-based safeguard; it does not certify a dataset as de-identified.
    assert_no_direct_identifier_columns(frame.columns)
    if len(frame) > MAX_TABULAR_ROWS:
        raise ValueError(f"Dataset has {len(frame)} rows; limit is {MAX_TABULAR_ROWS}")
    if frame.shape[1] > 200:
        raise ValueError("Dataset has too many columns; limit is 200")
    if frame.empty:
        raise ValueError("The uploaded dataset is empty")
    frame = frame.where(pd.notna(frame), None)
    raw_rows = []
    combined = []
    for row in frame.to_dict(orient="records"):
        cleaned = {}
        for key, value in row.items():
            item = _clean_value(value)
            if isinstance(item, str) and len(item) > 20000:
                item = item[:20000]
            cleaned[str(key)] = item
        raw_rows.append(cleaned)
        combined.append(" | ".join(f"{key}: {value}" for key, value in cleaned.items() if value is not None)[:12000])
    vectors = embed_texts(combined)
    if owner_user_id is None:
        raise ValueError("An authenticated owner is required for dataset ingestion")
    with get_db(user_id=owner_user_id) as db:
        dataset = Dataset(owner_user_id=owner_user_id, file_name=filename, file_type=suffix.lstrip("."),
                          columns=[str(c) for c in frame.columns],
                          column_types={str(c): str(t) for c, t in frame.dtypes.items()}, row_count=len(raw_rows))
        db.add(dataset)
        db.flush()
        for row, info, vector in zip(raw_rows, combined, vectors):
            db.add(DataRow(dataset_id=dataset.id, owner_user_id=owner_user_id,
                           row_data=row, combined_info=info, embedding=vector))
        dataset_id = str(dataset.id)
    return {"dataset_id": dataset_id, "file_name": filename, "rows_indexed": len(raw_rows),
            "columns": [str(c) for c in frame.columns]}

def _download_allowed_pdf(url: str, allowed_suffix: str) -> bytes | None:
    """Download a bounded PDF only from an allowlisted HTTPS publisher domain."""
    import requests
    from urllib.parse import urljoin, urlsplit

    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    current_url = url
    for _redirect in range(4):
        parsed = urlsplit(current_url)
        host = (parsed.hostname or "").lower()
        if (parsed.scheme != "https" or not (host == allowed_suffix or host.endswith("." + allowed_suffix))
                or parsed.port not in (None, 443) or host.replace(".", "").isdigit()):
            return None
        with requests.get(current_url, timeout=(10, 45), allow_redirects=False, stream=True,
                          headers={"User-Agent": "Search4Cure/2.1 (open-access research importer)"}) as response:
            if response.is_redirect or response.is_permanent_redirect:
                location = response.headers.get("Location")
                if not location:
                    return None
                current_url = urljoin(current_url, location)
                continue
            if response.status_code != 200:
                return None
            content_type = response.headers.get("Content-Type", "").lower()
            if "pdf" not in content_type and "octet-stream" not in content_type:
                return None
            declared_size = response.headers.get("Content-Length")
            if declared_size and int(declared_size) > max_bytes:
                return None
            chunks = []
            total = 0
            for chunk in response.iter_content(chunk_size=1024 * 256):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    return None
                chunks.append(chunk)
            data = b"".join(chunks)
            return data if data.startswith(b"%PDF-") else None
    return None


def search_arxiv_pdf_bytes(query: str, max_docs: int = 3) -> list[tuple[str, bytes, str]]:
    """Returns bounded PDFs from the official arXiv host only."""
    import arxiv
    import requests
    client = arxiv.Client(page_size=max(1, min(max_docs, 5)), delay_seconds=3, num_retries=2)
    search = arxiv.Search(query=query, max_results=max(1, min(max_docs, 5)), sort_by=arxiv.SortCriterion.Relevance)
    output = []
    for result in client.results(search):
        pdf_url = result.pdf_url
        try:
            content = _download_allowed_pdf(pdf_url, "arxiv.org")
        except requests.RequestException:
            continue
        if content:
            output.append((f"{safe_stem(result.title)}.pdf", content, pdf_url))
    return output


def search_pmc_pdf_bytes(query: str, max_docs: int = 3) -> list[tuple[str, bytes, str]]:
    """Fetch a small set of open-access PMC PDFs from NCBI domains only."""
    import requests
    endpoint = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    response = requests.get(endpoint, params={"db": "pmc", "term": f"({query}) AND free full text[sb]", "retmode": "json", "retmax": max(1, min(max_docs, 5))}, timeout=(10, 20))
    response.raise_for_status()
    ids = response.json().get("esearchresult", {}).get("idlist", [])
    output = []
    for pmcid_num in ids:
        pmcid = f"PMC{pmcid_num}"
        url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/pdf/"
        try:
            content = _download_allowed_pdf(url, "ncbi.nlm.nih.gov")
        except requests.RequestException:
            continue
        if content:
            output.append((f"{pmcid}.pdf", content, url))
    return output
