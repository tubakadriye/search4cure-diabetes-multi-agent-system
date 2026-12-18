from __future__ import annotations

import io
import os
import time

import fitz
import httpx
import pytest
from PIL import Image, ImageDraw


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.getenv("SEARCH4CURE_E2E") != "1", reason="Set SEARCH4CURE_E2E=1 to run live-service integration tests"),
]


def _sample_pdf() -> bytes:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "E2E_PAGE_MARKER: study reports an HbA1c reduction of 7.25 percent.", fontsize=12)
    page.insert_text((72, 110), "The exploratory cohort was de-identified and had a 12-week follow-up.", fontsize=11)
    content = document.tobytes()
    document.close()
    return content


def _sample_figure() -> bytes:
    image = Image.new("RGB", (640, 420), "white")
    draw = ImageDraw.Draw(image)
    draw.line((70, 350, 570, 350), fill="black", width=4)
    draw.line((70, 350, 70, 50), fill="black", width=4)
    draw.rectangle((150, 210, 250, 350), fill="#277da1")
    draw.rectangle((360, 120, 460, 350), fill="#43aa8b")
    draw.text((120, 25), "E2E diabetes research figure", fill="black")
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _wait_for_jobs(client: httpx.Client, headers: dict[str, str], job_ids: list[str]) -> list[dict]:
    deadline = time.monotonic() + int(os.getenv("SEARCH4CURE_E2E_INGEST_TIMEOUT", "600"))
    states: dict[str, dict] = {}
    while time.monotonic() < deadline:
        for job_id in job_ids:
            if states.get(job_id, {}).get("status") in {"completed", "failed", "rejected"}:
                continue
            response = client.get(f"/api/jobs/{job_id}", headers=headers)
            response.raise_for_status()
            states[job_id] = response.json()
        if len(states) == len(job_ids) and all(item["status"] in {"completed", "failed", "rejected"} for item in states.values()):
            break
        time.sleep(2)
    assert len(states) == len(job_ids), "Timed out waiting for ingestion job status"
    failed = {job_id: item for job_id, item in states.items() if item["status"] != "completed"}
    assert not failed, f"Ingestion jobs did not complete successfully: {failed}"
    return [states[job_id] for job_id in job_ids]


def test_login_upload_ingest_retrieve_and_human_approval():
    base_url = os.getenv("SEARCH4CURE_BASE_URL", "http://localhost:8000").rstrip("/")
    origin = os.getenv("SEARCH4CURE_ORIGIN", base_url)
    email = os.getenv("SEARCH4CURE_E2E_EMAIL", "")
    password = os.getenv("SEARCH4CURE_E2E_PASSWORD", "")
    assert email and password, "Set SEARCH4CURE_E2E_EMAIL and SEARCH4CURE_E2E_PASSWORD in the test environment"

    with httpx.Client(base_url=base_url, timeout=httpx.Timeout(300.0, connect=10.0)) as client:
        login = client.post("/api/auth/login", headers={"Origin": origin}, json={"email": email, "password": password})
        assert login.status_code == 200, f"Login failed with HTTP {login.status_code}"
        csrf_token = login.json()["csrf_token"]
        headers = {"Origin": origin, "X-CSRF-Token": csrf_token}

        pdf_name = "e2e_diabetes_study.pdf"
        image_name = "e2e_diabetes_figure.png"
        csv_name = "e2e_deidentified_cohort.csv"
        files = [
            ("files", (pdf_name, _sample_pdf(), "application/pdf")),
            ("files", (image_name, _sample_figure(), "image/png")),
            ("files", (csv_name, b"study_marker,hba1c_delta,followup_weeks\nE2E_TABLE_MARKER,7.25,12\n", "text/csv")),
        ]
        upload = client.post("/api/upload", headers=headers, data={"privacy_attestation": "deidentified"}, files=files)
        assert upload.status_code == 200, f"Upload failed with HTTP {upload.status_code}: {upload.text[:300]}"
        jobs = _wait_for_jobs(client, headers, upload.json()["job_ids"])
        assert len(jobs) == 3
        assert any(job["result"].get("pages_indexed") == 1 for job in jobs)
        assert any(job["result"].get("images_indexed") == 1 for job in jobs)
        assert any(job["result"].get("rows_indexed") == 1 for job in jobs)

        datasets = client.get("/api/datasets")
        datasets.raise_for_status()
        assert any(item["file_name"] == csv_name for item in datasets.json()["datasets"])

        test_cases = [
            ("Find E2E_PAGE_MARKER in the indexed scientific paper. Summarize the result and cite the exact paper title and page.", None, ("e2e_diabetes_study.pdf", "e2e_page_marker", "7.25")),
            ("Locate the closest indexed diabetes research figure and describe its paper title and page.", True, ("e2e_diabetes_figure.png",)),
            ("Find E2E_TABLE_MARKER in the uploaded de-identified cohort. Report hba1c_delta and followup_weeks with the dataset name.", None, ("e2e_deidentified_cohort.csv", "e2e_table_marker", "7.25")),
        ]
        reviews = []
        for case_number, (query, use_image, evidence_terms) in enumerate(test_cases):
            image_file_id = None
            if use_image:
                image_response = client.post(
                    "/api/image-query", headers=headers,
                    files={"file": ("query_figure.png", _sample_figure(), "image/png")},
                )
                assert image_response.status_code == 200, f"Image query upload failed with HTTP {image_response.status_code}"
                image_file_id = image_response.json()["file_id"]
            payload = {"query": query}
            if image_file_id:
                payload["image_file_id"] = image_file_id
            response = client.post("/api/chat", headers=headers, json=payload)
            assert response.status_code == 200, f"Research query failed with HTTP {response.status_code}: {response.text[:300]}"
            result = response.json()
            answer = result.get("answer", "").strip()
            assert answer, "Coordinator returned an empty answer"
            assert any(term in answer.lower() for term in evidence_terms), (
                f"Coordinator answer did not include retrieved evidence for scenario {case_number + 1}"
            )
            if case_number == 0:
                lowered = answer.lower()
                assert "e2e_diabetes_study.pdf" in lowered, "Article citation omitted the source title"
                assert any(marker in lowered for marker in ("page 1", "p. 1", "p.1")), (
                    "Article citation omitted page 1"
                )
            assert result.get("review_id"), "Draft answer was not persisted for human review"
            reviews.append(result["review_id"])

        approval = client.post(
            f"/api/reviews/{reviews[0]}/approve",
            headers=headers,
            json={"answer": "Human-reviewed E2E research summary with verified page citation."},
        )
        assert approval.status_code == 200, f"Human approval failed with HTTP {approval.status_code}"
        assert approval.json().get("status") == "approved"
