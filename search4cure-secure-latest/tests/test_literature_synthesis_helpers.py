from app.services.literature_synthesis import _clip_article_text, _study_record, _verified_evidence


def test_verified_evidence_accepts_only_verbatim_quote_with_existing_page():
    pages = [{"page_number": 2, "text": "The cohort study reported lower fasting glucose after treatment."}]
    result = _verified_evidence([
        {"page_number": 2, "quote": "The cohort study reported lower fasting glucose after treatment."},
        {"page_number": 4, "quote": "This page does not exist in the source article text."},
        {"page_number": 2, "quote": "A fabricated but plausible scientific statement that is not present."},
    ], pages)
    assert result == [{
        "page_number": 2,
        "quote": "The cohort study reported lower fasting glucose after treatment.",
    }]


def test_article_truncation_retains_opening_and_ending_with_bounded_size():
    pages = [{"page_number": 1, "text": "BEGIN " + ("x" * 100)},
             {"page_number": 12, "text": ("y" * 100) + " END"}]
    text = _clip_article_text(pages, limit=120)
    assert len(text) <= 200  # includes the explicit omitted-middle marker
    assert "BEGIN" in text
    assert "END" in text


def test_study_record_keeps_source_citation_and_verified_quotes():
    material = {
        "title": "Study paper.pdf",
        "source_url": "https://example.org/study.pdf",
        "external_id": "doi:10.example/test",
        "pages": [{"page_number": 3, "text": "Randomized study found improved insulin sensitivity at week twelve."}],
    }
    result = _study_record(material, {
        "population": "Adults with type 2 diabetes",
        "study_design": "Randomized controlled trial",
        "sample_size": 80,
        "key_findings": ["Insulin sensitivity improved."],
        "limitations": ["Short follow up."],
        "relevance_score": 3,
        "evidence": [{"page_number": 3,
                      "quote": "Randomized study found improved insulin sensitivity at week twelve."}],
    })
    assert result["citation"].endswith("https://example.org/study.pdf)")
    assert result["evidence"][0]["citation"] == "Study paper.pdf, p. 3, https://example.org/study.pdf"
    assert result["sample_size"] == "80"
    assert result["relevance_score"] == 3
