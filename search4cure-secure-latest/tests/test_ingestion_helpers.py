from app.ingestion.file_utils import safe_stem


def test_safe_stem_removes_path_and_special_characters():
    assert safe_stem("../../my research paper?.pdf") == "my_research_paper_"


def test_safe_stem_handles_empty_or_only_path_input():
    assert safe_stem("../../") == "upload"
