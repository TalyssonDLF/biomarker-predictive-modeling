import shutil
import pytest

pytest.importorskip("fitz")
from biomarker_modeling.document_engine import (
    make_pdf, inspect_fixture, normalized_preview, parse_row
)


def test_text_fixture_roundtrip():
    result = inspect_fixture("text")
    assert result["verified"], result["issues"]
    assert len(result["sha256"]) == 64
    assert all(r["page"] == 1 and len(r["bbox"]) == 4 for r in result["rows"])
    normalized = normalized_preview(result)
    assert normalized["features"]["hemoglobin"] == pytest.approx(13)
    assert normalized["features"]["creatinine"] == pytest.approx(1.2)
    assert normalized["features"]["platelets"] is None


@pytest.mark.parametrize("text", [
    "718-7 | 13O | g/L | 120 | 160",
    "718-7 | 130 | mg/dL | 120 | 160",
    "718-7 | 130 | g/L | 160 | 120",
    "718-7 | 130 | g/L | 120 | 160 extra",
])
def test_invalid_rows_rejected(text):
    with pytest.raises(ValueError):
        parse_row(text)


def test_mismatched_fixture_blocks_normalization():
    result = inspect_fixture("text", make_pdf("scanned"))
    assert not result["verified"]
    with pytest.raises(ValueError):
        normalized_preview(result)


def test_scanned_fixture_and_ocr_fail_closed():
    import fitz
    pdf = make_pdf("scanned")
    with fitz.open(stream=pdf, filetype="pdf") as doc:
        assert not doc[0].get_text().strip()
    result = inspect_fixture("scanned", pdf)
    assert result["method"] == "tesseract_ocr"
    assert len(result["rows"]) == 4
    if result["verified"]:
        assert normalized_preview(result)["features"]["hemoglobin"] == pytest.approx(13)
    else:
        assert result["issues"]
        with pytest.raises(ValueError):
            normalized_preview(result)
    if not shutil.which("tesseract"):
        assert not result["verified"]
