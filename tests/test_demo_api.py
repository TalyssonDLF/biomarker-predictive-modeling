import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient
from biomarker_modeling.demo_api import create_app


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(n_patients=200, extended=False)) as test_client:
        yield test_client


def test_dashboard_and_assets(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "DADOS SINTÉTICOS" in page.text
    assert "script-src 'self'" in page.headers["content-security-policy"]
    assert client.get("/assets/app.js").status_code == 200
    assert client.get("/assets/styles.css").status_code == 200


def test_overview_and_case_contract(client):
    overview = client.get("/api/overview").json()
    assert overview["version"] == "0.6.0"
    assert overview["biomarkers"] == 17
    assert overview["cross_sectional_features"] + overview["longitudinal_features"] == 125
    cases = client.get("/api/cases").json()
    assert len(cases) == 6
    for summary in cases:
        case = client.get("/api/cases/" + summary["id"]).json()
        assert case["scope"] == "synthetic_only_not_clinical_performance"
        assert len(case["timeline"]) == 4
        assert len(case["cross_sectional"]) == 40
        assert len(case["longitudinal"]) == 85
        assert "prediction" not in case
    assert client.get("/api/cases/unknown").status_code == 404
    assert client.post("/api/cases", json={}).status_code == 405


def test_experiment_and_download(client):
    assert client.get("/api/health").json()["status"] == "ready"
    experiment = client.get("/api/experiment").json()
    assert sum(experiment["partitions"].values()) == 200
    assert len(experiment["models"]) == 4
    assert all("curves" in model for model in experiment["models"].values())
    report = client.get("/api/experiment/report")
    assert report.status_code == 200
    assert "attachment" in report.headers["content-disposition"]
    assert "Synthetic research only" in report.text


def test_document_routes(client):
    assert len(client.get("/api/documents").json()) == 2
    pdf = client.get("/api/documents/text/pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    inspection = client.get("/api/documents/text/inspection").json()
    assert inspection["verified"]
    normalized = client.get("/api/documents/text/normalized").json()
    assert normalized["features"]["hemoglobin"] == pytest.approx(13)
    assert client.get("/api/documents/unknown/inspection").status_code == 404
    assert client.post("/api/documents", files={"file": ("test.pdf", b"dummy")}).status_code == 405
    scanned = client.get("/api/documents/scanned/inspection").json()
    assert client.get("/api/documents/scanned/normalized").status_code == (200 if scanned["verified"] else 409)
