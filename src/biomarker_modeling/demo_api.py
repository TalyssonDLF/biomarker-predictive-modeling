"""Local, read-only synthetic research demonstration. Never accept patient data."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from threadpoolctl import threadpool_limits

from . import __version__
from .demo_data import make_cases, LABELS, SCOPE
from .panel import FEATURE_CODES, ALL_FEATURES
from .longitudinal import LONGITUDINAL_FEATURES
from .model_registry import BASE_MODELS, OPTIONAL_MODELS
from .longitudinal_benchmark import run
from .reporting import render_html
from .document_engine import FIXTURES, make_pdf, inspect_fixture, normalized_preview

WEB = Path(__file__).parent / "web"


def create_app(*, n_patients: int = 500, extended: bool = True):
    """Precompute one bounded artificial benchmark at startup, not per request."""
    if not 200 <= n_patients <= 2000:
        raise ValueError("Demo cohort must contain 200–2000 artificial patients")

    @asynccontextmanager
    async def lifespan(app):
        app.state.cases = make_cases()
        app.state.documents = {}
        for kind in FIXTURES:
            pdf = make_pdf(kind)
            app.state.documents[kind] = (pdf, inspect_fixture(kind, pdf))
        with threadpool_limits(limits=1):
            app.state.report = run(seed=42, n_patients=n_patients, extended=extended)
        yield

    app = FastAPI(title="Biomarker Predictive Modeling — Research API",
                  version=__version__, lifespan=lifespan,
                  description="Read-only artificial research data. Not for patient care.")

    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cache-Control"] = "no-store"
        # Swagger has its own external assets; dashboard is strictly same-origin.
        if request.url.path not in ("/docs", "/redoc"):
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; script-src 'self'; style-src 'self'; "
                "img-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
            )
        return response

    @app.get("/", include_in_schema=False)
    def dashboard():
        return FileResponse(WEB / "index.html", media_type="text/html")

    @app.get("/api/health")
    def health():
        return {"status": "ready", "version": __version__, "scope": SCOPE}

    @app.get("/api/overview")
    def overview():
        return {
            "scope": SCOPE, "version": __version__,
            "biomarkers": len(FEATURE_CODES), "cross_sectional_features": len(ALL_FEATURES),
            "longitudinal_features": len(LONGITUDINAL_FEATURES),
            "model_families": list(BASE_MODELS + OPTIONAL_MODELS),
            "labels": LABELS, "cohort_size": n_patients,
            "evaluated_configurations": len(app.state.report["models"]),
            "demo_cases": len(app.state.cases),
        }

    @app.get("/api/cases")
    def cases():
        return [{"id": case["id"], "label": case["label"],
                 "available_measurements": case["available_measurements"]}
                for case in app.state.cases.values()]

    @app.get("/api/cases/{case_id}")
    def case(case_id: str):
        if case_id not in app.state.cases:
            raise HTTPException(status_code=404, detail="Unknown synthetic case")
        return app.state.cases[case_id]

    @app.get("/api/experiment")
    def experiment():
        return app.state.report

    @app.get("/api/experiment/report", response_class=HTMLResponse)
    def report():
        return HTMLResponse(render_html(app.state.report), headers={
            "Content-Disposition": 'attachment; filename="synthetic-research-report.html"'
        })

    def document(kind):
        if kind not in app.state.documents:
            raise HTTPException(status_code=404, detail="Unknown synthetic document")
        return app.state.documents[kind]

    @app.get("/api/documents")
    def documents():
        return [{"id": kind, "method": inspection["method"], "verified": inspection["verified"]}
                for kind, (_, inspection) in app.state.documents.items()]

    @app.get("/api/documents/{kind}/pdf")
    def document_pdf(kind: str):
        pdf, _ = document(kind)
        return Response(pdf, media_type="application/pdf", headers={
            "Content-Disposition": f'attachment; filename="synthetic-{kind}.pdf"'
        })

    @app.get("/api/documents/{kind}/inspection")
    def document_inspection(kind: str):
        _, inspection = document(kind)
        return inspection

    @app.get("/api/documents/{kind}/normalized")
    def document_normalized(kind: str):
        _, inspection = document(kind)
        try:
            return normalized_preview(inspection)
        except ValueError:
            raise HTTPException(status_code=409, detail="Unverified synthetic extraction") from None

    app.mount("/assets", StaticFiles(directory=WEB), name="assets")
    return app


app = create_app()
