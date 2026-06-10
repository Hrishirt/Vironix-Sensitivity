"""FastAPI application exposing drug-sensitivity predictions."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from drug_pipeline.api.schemas import HealthResponse, PredictRequest, PredictResponse
from drug_pipeline.api.service import ArtifactsNotFound, InferenceService, get_service
from drug_pipeline.config import get_settings
from drug_pipeline.db.session import init_db
from drug_pipeline.logging_conf import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialise DB (best effort) and warm the model cache.
    init_db()
    try:
        get_service()
        logger.info("Models loaded; API ready.")
    except ArtifactsNotFound as exc:
        logger.warning("Starting without models: %s", exc)
    yield


app = FastAPI(
    title="Drug Sensitivity Prediction API",
    version="0.1.0",
    description=(
        "Predict cancer cell-line sensitivity to a drug (ln IC50), classify "
        "sensitive/resistant, surface SHAP gene & drug drivers, and generate a "
        "plain-English rationale."
    ),
    lifespan=lifespan,
)

STATIC_DIR = Path(__file__).parent / "static"
STUDIO_DIR = STATIC_DIR / "studio"

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
if STUDIO_DIR.exists():
    app.mount("/studio", StaticFiles(directory=STUDIO_DIR), name="studio")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Serve the React studio dashboard."""
    if STUDIO_DIR.exists():
        return FileResponse(STUDIO_DIR / "index.html")
    return FileResponse(STATIC_DIR / "index.html")


def _service() -> InferenceService:
    try:
        return get_service()
    except ArtifactsNotFound as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    try:
        svc = get_service()
        is_synth = bool(svc.manifest.get("use_synthetic_data", False))
        return HealthResponse(
            status="ok",
            models_loaded=True,
            data_mode="synthetic" if is_synth else "real",
            n_cell_lines=len(svc.cell_name_to_cosmic),
            n_drugs=len(svc.drugs),
            n_features=len(svc.feature_names),
            database="configured" if settings.sqlalchemy_url else "none",
        )
    except ArtifactsNotFound:
        return HealthResponse(
            status="degraded",
            models_loaded=False,
            n_cell_lines=0,
            n_drugs=0,
            n_features=0,
            database="configured" if settings.sqlalchemy_url else "none",
        )


@app.get("/cell-lines")
def cell_lines(limit: int = 100) -> dict:
    svc = _service()
    names = svc.list_cell_lines()
    return {"count": len(names), "cell_lines": names[:limit]}


@app.get("/drugs")
def drugs(limit: int = 100) -> dict:
    svc = _service()
    cols = [
        c
        for c in ("drug_id", "drug_name", "smiles", "target", "target_pathway")
        if c in svc.drugs.columns
    ]
    records = svc.drugs[cols].head(limit).to_dict(orient="records")
    return {"count": len(svc.drugs), "drugs": records}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    svc = _service()
    try:
        result = svc.predict(
            cell_line=req.cell_line,
            smiles=req.smiles,
            model=req.model,
            drug_name=req.drug_name,
            include_summary=req.include_summary,
            top_k=req.top_k,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return PredictResponse(**result)
