"""Local HTTP adapter for the grounded extractive QA baseline."""
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from grounded_qa import DEFAULT_CORPUS, GroundedAnswerer, build_retriever, load_corpus
from http_limits import MAX_BODY_BYTES, PostBodyLimit

ModelName = Literal["bm25", "hybrid"]
MODELS: tuple[ModelName, ...] = ("bm25", "hybrid")


class AnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    question: str = Field(min_length=1, max_length=500)
    model: ModelName = "hybrid"

    @field_validator("question")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


class ErrorResponse(BaseModel):
    detail: str


class EvidenceResponse(BaseModel):
    doc_id: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str


class AnswerResponse(BaseModel):
    model: ModelName
    corpus_sha256: str
    status: Literal["evidence_found", "insufficient_evidence"]
    coverage: float = Field(ge=0, le=1, description="Weighted overlap, not confidence")
    reason: Literal["too_few_query_terms", "coverage_below_threshold", "coverage_gate_passed"]
    evidence: list[EvidenceResponse]


class SourceResponse(BaseModel):
    doc_id: str
    text: str
    corpus_sha256: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    document_count: int
    models: list[ModelName]
    corpus_sha256: str


@dataclass(frozen=True)
class Runtime:
    documents: dict[str, str]
    answerers: dict[ModelName, GroundedAnswerer]
    corpus_sha256: str


def corpus_digest(documents: dict[str, str]) -> str:
    """Fingerprint the indexed content, independent of JSON layout or key order."""
    canonical = json.dumps(documents, sort_keys=True, ensure_ascii=False,
                           separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def create_app(corpus_path: Path = DEFAULT_CORPUS) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        documents = load_corpus(corpus_path)
        # Build both indexes once per worker; requests only read these structures.
        answerers = {model: GroundedAnswerer(documents, build_retriever(documents, model))
                     for model in MODELS}
        app.state.qa = Runtime(documents, answerers, corpus_digest(documents))
        try:
            yield
        finally:
            del app.state.qa

    app = FastAPI(
        title="Grounded Extractive QA API",
        version="1.0.0",
        description="Local synthetic library-support demo; not an LLM or real library advice.",
        lifespan=lifespan,
    )

    app.add_middleware(PostBodyLimit)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, _error: RequestValidationError) -> JSONResponse:
        # Do not reflect question text, rejected field names or parser details.
        return JSONResponse({"detail": "Invalid request body"}, status_code=422)

    @app.get("/healthz", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        runtime: Runtime = request.app.state.qa
        return HealthResponse(status="ok", document_count=len(runtime.documents),
                              models=list(MODELS), corpus_sha256=runtime.corpus_sha256)

    @app.post(
        "/v1/answer", response_model=AnswerResponse,
        description=f"JSON request body limit: {MAX_BODY_BYTES} bytes before parsing.",
        responses={
            413: {"model": ErrorResponse, "description": "Request body too large"},
            422: {"model": ErrorResponse, "description": "Invalid request body"},
        },
    )
    def answer(payload: AnswerRequest, request: Request) -> AnswerResponse:
        runtime: Runtime = request.app.state.qa
        result = runtime.answerers[payload.model].answer(payload.question)
        return AnswerResponse(model=payload.model, corpus_sha256=runtime.corpus_sha256,
                              **asdict(result))

    @app.get("/v1/sources/{doc_id}", response_model=SourceResponse,
             responses={404: {"description": "Source ID not found"}})
    def source(doc_id: str, request: Request) -> SourceResponse:
        runtime: Runtime = request.app.state.qa
        if doc_id not in runtime.documents:
            raise HTTPException(status_code=404, detail="Source not found")
        return SourceResponse(doc_id=doc_id, text=runtime.documents[doc_id],
                              corpus_sha256=runtime.corpus_sha256)

    return app


app = create_app()
