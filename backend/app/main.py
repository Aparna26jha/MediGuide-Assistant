"""FastAPI entrypoint for the Healthcare RAG assistant."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.guardrails.safety import DISCLAIMER, enforce_grounding, evaluate_guardrails
from app.models.schemas import (
    AppointmentPrepRequest,
    AppointmentPrepResponse,
    DocumentItem,
    DocumentsResponse,
    GuardrailResult,
    HealthResponse,
    PrescriptionExtraction,
    PrescriptionResponse,
    QueryRequest,
    QueryResponse,
    ReindexResponse,
    SourceDocument,
    SymptomRequest,
    SymptomResponse,
    VoiceAskResponse,
)
from app.rag.knowledge import KnowledgeBase
from app.services.gemini import GeminiService
from app.services.prescription import PrescriptionService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("mediguide.api")

settings = get_settings()
kb: KnowledgeBase | None = None
llm: GeminiService | None = None
rx_service: PrescriptionService | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global kb, llm, rx_service
    if not settings.gemini_api_key or settings.gemini_api_key.startswith("your_"):
        raise RuntimeError("Set GEMINI_API_KEY in the .env file before starting the API.")

    kb = KnowledgeBase(settings)
    llm = GeminiService(settings)
    rx_service = PrescriptionService(settings)
    # Do NOT block API startup on Gemini embedding calls.
    # Index in a background thread so /health and /docs are available immediately.
    logger.info("API starting. Knowledge indexing will continue in the background.")
    kb.start_background_index(force=False)
    yield


app = FastAPI(
    title="MediGuide API",
    description="Clinical Knowledge and Patient Education Assistant with Healthcare RAG and safety guardrails.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["system"])
def root():
    return {
        "name": "MediGuide API",
        "status": "ok",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health():
    assert kb is not None
    status = "healthy" if kb.is_ready else kb.index_status
    if kb.index_error:
        status = "error"
    return HealthResponse(
        status=status,
        documents_indexed=kb.documents_indexed(),
        categories=kb.category_counts(),
        model=settings.gemini_model,
    )


@app.post("/reindex", response_model=ReindexResponse, tags=["system"])
def reindex():
    assert kb is not None
    if kb.index_status == "indexing":
        raise HTTPException(status_code=409, detail="Indexing already in progress.")
    try:
        docs, chunks = kb.index(force=True)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return ReindexResponse(status="reindexed", documents_indexed=docs, chunks_indexed=chunks)


@app.post("/ask", response_model=QueryResponse, tags=["assistant"])
def ask(payload: QueryRequest):
    assert kb is not None and llm is not None

    decision = evaluate_guardrails(payload.question)
    guardrails = GuardrailResult(
        allowed=decision.allowed,
        risk_level=decision.risk_level,  # type: ignore[arg-type]
        checks=decision.checks,
        disclaimer=decision.disclaimer,
    )

    if not decision.allowed:
        return QueryResponse(
            answer=decision.blocked_message or decision.disclaimer,
            summary=None,
            grounded=False,
            sources=[],
            guardrails=guardrails,
            mode=payload.mode,
        )

    if not kb.is_ready:
        raise HTTPException(
            status_code=503,
            detail=(
                "Knowledge base is still indexing. Wait a few seconds and try again. "
                f"Current status: {kb.index_status}"
                + (f" ({kb.index_error})" if kb.index_error else "")
            ),
        )

    chunks = kb.retrieve(decision.sanitized_question, mode=payload.mode)
    strong_chunks = [c for c in chunks if c.score >= 0.15] or chunks[:2]

    if not strong_chunks:
        answer, grounded = enforce_grounding("", has_sources=False)
        return QueryResponse(
            answer=answer,
            summary=None,
            grounded=grounded,
            sources=[],
            guardrails=guardrails,
            mode=payload.mode,
        )

    raw_answer = llm.generate_answer(decision.sanitized_question, payload.mode, strong_chunks)
    answer, grounded = enforce_grounding(raw_answer, has_sources=True)

    summary = None
    if payload.summarize:
        summary = llm.summarize(answer, payload.mode)

    sources = [
        SourceDocument(
            title=c.title,
            category=c.category,
            snippet=c.text[:280] + ("..." if len(c.text) > 280 else ""),
            full_text=c.text,
            source_path=c.source_path,
            score=c.score,
        )
        for c in strong_chunks
    ]

    return QueryResponse(
        answer=answer,
        summary=summary,
        grounded=grounded,
        sources=sources,
        guardrails=guardrails,
        mode=payload.mode,
    )


ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
ALLOWED_PDF_TYPE = "application/pdf"
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB


@app.post("/analyze-prescription", response_model=PrescriptionResponse, tags=["assistant"])
async def analyze_prescription(
    file: UploadFile = File(...),
    mode: str = Form(default="patient_education"),
    summarize: bool = Form(default=False),
):
    """
    Upload a prescription image (JPG/PNG/WEBP) or PDF.
    MediGuide extracts drug/condition names (no dosages) and returns
    approved patient education content from the knowledge base.
    """
    assert kb is not None and rx_service is not None

    if not kb.is_ready:
        raise HTTPException(status_code=503, detail="Knowledge base still indexing. Please wait.")

    content_type = (file.content_type or "").lower()
    file_bytes = await file.read()

    if len(file_bytes) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="File too large. Maximum is 10 MB.")

    # Extract drugs/conditions from the uploaded document
    if content_type in ALLOWED_IMAGE_TYPES:
        extraction_raw = rx_service.extract_from_image(file_bytes, content_type)
    elif content_type == ALLOWED_PDF_TYPE or (file.filename or "").lower().endswith(".pdf"):
        try:
            import io
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(file_bytes))
            pdf_text = "\n".join(
                page.extract_text() or "" for page in reader.pages
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Could not read PDF: {exc}") from exc
        extraction_raw = rx_service.extract_from_pdf_text(pdf_text)
    else:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Upload a JPG, PNG, WEBP image or a PDF.",
        )

    extraction = PrescriptionExtraction(
        readable=extraction_raw.get("readable", False),
        document_type=extraction_raw.get("document_type", "unknown"),
        drugs=extraction_raw.get("drugs", []),
        conditions=extraction_raw.get("conditions", []),
        notes=extraction_raw.get("notes", ""),
    )

    # Run guardrails on the combined search query derived from the prescription
    search_query = " ".join(extraction.conditions + extraction.drugs) or "prescription medication"
    decision = evaluate_guardrails(search_query)
    guardrails_result = GuardrailResult(
        allowed=decision.allowed,
        risk_level=decision.risk_level,  # type: ignore[arg-type]
        checks=decision.checks,
        disclaimer=decision.disclaimer,
    )

    blocked_response = PrescriptionResponse(
        extraction=extraction,
        education=decision.blocked_message or decision.disclaimer,
        summary=None,
        sources=[],
        grounded=False,
        guardrails=guardrails_result,
        disclaimer=DISCLAIMER,
    )

    if not decision.allowed:
        return blocked_response

    if not extraction.readable:
        blocked_response.education = (
            "The document could not be read or is not a recognised medical document. "
            "Please upload a clear image of a prescription or medical document.\n\n" + DISCLAIMER
        )
        return blocked_response

    # Search approved knowledge base using identified terms
    chunks = kb.retrieve(search_query, mode=mode, top_k=5)
    strong_chunks = [c for c in chunks if c.score >= 0.15] or chunks[:3]

    education = rx_service.generate_education(extraction.drugs, extraction.conditions, strong_chunks)

    summary: str | None = None
    if summarize:
        summary = rx_service.summarize_education(education) or None

    sources = [
        SourceDocument(
            title=c.title,
            category=c.category,
            snippet=c.text[:280] + ("..." if len(c.text) > 280 else ""),
            full_text=c.text,
            source_path=c.source_path,
            score=c.score,
        )
        for c in strong_chunks
    ]

    return PrescriptionResponse(
        extraction=extraction,
        education=education,
        summary=summary,
        sources=sources,
        grounded=bool(strong_chunks),
        guardrails=guardrails_result,
        disclaimer=DISCLAIMER,
    )


@app.get("/documents", response_model=DocumentsResponse, tags=["assistant"])
def list_documents():
    """Return all unique source documents in the knowledge base — for the Knowledge Explorer."""
    assert kb is not None
    if not kb.is_ready:
        raise HTTPException(status_code=503, detail="Knowledge base still indexing.")

    raw = kb.list_all()
    by_cat: dict[str, int] = {}
    items: list[DocumentItem] = []
    for d in raw:
        label = d.get("category_label", d.get("category", "Unknown"))
        by_cat[label] = by_cat.get(label, 0) + 1
        items.append(
            DocumentItem(
                title=d["title"],
                category=d["category"],
                category_label=d["category_label"],
                source_path=d["source_path"],
                snippet=d["snippet"],
                full_text=d["full_text"],
                chunk_count=d.get("chunk_count", 1),
            )
        )
    return DocumentsResponse(total=len(items), by_category=by_cat, documents=items)


ALLOWED_AUDIO_TYPES = {"audio/wav", "audio/wave", "audio/webm", "audio/mp4", "audio/ogg", "audio/mpeg"}


@app.post("/voice-ask", response_model=VoiceAskResponse, tags=["assistant"])
async def voice_ask(
    file: UploadFile = File(...),
    mode: str = Form(default="clinical_staff"),
    summarize: bool = Form(default=False),
):
    """
    Upload an audio recording → transcribe with Gemini → run full RAG pipeline.
    Returns the transcription, answer, sources, and guardrail results.
    """
    assert kb is not None and llm is not None

    if not kb.is_ready:
        raise HTTPException(status_code=503, detail="Knowledge base still indexing. Please wait.")

    audio_bytes = await file.read()
    if len(audio_bytes) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Audio file too large. Max 20 MB.")

    content_type = file.content_type or "audio/wav"
    transcription = llm.transcribe_audio(audio_bytes, content_type)

    if transcription.startswith("["):
        # unclear or error
        empty_decision = evaluate_guardrails("audio transcription")
        return VoiceAskResponse(
            transcription=transcription,
            answer="Could not transcribe the audio clearly. Please try again in a quiet environment.",
            summary=None,
            grounded=False,
            sources=[],
            guardrails=GuardrailResult(
                allowed=False,
                risk_level="low",
                checks=["audio_unclear"],
                disclaimer=empty_decision.disclaimer,
            ),
            mode=mode,  # type: ignore[arg-type]
        )

    decision = evaluate_guardrails(transcription)
    guardrails = GuardrailResult(
        allowed=decision.allowed,
        risk_level=decision.risk_level,  # type: ignore[arg-type]
        checks=decision.checks,
        disclaimer=decision.disclaimer,
    )

    if not decision.allowed:
        return VoiceAskResponse(
            transcription=transcription,
            answer=decision.blocked_message or decision.disclaimer,
            summary=None,
            grounded=False,
            sources=[],
            guardrails=guardrails,
            mode=mode,  # type: ignore[arg-type]
        )

    chunks = kb.retrieve(decision.sanitized_question, mode=mode)
    strong_chunks = [c for c in chunks if c.score >= 0.15] or chunks[:2]

    if not strong_chunks:
        answer, grounded = enforce_grounding("", has_sources=False)
    else:
        raw_answer = llm.generate_answer(decision.sanitized_question, mode, strong_chunks)
        answer, grounded = enforce_grounding(raw_answer, has_sources=True)

    summary: str | None = None
    if summarize and strong_chunks:
        summary = llm.summarize(answer, mode) or None

    sources = [
        SourceDocument(
            title=c.title,
            category=c.category,
            snippet=c.text[:280] + ("..." if len(c.text) > 280 else ""),
            full_text=c.text,
            source_path=c.source_path,
            score=c.score,
        )
        for c in strong_chunks
    ]

    return VoiceAskResponse(
        transcription=transcription,
        answer=answer,
        summary=summary,
        grounded=grounded,
        sources=sources,
        guardrails=guardrails,
        mode=mode,  # type: ignore[arg-type]
    )


@app.post("/appointment-prep", response_model=AppointmentPrepResponse, tags=["assistant"])
def appointment_prep(payload: AppointmentPrepRequest):
    """
    Enter a condition → MediGuide generates smart questions to ask your doctor,
    grounded in the approved clinical knowledge base.
    """
    assert kb is not None and llm is not None

    if not kb.is_ready:
        raise HTTPException(status_code=503, detail="Knowledge base still indexing. Please wait.")

    decision = evaluate_guardrails(payload.condition)
    guardrails = GuardrailResult(
        allowed=decision.allowed,
        risk_level=decision.risk_level,  # type: ignore[arg-type]
        checks=decision.checks,
        disclaimer=decision.disclaimer,
    )

    if not decision.allowed:
        return AppointmentPrepResponse(
            condition=payload.condition,
            questions=[decision.blocked_message or decision.disclaimer],
            sources=[],
            guardrails=guardrails,
            disclaimer=DISCLAIMER,
        )

    chunks = kb.retrieve(decision.sanitized_question, mode=payload.mode, top_k=5)
    strong_chunks = [c for c in chunks if c.score >= 0.15] or chunks[:3]

    questions = llm.generate_appointment_questions(
        payload.condition, payload.mode, strong_chunks
    )

    sources = [
        SourceDocument(
            title=c.title,
            category=c.category,
            snippet=c.text[:280] + ("..." if len(c.text) > 280 else ""),
            full_text=c.text,
            source_path=c.source_path,
            score=c.score,
        )
        for c in strong_chunks
    ]

    return AppointmentPrepResponse(
        condition=payload.condition,
        questions=questions,
        sources=sources,
        guardrails=guardrails,
        disclaimer=DISCLAIMER,
    )


@app.post("/symptom-educator", response_model=SymptomResponse, tags=["assistant"])
def symptom_educator(payload: SymptomRequest):
    """
    Enter symptoms → MediGuide provides a safe educational overview (never a diagnosis),
    grounded in approved clinical and patient-education sources.
    """
    assert kb is not None and llm is not None

    if not kb.is_ready:
        raise HTTPException(status_code=503, detail="Knowledge base still indexing. Please wait.")

    decision = evaluate_guardrails(payload.symptoms)
    guardrails = GuardrailResult(
        allowed=decision.allowed,
        risk_level=decision.risk_level,  # type: ignore[arg-type]
        checks=decision.checks,
        disclaimer=decision.disclaimer,
    )

    if not decision.allowed:
        return SymptomResponse(
            symptoms=payload.symptoms,
            overview=decision.blocked_message or decision.disclaimer,
            summary=None,
            grounded=False,
            sources=[],
            guardrails=guardrails,
            disclaimer=DISCLAIMER,
        )

    chunks = kb.retrieve(decision.sanitized_question, mode=payload.mode, top_k=5)
    strong_chunks = [c for c in chunks if c.score >= 0.15] or chunks[:3]

    if not strong_chunks:
        overview, grounded = enforce_grounding("", has_sources=False)
    else:
        raw = llm.generate_symptom_overview(payload.symptoms, payload.mode, strong_chunks)
        overview, grounded = enforce_grounding(raw, has_sources=True)

    summary: str | None = None
    if payload.summarize and strong_chunks:
        summary = llm.summarize(overview, payload.mode) or None

    sources = [
        SourceDocument(
            title=c.title,
            category=c.category,
            snippet=c.text[:280] + ("..." if len(c.text) > 280 else ""),
            full_text=c.text,
            source_path=c.source_path,
            score=c.score,
        )
        for c in strong_chunks
    ]

    return SymptomResponse(
        symptoms=payload.symptoms,
        overview=overview,
        summary=summary,
        grounded=grounded,
        sources=sources,
        guardrails=guardrails,
        disclaimer=DISCLAIMER,
    )
