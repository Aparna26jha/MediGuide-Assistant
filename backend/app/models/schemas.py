"""Pydantic request/response models for the API."""

from typing import Literal

from pydantic import BaseModel, Field


AudienceMode = Literal["clinical_staff", "patient_education", "insurance"]


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    mode: AudienceMode = "clinical_staff"
    summarize: bool = False


class SourceDocument(BaseModel):
    title: str
    category: str
    snippet: str
    full_text: str
    source_path: str
    score: float


class GuardrailResult(BaseModel):
    allowed: bool
    risk_level: Literal["low", "medium", "high", "blocked"]
    checks: list[str]
    disclaimer: str


class QueryResponse(BaseModel):
    answer: str
    summary: str | None = None
    grounded: bool
    sources: list[SourceDocument]
    guardrails: GuardrailResult
    mode: AudienceMode


class HealthResponse(BaseModel):
    status: str
    documents_indexed: int
    categories: dict[str, int]
    model: str


class ReindexResponse(BaseModel):
    status: str
    documents_indexed: int
    chunks_indexed: int


class PrescriptionExtraction(BaseModel):
    readable: bool
    document_type: str
    drugs: list[str]
    conditions: list[str]
    notes: str


class PrescriptionResponse(BaseModel):
    extraction: PrescriptionExtraction
    education: str
    summary: str | None = None
    sources: list[SourceDocument]
    grounded: bool
    guardrails: GuardrailResult
    disclaimer: str


class DocumentItem(BaseModel):
    title: str
    category: str
    category_label: str
    source_path: str
    snippet: str
    full_text: str
    chunk_count: int


class DocumentsResponse(BaseModel):
    total: int
    by_category: dict[str, int]
    documents: list[DocumentItem]


class VoiceAskResponse(BaseModel):
    transcription: str
    answer: str
    summary: str | None = None
    grounded: bool
    sources: list[SourceDocument]
    guardrails: GuardrailResult
    mode: AudienceMode


class AppointmentPrepRequest(BaseModel):
    condition: str = Field(..., min_length=3, max_length=500)
    mode: AudienceMode = "patient_education"


class AppointmentPrepResponse(BaseModel):
    condition: str
    questions: list[str]
    sources: list[SourceDocument]
    guardrails: GuardrailResult
    disclaimer: str


class SymptomRequest(BaseModel):
    symptoms: str = Field(..., min_length=3, max_length=1000)
    mode: AudienceMode = "patient_education"
    summarize: bool = False


class SymptomResponse(BaseModel):
    symptoms: str
    overview: str
    summary: str | None = None
    grounded: bool
    sources: list[SourceDocument]
    guardrails: GuardrailResult
    disclaimer: str
