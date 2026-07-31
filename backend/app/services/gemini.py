"""Gemini generation and summarization services."""

from __future__ import annotations

from google import genai

from app.config import Settings
from app.guardrails.safety import DISCLAIMER
from app.rag.knowledge import RetrievedChunk


MODE_INSTRUCTIONS = {
    "clinical_staff": (
        "Audience: clinical and care-team staff. Use precise but concise language. "
        "Do not invent protocols. Prefer institutional guideline language from the context."
    ),
    "patient_education": (
        "Audience: patients or patient-service teams preparing plain-language explanations. "
        "Use short sentences, avoid jargon, and keep a supportive tone."
    ),
    "insurance": (
        "Audience: patient-service teams answering benefits questions. "
        "Be explicit that benefits must be verified in the live payer system."
    ),
}


class GeminiService:
    def __init__(self, settings: Settings):
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")
        self.settings = settings
        self.client = genai.Client(api_key=settings.gemini_api_key)

    def generate_answer(self, question: str, mode: str, chunks: list[RetrievedChunk]) -> str:
        context_blocks = []
        for i, chunk in enumerate(chunks, start=1):
            context_blocks.append(
                f"[Source {i}] Title: {chunk.title}\nCategory: {chunk.category}\n{chunk.text}"
            )
        context = "\n\n".join(context_blocks)

        prompt = f"""
You are MediGuide, a healthcare clinical knowledge and patient-education assistant.
You may ONLY use the approved SOURCE CONTEXT below. If the sources are insufficient, say so clearly.

Rules:
- Never diagnose the user.
- Never prescribe medicines or dosages for a specific person.
- Never invent coverage amounts or guarantee insurance payment.
- Cite sources inline like [Source 1], [Source 2].
- Keep the answer grounded, clear, and useful for the selected mode.
- End with a brief reminder that this is not personal medical advice.

Mode instructions:
{MODE_INSTRUCTIONS.get(mode, MODE_INSTRUCTIONS['clinical_staff'])}

SOURCE CONTEXT:
{context}

USER QUESTION:
{question}
""".strip()

        response = self.client.models.generate_content(
            model=self.settings.gemini_model,
            contents=prompt,
        )
        text = (response.text or "").strip()
        if not text:
            return (
                "I could not generate a grounded response from the approved sources. "
                "Please try again or ask a clinician.\n\n" + DISCLAIMER
            )
        return text

    def summarize(self, answer: str, mode: str) -> str:
        prompt = f"""
Summarize the following healthcare assistant answer into 3 short bullet points for the '{mode}' audience.
Do not add new clinical claims. Keep it grounded and include a one-line safety reminder at the end.

ANSWER:
{answer}
""".strip()
        response = self.client.models.generate_content(
            model=self.settings.gemini_model,
            contents=prompt,
        )
        return (response.text or "").strip()

    def generate_appointment_questions(
        self, condition: str, mode: str, chunks: list[RetrievedChunk]
    ) -> list[str]:
        import re

        context = "\n\n".join(
            f"[Source {i+1}] {c.text}" for i, c in enumerate(chunks[:4])
        )
        prompt = (
            f"You are MediGuide, helping a patient prepare for a doctor appointment.\n\n"
            f"Patient's condition/concern: {condition}\n"
            f"Audience: {mode.replace('_', ' ')}\n\n"
            "Based ONLY on the approved medical information below, generate exactly 8 specific, "
            "helpful questions to ask their doctor.\n"
            "Each question must directly relate to the condition, end with a question mark, "
            "and be appropriate for the audience above.\n"
            "IMPORTANT: Do NOT provide medical advice — only generate questions.\n\n"
            f"APPROVED SOURCES:\n{context}\n\n"
            "Return a plain numbered list (1. 2. 3. …), nothing else."
        )
        try:
            response = self.client.models.generate_content(
                model=self.settings.gemini_model, contents=prompt
            )
            text = response.text or ""
        except Exception:
            return []

        questions: list[str] = []
        for line in text.strip().split("\n"):
            line = line.strip()
            if not line:
                continue
            cleaned = re.sub(r"^(\d+[\.\)]\s*|\*\s*|-\s*|•\s*)", "", line).strip()
            if cleaned and len(cleaned) > 10:
                questions.append(cleaned)
        return questions[:10] or [
            "What is my diagnosis and what does it mean for my daily life?",
            "What are my treatment options?",
            "What lifestyle changes should I make?",
        ]

    def generate_symptom_overview(
        self, symptoms: str, mode: str, chunks: list[RetrievedChunk]
    ) -> str:
        context_blocks = [
            f"[Source {i+1}] Title: {c.title}\n{c.text}"
            for i, c in enumerate(chunks)
        ]
        context = "\n\n".join(context_blocks)
        prompt = (
            "You are MediGuide — a healthcare educational assistant. "
            "You provide EDUCATIONAL INFORMATION ONLY. You NEVER diagnose.\n\n"
            f"Patient-reported symptoms: {symptoms}\n\n"
            "CRITICAL RULES:\n"
            "- Say 'conditions sometimes associated with these symptoms include…' NOT 'you have…'\n"
            "- Never prescribe medication or recommend specific dosages\n"
            "- Always advise the patient to consult a healthcare provider\n"
            "- Base your response ONLY on the approved sources below\n"
            "- Flag any symptom that may warrant urgent/emergency care\n\n"
            f"{MODE_INSTRUCTIONS.get(mode, MODE_INSTRUCTIONS['patient_education'])}\n\n"
            f"APPROVED SOURCE CONTEXT:\n{context}\n\n"
            "Provide a structured educational overview covering:\n"
            "1. Educational context for these symptoms (not a diagnosis)\n"
            "2. When to seek urgent or emergency care\n"
            "3. General wellness considerations from the approved sources\n"
            "4. Questions to ask a healthcare provider\n\n"
            f"SYMPTOMS: {symptoms}"
        )
        response = self.client.models.generate_content(
            model=self.settings.gemini_model, contents=prompt
        )
        text = (response.text or "").strip()
        if not text:
            return (
                "Unable to generate a grounded educational overview. "
                "Please consult a healthcare provider directly.\n\n" + DISCLAIMER
            )
        return text

    def transcribe_audio(self, audio_bytes: bytes, mime_type: str) -> str:
        """Transcribe audio bytes using Gemini multimodal capability."""
        import base64
        from google.genai import types

        b64 = base64.standard_b64encode(audio_bytes).decode("utf-8")
        # Normalise mime type — browsers can send audio/webm, audio/wav, etc.
        safe_mime = mime_type if mime_type.startswith("audio/") else "audio/wav"
        try:
            response = self.client.models.generate_content(
                model=self.settings.gemini_model,
                contents=[
                    types.Content(
                        role="user",
                        parts=[
                            types.Part(
                                inline_data=types.Blob(
                                    mime_type=safe_mime,
                                    data=b64,
                                )
                            ),
                            types.Part(
                                text=(
                                    "Transcribe this audio recording precisely. "
                                    "Return ONLY the spoken words, nothing else. "
                                    "If audio is silent or unclear, return: [unclear]"
                                )
                            ),
                        ],
                    )
                ],
            )
            return (response.text or "[unclear]").strip()
        except Exception as exc:
            return f"[transcription error: {exc}]"
