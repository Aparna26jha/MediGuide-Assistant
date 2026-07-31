"""Document loading, chunking, embeddings, and retrieval (Healthcare RAG)."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path

# Quiet Chroma telemetry noise in student demos
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
from chromadb.api.models.Collection import Collection
from google import genai

from app.config import Settings

logger = logging.getLogger("mediguide.rag")

CATEGORY_LABELS = {
    "clinical_guidelines": "Clinical Guidelines",
    "insurance_policies": "Insurance Policies",
    "patient_education": "Patient Education",
}

EMBED_DIMS = 768


@dataclass
class RetrievedChunk:
    title: str
    category: str
    text: str
    score: float
    source_path: str


class GeminiEmbeddingFunction:
    """Embedding helper using batched Gemini embeddings."""

    def __init__(self, client: genai.Client, model: str):
        self._client = client
        self._model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        result = self._client.models.embed_content(
            model=self._model,
            contents=texts,
            config={"output_dimensionality": EMBED_DIMS},
        )
        return [list(item.values) for item in result.embeddings]

    def embed_query(self, text: str) -> list[float]:
        result = self._client.models.embed_content(
            model=self._model,
            contents=text,
            config={"output_dimensionality": EMBED_DIMS},
        )
        return list(result.embeddings[0].values)


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            split_at = text.rfind("\n\n", start, end)
            if split_at <= start:
                split_at = text.rfind(". ", start, end)
            if split_at > start:
                end = split_at + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        # Stop once we reach the end — otherwise overlap creates hundreds of near-duplicate tails.
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


class KnowledgeBase:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.data_dir = Path(settings.data_dir)
        self.client = genai.Client(api_key=settings.gemini_api_key)
        self.embedder = GeminiEmbeddingFunction(self.client, settings.embedding_model)
        self.chroma = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self.collection: Collection = self.chroma.get_or_create_collection(
            name="healthcare_knowledge",
            metadata={"hnsw:space": "cosine"},
        )
        self._lock = threading.Lock()
        self.index_status = "idle"
        self.index_error: str | None = None
        self.is_ready = self.collection.count() > 0

    def category_counts(self) -> dict[str, int]:
        counts = {label: 0 for label in CATEGORY_LABELS.values()}
        if self.collection.count() == 0:
            return counts
        raw = self.collection.get(include=["metadatas"])
        titles: dict[str, set[str]] = {label: set() for label in counts}
        for meta in raw.get("metadatas") or []:
            label = meta.get("category_label", "Unknown")
            titles.setdefault(label, set()).add(meta.get("title", ""))
        return {k: len(v) for k, v in titles.items()}

    def documents_indexed(self) -> int:
        return sum(self.category_counts().values())

    def _corpus_fingerprint(self, files: list[Path]) -> str:
        fingerprint = hashlib.sha256()
        for path in files:
            fingerprint.update(path.read_bytes())
            fingerprint.update(str(path).encode())
        return fingerprint.hexdigest()

    def _existing_fingerprint(self) -> str | None:
        if self.collection.count() == 0:
            return None
        existing = self.collection.get(include=["metadatas"], limit=1)
        if existing.get("metadatas"):
            return existing["metadatas"][0].get("corpus_fingerprint")
        return None

    def index(self, force: bool = False) -> tuple[int, int]:
        with self._lock:
            return self._index_locked(force=force)

    def _index_locked(self, force: bool = False) -> tuple[int, int]:
        self.index_status = "indexing"
        self.index_error = None
        self.is_ready = False
        try:
            files = sorted(self.data_dir.rglob("*.md"))
            if not files:
                raise FileNotFoundError(f"No markdown knowledge files found in {self.data_dir}")

            digest = self._corpus_fingerprint(files)
            current = self._existing_fingerprint()
            if not force and current == digest and self.collection.count() > 0:
                logger.info("Knowledge base already indexed (%s chunks). Skipping.", self.collection.count())
                self.index_status = "ready"
                self.is_ready = True
                return self.documents_indexed(), self.collection.count()

            logger.info("Indexing %s knowledge files...", len(files))
            self.chroma.delete_collection("healthcare_knowledge")
            self.collection = self.chroma.get_or_create_collection(
                name="healthcare_knowledge",
                metadata={"hnsw:space": "cosine"},
            )

            ids: list[str] = []
            documents: list[str] = []
            metadatas: list[dict] = []

            for path in files:
                rel = path.relative_to(self.data_dir)
                category_key = rel.parts[0] if rel.parts else "unknown"
                category_label = CATEGORY_LABELS.get(category_key, category_key)
                text = path.read_text(encoding="utf-8")
                title = path.stem.replace("_", " ").title()
                first_line = text.splitlines()[0].lstrip("# ").strip() if text else title
                if first_line:
                    title = first_line

                for idx, chunk in enumerate(
                    chunk_text(text, self.settings.chunk_size, self.settings.chunk_overlap)
                ):
                    chunk_id = hashlib.md5(f"{path}:{idx}:{chunk[:40]}".encode()).hexdigest()
                    ids.append(chunk_id)
                    documents.append(chunk)
                    metadatas.append(
                        {
                            "title": title,
                            "category": category_key,
                            "category_label": category_label,
                            "source_path": str(rel),
                            "chunk_index": idx,
                            "corpus_fingerprint": digest,
                        }
                    )

            batch_size = 16
            total = len(documents)
            for i in range(0, total, batch_size):
                batch_docs = documents[i : i + batch_size]
                batch_ids = ids[i : i + batch_size]
                batch_meta = metadatas[i : i + batch_size]
                logger.info("Embedding chunks %s-%s of %s...", i + 1, i + len(batch_docs), total)
                embeddings = self.embedder.embed_documents(batch_docs)
                self.collection.add(
                    ids=batch_ids,
                    documents=batch_docs,
                    metadatas=batch_meta,
                    embeddings=embeddings,
                )

            self.index_status = "ready"
            self.is_ready = True
            logger.info("Indexing complete: %s docs, %s chunks.", len(files), total)
            return len(files), total
        except Exception as exc:
            self.index_status = "error"
            self.index_error = str(exc)
            self.is_ready = self.collection.count() > 0
            logger.exception("Indexing failed: %s", exc)
            raise

    def start_background_index(self, force: bool = False) -> None:
        if self.index_status == "indexing":
            return

        def _runner() -> None:
            try:
                self.index(force=force)
            except Exception:
                # Error already logged and stored on self
                pass

        thread = threading.Thread(target=_runner, name="mediguide-indexer", daemon=True)
        thread.start()

    def list_all(self) -> list[dict]:
        """Return one entry per unique source document (not per chunk) sorted by category + title."""
        if not self.is_ready or self.collection.count() == 0:
            return []
        result = self.collection.get(include=["documents", "metadatas"])
        docs_list = result.get("documents") or []
        metas_list = result.get("metadatas") or []

        seen: dict[str, dict] = {}
        for doc, meta in zip(docs_list, metas_list):
            path = meta.get("source_path", "")
            if path not in seen:
                seen[path] = {
                    "title": meta.get("title", "Untitled"),
                    "category": meta.get("category", "unknown"),
                    "category_label": meta.get("category_label", "Unknown"),
                    "source_path": path,
                    "snippet": doc[:300],
                    "full_text": doc,
                    "chunk_count": 1,
                }
            else:
                seen[path]["chunk_count"] += 1
                if len(seen[path]["full_text"]) < 6000:
                    seen[path]["full_text"] += "\n\n" + doc

        return sorted(seen.values(), key=lambda x: (x["category"], x["title"]))

    def retrieve(self, query: str, mode: str, top_k: int | None = None) -> list[RetrievedChunk]:
        if not self.is_ready or self.collection.count() == 0:
            return []

        k = top_k or self.settings.top_k
        allowed_categories = {
            "clinical_staff": {"clinical_guidelines", "insurance_policies"},
            "patient_education": {"patient_education", "insurance_policies"},
            "insurance": {"insurance_policies"},
        }.get(mode, {"clinical_guidelines", "insurance_policies", "patient_education"})

        query_embedding = self.embedder.embed_query(query)
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=max(k * 3, 8),
            include=["documents", "metadatas", "distances"],
        )

        chunks: list[RetrievedChunk] = []
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        for doc, meta, dist in zip(docs, metas, distances):
            if meta.get("category") not in allowed_categories:
                continue
            score = float(1.0 - dist) if dist is not None else 0.0
            chunks.append(
                RetrievedChunk(
                    title=meta.get("title", "Untitled"),
                    category=meta.get("category_label", meta.get("category", "Unknown")),
                    text=doc,
                    score=round(score, 4),
                    source_path=meta.get("source_path", ""),
                )
            )
            if len(chunks) >= k:
                break
        return chunks
