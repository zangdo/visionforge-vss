"""Multimodal video keyframe retriever (SigLIP/CLIP & local hash-vector embedder) + Recall@K."""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from visionforge.data.schema import BoundingBox, FrameRecord, VideoQASample


class SearchHit(BaseModel):
    """Single ranked video keyframe search result."""

    frame_id: str
    video_id: str
    timestamp_s: float
    score: float
    caption: str
    detected_labels: list[str] = Field(default_factory=list)


class RetrievalMetrics(BaseModel):
    """Standard video retrieval benchmark metrics."""

    total_queries: int
    recall_at_1: float
    recall_at_5: float
    mrr: float


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class EmbedderBackend(ABC):
    """Abstract multimodal embedder for text queries and video keyframes."""

    @abstractmethod
    def embed_text(self, text: str) -> list[float]:
        """Encode a text query or frame metadata description into an L2-normalized vector."""

    def embed_frame(
        self,
        frame: FrameRecord,
        boxes: list[BoundingBox],
        image: Any = None,
    ) -> list[float]:
        """Encode a frame using caption + tracked object labels (or image when SigLIP active)."""
        labels = sorted({b.label.replace("_", " ") for b in boxes})
        rich_text = f"{frame.caption} Objects: {', '.join(labels)}."
        return self.embed_text(rich_text)


class DeterministicTextEmbedder(EmbedderBackend):
    """Fast zero-dependency hashed token+bigram vector embedder for CPU/CI and metadata fusion."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def embed_text(self, text: str) -> list[float]:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        vec = [0.0] * self.dim
        features = list(tokens) + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest()
            idx = int.from_bytes(digest, "big") % self.dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 0.0 else vec


class SigLIPEmbedderBackend(EmbedderBackend):
    """Real open_clip SigLIP / CLIP multimodal embedder for Colab T4 / L4 / A100."""

    def __init__(self, model_name: str = "ViT-B-16-SigLIP", pretrained: str = "webli") -> None:
        try:
            import open_clip
            import torch
        except ImportError as exc:
            raise RuntimeError("open_clip not installed. Run: pip install -e '.[vlm]'") from exc

        self._torch = torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model, _, self._preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self._device
        )
        self._model.eval()
        self._tokenizer = open_clip.get_tokenizer(model_name)

    def embed_text(self, text: str) -> list[float]:
        with self._torch.no_grad():
            tok = self._tokenizer([text]).to(self._device)
            feat = self._model.encode_text(tok)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            return feat[0].cpu().tolist()

    def embed_frame(
        self,
        frame: FrameRecord,
        boxes: list[BoundingBox],
        image: Any = None,
    ) -> list[float]:
        if image is None:
            return super().embed_frame(frame, boxes)
        with self._torch.no_grad():
            img_t = self._preprocess(image).unsqueeze(0).to(self._device)
            feat = self._model.encode_image(img_t)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            return feat[0].cpu().tolist()


class VideoSearchIndex:
    """In-memory vector index for semantic natural-language video keyframe retrieval."""

    def __init__(self, embedder: EmbedderBackend | None = None) -> None:
        self.embedder = embedder or DeterministicTextEmbedder()
        self._entries: list[tuple[FrameRecord, list[str], list[float]]] = []

    def add_frame(
        self,
        frame: FrameRecord,
        boxes: list[BoundingBox],
        image: Any = None,
    ) -> list[float]:
        vec = self.embedder.embed_frame(frame, boxes, image=image)
        labels = sorted({b.label for b in boxes})
        self._entries.append((frame, labels, vec))
        return vec

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        video_id: str | None = None,
    ) -> list[SearchHit]:
        q_vec = self.embedder.embed_text(query)
        scored: list[tuple[float, FrameRecord, list[str]]] = []
        for frame, labels, vec in self._entries:
            if video_id is not None and frame.video_id != video_id:
                continue
            sim = _cosine_similarity(q_vec, vec)
            scored.append((sim, frame, labels))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            SearchHit(
                frame_id=frame.frame_id,
                video_id=frame.video_id,
                timestamp_s=frame.timestamp_s,
                score=round(sim, 4),
                caption=frame.caption,
                detected_labels=labels,
            )
            for sim, frame, labels in scored[:top_k]
        ]


def evaluate_retrieval(index: VideoSearchIndex, queries: list[VideoQASample]) -> RetrievalMetrics:
    """Compute Recall@1, Recall@5, and Mean Reciprocal Rank (MRR) on Video QA queries."""
    if not queries:
        return RetrievalMetrics(total_queries=0, recall_at_1=0.0, recall_at_5=0.0, mrr=0.0)

    r1_hits = 0
    r5_hits = 0
    rr_sum = 0.0

    for q in queries:
        hits = index.search(q.question, top_k=10, video_id=q.video_id)
        rel_set = set(q.relevant_frame_ids)
        if hits and hits[0].frame_id in rel_set:
            r1_hits += 1
        if any(h.frame_id in rel_set for h in hits[:5]):
            r5_hits += 1
        for rank, h in enumerate(hits, start=1):
            if h.frame_id in rel_set:
                rr_sum += 1.0 / rank
                break

    n = len(queries)
    return RetrievalMetrics(
        total_queries=n,
        recall_at_1=round(r1_hits / n, 4),
        recall_at_5=round(r5_hits / n, 4),
        mrr=round(rr_sum / n, 4),
    )
