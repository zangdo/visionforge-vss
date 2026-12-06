"""Grounded Video Summarization & Temporal QA Engine (Qwen2.5-VL-3B & deterministic fallback)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from visionforge.data.schema import TrackEvent, VideoQASample
from visionforge.perception.retriever import SearchHit


class VideoSummaryResult(BaseModel):
    """Structured timeline summary produced for a video."""

    video_id: str
    headline: str
    timeline_bullets: list[str] = Field(default_factory=list)
    safety_alert_count: int = 0
    model_name: str = "grounded-mock-vlm"


class VideoQAResult(BaseModel):
    """Grounded answer to a natural-language question over a video."""

    question: str
    video_id: str
    answer: str
    cited_start_s: float
    cited_end_s: float
    supporting_frame_ids: list[str] = Field(default_factory=list)
    supporting_events: list[str] = Field(default_factory=list)


class VideoQAMetrics(BaseModel):
    """Aggregated Video QA accuracy & temporal grounding metrics."""

    total_questions: int
    mean_keyword_recall: float
    mean_temporal_iou: float
    tiou_at_05: float


def compute_temporal_iou(
    pred_start: float,
    pred_end: float,
    gold_start: float,
    gold_end: float,
) -> float:
    """Compute 1D Temporal Intersection-over-Union (tIoU) between two time intervals."""
    p_s, p_e = min(pred_start, pred_end), max(pred_start, pred_end)
    g_s, g_e = min(gold_start, gold_end), max(gold_start, gold_end)

    # Handle point timestamps cleanly by adding tiny epsilon window
    if p_e == p_s:
        p_e += 0.5
    if g_e == g_s:
        g_e += 0.5

    inter = max(0.0, min(p_e, g_e) - max(p_s, g_s))
    union = max(p_e, g_e) - min(p_s, g_s)
    return round(inter / union, 4) if union > 0.0 else 0.0


class VLMBackend(ABC):
    """Abstract interface for VLM video summarization and grounded Video QA."""

    @abstractmethod
    def summarize(
        self,
        video_id: str,
        events: list[TrackEvent],
        keyframes: list[SearchHit],
    ) -> VideoSummaryResult:
        """Generate a timestamped summary grounded in tracked events and keyframes."""

    @abstractmethod
    def answer_question(
        self,
        video_id: str,
        question: str,
        retrieved_hits: list[SearchHit],
        events: list[TrackEvent],
        images: list[Any] | None = None,
    ) -> VideoQAResult:
        """Answer a question grounded in retrieved keyframes and spatiotemporal events."""


class GroundedMockVLMBackend(VLMBackend):
    """Deterministic grounded VLM synthesizer for local CPU execution, CI, and ablation."""

    model_name: str = "grounded-vlm-mock"

    def summarize(
        self,
        video_id: str,
        events: list[TrackEvent],
        keyframes: list[SearchHit],
    ) -> VideoSummaryResult:
        alerts = [e for e in events if e.event_type in {"zone_intrusion", "ppe_violation"}]
        bullets: list[str] = []
        for ev in events:
            bullets.append(f"[{ev.start_s:.1f}s - {ev.end_s:.1f}s] {ev.description}")
        if not bullets:
            for kf in keyframes[:4]:
                bullets.append(f"[{kf.timestamp_s:.1f}s] {kf.caption}")

        headline = (
            f"Video '{video_id}': detected {len(alerts)} safety alert(s) across "
            f"{len(keyframes)} indexed keyframe(s)."
            if alerts
            else f"Video '{video_id}': normal operations observed across "
            f"{len(keyframes)} keyframe(s)."
        )
        return VideoSummaryResult(
            video_id=video_id,
            headline=headline,
            timeline_bullets=bullets,
            safety_alert_count=len(alerts),
            model_name=self.model_name,
        )

    def answer_question(
        self,
        video_id: str,
        question: str,
        retrieved_hits: list[SearchHit],
        events: list[TrackEvent],
        images: list[Any] | None = None,
    ) -> VideoQAResult:
        top_hits = retrieved_hits[:2]
        timestamps = [h.timestamp_s for h in top_hits]
        q_lower = question.lower()

        # Rank tracked events by lexical overlap with question terms
        q_tokens = [tok.strip("?,.") for tok in q_lower.split() if len(tok.strip("?,.")) > 3]
        scored_events: list[tuple[int, TrackEvent]] = []
        for ev in events:
            haystack = f"{ev.description} {ev.zone_name or ''} {ev.label} {ev.event_type}".lower()
            hits = sum(1 for tok in q_tokens if tok in haystack)
            if hits > 0:
                scored_events.append((hits, ev))
        scored_events.sort(
            key=lambda item: (item[0], item[1].event_type == "zone_intrusion"), reverse=True
        )
        matched_events = [ev for _, ev in scored_events]

        if matched_events:
            ev = matched_events[0]
            start_s, end_s = ev.start_s, ev.end_s
            event_notes = [e.description for e in matched_events[:2]]
            answer = (
                f"Between {start_s:.1f}s and {end_s:.1f}s: {ev.description} "
                f"(Evidence: {top_hits[0].caption if top_hits else 'tracked trajectory'})."
            )
        elif top_hits:
            start_s = min(timestamps)
            end_s = max(timestamps)
            event_notes = []
            captions = " ".join(h.caption for h in top_hits)
            answer = f"Observed between {start_s:.1f}s and {end_s:.1f}s: {captions}"
        else:
            start_s, end_s = 0.0, 0.0
            event_notes = []
            answer = "Insufficient visual evidence found in the indexed video."

        return VideoQAResult(
            question=question,
            video_id=video_id,
            answer=answer,
            cited_start_s=start_s,
            cited_end_s=end_s,
            supporting_frame_ids=[h.frame_id for h in top_hits],
            supporting_events=event_notes,
        )


class Qwen25VLBackend(VLMBackend):
    """Real Qwen2.5-VL-3B-Instruct backend optimized for Colab T4 (4-bit) / L4 (BF16) / A100."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        load_in_4bit: bool = True,
        max_new_tokens: int = 256,
    ) -> None:
        try:
            import torch
            from transformers import (
                AutoProcessor,
                BitsAndBytesConfig,
                Qwen2_5_VLForConditionalGeneration,
            )
        except ImportError as exc:
            raise RuntimeError("VLM dependencies missing. Run: pip install -e '.[vlm]'") from exc

        bnb_cfg = (
            BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
            if load_in_4bit
            else None
        )
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self._processor = AutoProcessor.from_pretrained(model_name)
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            quantization_config=bnb_cfg,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
        )

    def _generate(self, prompt_text: str, images: list[Any] | None = None) -> str:
        import torch

        content: list[dict[str, Any]] = []
        if images:
            for img in images:
                content.append({"type": "image", "image": img})
        content.append({"type": "text", "text": prompt_text})

        messages = [{"role": "user", "content": content}]
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(
            text=[text],
            images=images if images else None,
            padding=True,
            return_tensors="pt",
        ).to(self._model.device)
        with torch.no_grad():
            out_ids = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        trimmed = out_ids[:, inputs.input_ids.shape[1] :]
        return self._processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    def summarize(
        self,
        video_id: str,
        events: list[TrackEvent],
        keyframes: list[SearchHit],
    ) -> VideoSummaryResult:
        ev_text = "\n".join(f"- [{e.start_s:.1f}s-{e.end_s:.1f}s] {e.description}" for e in events)
        prompt = (
            f"Summarize the key events and safety alerts in video '{video_id}' concisely "
            f"with timestamps based strictly on these tracked events:\n{ev_text}"
        )
        summary_text = self._generate(prompt)
        alerts = [e for e in events if e.event_type in {"zone_intrusion", "ppe_violation"}]
        return VideoSummaryResult(
            video_id=video_id,
            headline=summary_text.splitlines()[0] if summary_text else f"Summary for {video_id}",
            timeline_bullets=[
                line.strip("- ") for line in summary_text.splitlines() if line.strip()
            ],
            safety_alert_count=len(alerts),
            model_name=self.model_name,
        )

    def answer_question(
        self,
        video_id: str,
        question: str,
        retrieved_hits: list[SearchHit],
        events: list[TrackEvent],
        images: list[Any] | None = None,
    ) -> VideoQAResult:
        ctx = "\n".join(
            f"- t={h.timestamp_s:.1f}s: {h.caption} (objects={h.detected_labels})"
            for h in retrieved_hits[:4]
        )
        ev_ctx = "\n".join(f"- [{e.start_s:.1f}s-{e.end_s:.1f}s] {e.description}" for e in events)
        prompt = (
            f"Answer the question concisely with exact timestamps using only the evidence below.\n"
            f"Question: {question}\nKeyframes:\n{ctx}\nTracked Events:\n{ev_ctx}"
        )
        ans = self._generate(prompt, images=images)
        ts = [h.timestamp_s for h in retrieved_hits[:2]] or [0.0]
        return VideoQAResult(
            question=question,
            video_id=video_id,
            answer=ans,
            cited_start_s=min(ts),
            cited_end_s=max(ts),
            supporting_frame_ids=[h.frame_id for h in retrieved_hits[:2]],
            supporting_events=[e.description for e in events[:2]],
        )


def evaluate_video_qa(
    qa_samples: list[VideoQASample],
    predictions: list[VideoQAResult],
) -> VideoQAMetrics:
    """Evaluate keyword recall and temporal grounding (tIoU & tIoU@0.5)."""
    if not qa_samples:
        return VideoQAMetrics(
            total_questions=0, mean_keyword_recall=0.0, mean_temporal_iou=0.0, tiou_at_05=0.0
        )

    kw_scores: list[float] = []
    tious: list[float] = []
    for sample, pred in zip(qa_samples, predictions, strict=True):
        ans_lower = pred.answer.lower()
        hits = sum(1 for kw in sample.expected_answer_keywords if kw.lower() in ans_lower)
        kw_scores.append(
            hits / len(sample.expected_answer_keywords) if sample.expected_answer_keywords else 1.0
        )
        tious.append(
            compute_temporal_iou(
                pred.cited_start_s,
                pred.cited_end_s,
                sample.expected_start_s,
                sample.expected_end_s,
            )
        )

    n = len(qa_samples)
    return VideoQAMetrics(
        total_questions=n,
        mean_keyword_recall=round(sum(kw_scores) / n, 4),
        mean_temporal_iou=round(sum(tious) / n, 4),
        tiou_at_05=round(sum(1 for t in tious if t >= 0.5) / n, 4),
    )
