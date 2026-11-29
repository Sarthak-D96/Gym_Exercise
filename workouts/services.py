"""
Workout Controller (component diagram) — glue between HTTP views, the
recognition engine and the database.
"""

from __future__ import annotations

import time

from django.conf import settings
from django.utils import timezone

from recognition.models import InferenceLog
from recognition.pipeline import model_store
from recognition.pipeline.preprocess import FrameDecodeError, decode_data_url

from . import live_state
from .models import FeedbackEvent, WorkoutRecord, WorkoutSession


class FrameRejected(Exception):
    pass


def process_frame(session_id: int, user, frame_data: str | None, timestamp_ms: float) -> dict:
    """
    Run one frame through the pipeline (sequence diagram main loop). The session's state lives
    in memory (live_state.py) and is saved by a background writer, so a frame doesn't wait for
    the database.
    """
    raw = None
    if frame_data:
        try:
            raw = decode_data_url(frame_data)
        except FrameDecodeError as exc:
            raise FrameRejected(str(exc)) from exc
    elif not settings.RECOGNITION["ALLOW_SIMULATION"]:
        raise FrameRejected("No frame supplied and simulation mode is disabled.")

    engine = model_store.build_engine()
    live = live_state.get(session_id, user)

    with live.lock:  # frames of one session are processed one at a time
        session = live.session
        if session.status != WorkoutSession.Status.ACTIVE:
            raise FrameRejected(f"Session is {session.get_status_display().lower()}, not active.")

        target = session.target_exercise.slug if session.target_exercise else None
        context = {"target_exercise": target, "seed": session.pk}
        # Only consumed by the dummy pose detector, which needs to know what to simulate.
        if target:
            context["simulate_exercise"] = target

        started = time.perf_counter()
        try:
            result, new_state = engine.process(
                raw, timestamp_ms=timestamp_ms, state=session.pipeline_state, context=context
            )
        except FrameDecodeError as exc:
            raise FrameRejected(str(exc)) from exc
        latency_ms = (time.perf_counter() - started) * 1000

        record = _current_record(live, result)
        if record is not None:
            record.repetitions = result.reps
            record.good_form_reps = result.good_reps
            record.rejected_reps = result.rejected_reps
            record.form_points = result.form_points
            if result.confidence:
                record.add_confidence(result.confidence)

        live.feedback.extend(
            FeedbackEvent(session=session, record=record, level=e.level, code=e.code, message=e.message)
            for e in result.events
        )
        session.pipeline_state = new_state
        session.frames_processed += 1
        live.logs.append(InferenceLog(
            session=session,
            predicted_exercise=result.exercise or "",
            confidence=result.confidence,
            latency_ms=latency_ms,
            simulated=result.simulated,
        ))
        live_state.mark_changed(live, urgent=bool(result.events or result.exercise_changed))
        summary = session_summary(session, live.records)

    payload = result.to_dict()
    payload.update(
        latency_ms=round(latency_ms, 1),
        exercise_name=record.exercise.name if record else None,
        session=summary,
    )
    return payload


def _current_record(live, result) -> WorkoutRecord | None:
    """Open a new WorkoutRecord (in memory; the writer inserts it) when the recognised exercise changes."""
    open_record = live.open_record
    if not result.exercise:
        return open_record
    if open_record and open_record.exercise.slug == result.exercise and not result.exercise_changed:
        return open_record
    now = timezone.now()
    if open_record:
        open_record.ended_at = now
        if open_record.attempts == 0:  # drop blocks where nothing was done (e.g. brief misclassification)
            live.records.remove(open_record)
            live.discarded.append(open_record)
    exercise = model_store.exercise_by_slug(result.exercise)
    record = WorkoutRecord(session=live.session, exercise=exercise, started_at=now)
    live.records.append(record)
    return record


def session_summary(session: WorkoutSession, records: list[WorkoutRecord] | None = None) -> dict:
    if records is None:
        records = list(session.records.select_related("exercise"))
    return {
        "id": session.pk,
        "status": session.status,
        "status_label": session.get_status_display(),
        "target_exercise": session.target_exercise.slug if session.target_exercise else None,
        "duration_seconds": round(session.duration_seconds, 1),
        "frames_processed": session.frames_processed,
        "total_reps": sum(r.repetitions for r in records),
        "total_rejected": sum(r.rejected_reps for r in records),
        "records": [
            {
                "exercise": r.exercise.slug,
                "exercise_name": r.exercise.name,
                "repetitions": r.repetitions,
                "good_form_reps": r.good_form_reps,
                "rejected_reps": r.rejected_reps,
                "form_score": r.form_score,
                "avg_confidence": round(r.avg_confidence, 3),
                "duration_seconds": round(r.duration_seconds, 1),
            }
            for r in records
        ],
    }
