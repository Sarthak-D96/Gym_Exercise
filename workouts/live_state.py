"""
Hot state of active workouts, kept in memory; database writes happen behind the request.

Why: the database can be far away (Neon in the US is ~300 ms per query from India), and a
camera frame used to need ~10 queries, so each frame waited seconds for the database.
Now a frame touches only memory:

  * the first frame of a session loads it from the database once (LiveSession);
  * each frame updates the in-memory state, counts and pending log rows;
  * a single background writer saves them: right away after events (a rep, a new
    exercise, feedback), otherwise at most every FLUSH_INTERVAL_S seconds;
  * pause / resume / end / delete first save (or drop) the session synchronously, so
    every page that reads the database sees complete data.

One writer thread does all writes in order, so an older snapshot can never overwrite a
newer one. The state lives in one process: run one server process (gunicorn --workers 1,
which deploy/start.sh does) or route a session's frames to one instance.

Settings: RECOGNITION["WRITE_BEHIND"] (False in tests: every frame is saved inline).
"""

from __future__ import annotations

import atexit
import logging
import queue
import threading
import time
from dataclasses import dataclass, field

from django.conf import settings
from django.db import close_old_connections, connections, transaction

from recognition.models import InferenceLog

from .models import FeedbackEvent, WorkoutRecord, WorkoutSession

logger = logging.getLogger(__name__)
FLUSH_INTERVAL_S = 2.0

RECORD_FIELDS = ("repetitions", "good_form_reps", "rejected_reps", "form_points", "avg_confidence",
                 "confidence_samples", "ended_at")


@dataclass
class LiveSession:
    session: WorkoutSession                     # in-memory copy (pipeline_state, frames_processed, status)
    records: list[WorkoutRecord]                # this session's exercise blocks, oldest first
    lock: threading.RLock = field(default_factory=threading.RLock)
    logs: list[InferenceLog] = field(default_factory=list)
    feedback: list[FeedbackEvent] = field(default_factory=list)
    discarded: list[WorkoutRecord] = field(default_factory=list)  # empty blocks to delete
    dirty: bool = False
    queued: bool = False
    deleted: bool = False                       # being deleted: never write it again
    last_flush: float = field(default_factory=time.monotonic)
    done: threading.Event | None = None

    @property
    def open_record(self) -> WorkoutRecord | None:
        return next((r for r in reversed(self.records) if r.ended_at is None), None)


_registry: dict[int, LiveSession] = {}
_registry_lock = threading.Lock()
_queue: "queue.Queue[tuple[LiveSession, threading.Event | None]]" = queue.Queue()
_writer: threading.Thread | None = None


def write_behind() -> bool:
    return settings.RECOGNITION.get("WRITE_BEHIND", True)


# ---------------------------------------------------------------- access
def get(session_id: int, user) -> LiveSession:
    """The live copy of a session (loaded on first use). Raises WorkoutSession.DoesNotExist."""
    with _registry_lock:
        live = _registry.get(session_id)
    if live is None:
        session = WorkoutSession.objects.select_related("target_exercise").get(pk=session_id, user=user)
        records = list(session.records.select_related("exercise").order_by("started_at", "pk"))
        live = LiveSession(session=session, records=records)
        with _registry_lock:
            live = _registry.setdefault(session_id, live)
    if live.session.user_id != user.pk:
        raise WorkoutSession.DoesNotExist
    return live


def mark_changed(live: LiveSession, urgent: bool = False) -> None:
    """Call after changing `live` (holding live.lock). Saves now (urgent) or within FLUSH_INTERVAL_S."""
    live.dirty = True
    if not write_behind():
        _flush(live)
        return
    if (urgent or time.monotonic() - live.last_flush >= FLUSH_INTERVAL_S) and not live.queued:
        live.queued = True
        _ensure_writer()
        _queue.put((live, None))


def flush_now(session_id: int, *, evict: bool = False, timeout: float = 30.0) -> None:
    """Save everything pending for this session before returning (and forget it if evict)."""
    with _registry_lock:
        live = _registry.pop(session_id, None) if evict else _registry.get(session_id)
    if live is None:
        return
    if not write_behind():
        _flush(live)
        return
    _ensure_writer()
    done = threading.Event()
    _queue.put((live, done))
    if not done.wait(timeout):
        logger.error("Saving live session %s took longer than %s s", session_id, timeout)


def discard(session_id: int, timeout: float = 30.0) -> None:
    """Forget a session without saving (it is being deleted). Returns once no write for it is
    still in progress, so the caller can delete the rows."""
    with _registry_lock:
        live = _registry.pop(session_id, None)
    if live is None:
        return
    with live.lock:
        live.deleted = True
        live.logs, live.feedback, live.discarded, live.dirty = [], [], [], False
    if write_behind() and _writer is not None and _writer.is_alive():
        done = threading.Event()
        _queue.put((live, done))  # a barrier: jobs run in order
        done.wait(timeout)


def stop_writer(timeout: float = 30.0) -> None:
    """Finish queued writes, close the writer's database connection and stop it (tests, shutdown)."""
    global _writer
    if _writer is not None and _writer.is_alive():
        _queue.put((None, None))
        _writer.join(timeout)
    _writer = None


# ---------------------------------------------------------------- writing
def _ensure_writer() -> None:
    global _writer
    with _registry_lock:
        if _writer is None or not _writer.is_alive():
            _writer = threading.Thread(target=_writer_loop, name="live-session-writer", daemon=True)
            _writer.start()


def _writer_loop() -> None:
    while True:
        live, done = _queue.get()
        if live is None:  # stop_writer()
            connections.close_all()
            _queue.task_done()
            return
        try:
            close_old_connections()
            _flush(live)
        except Exception:
            logger.exception("Saving live session %s failed; will retry", live.session.pk)
        finally:
            if done is not None:
                done.set()
            _queue.task_done()


def _flush(live: LiveSession) -> None:
    """Write a snapshot of the live session. Only the writer thread (or tests, inline) calls this."""
    with live.lock:
        live.queued = False
        if live.deleted or not (live.dirty or live.logs or live.feedback or live.discarded):
            return
        session = live.session
        snap_session = {"pipeline_state": session.pipeline_state, "frames_processed": session.frames_processed}
        snap_records = [(r, {f: getattr(r, f) for f in RECORD_FIELDS}) for r in live.records]
        logs, live.logs = live.logs, []
        feedback, live.feedback = live.feedback, []
        discarded, live.discarded = live.discarded, []
        live.dirty = False
        live.last_flush = time.monotonic()
    try:
        with transaction.atomic():
            for rec in discarded:
                if rec.pk:
                    WorkoutRecord.objects.filter(pk=rec.pk).delete()
            for rec, values in snap_records:
                if rec.pk is None:
                    rec.save()  # a new exercise block: insert it (its current values)
                else:
                    WorkoutRecord.objects.filter(pk=rec.pk).update(**values)
            WorkoutSession.objects.filter(pk=session.pk).update(**snap_session)
            dropped = {id(r) for r in discarded}
            for fb in feedback:  # feedback of a dropped block stays, as session-level feedback
                if fb.record is not None and (fb.record.pk is None or id(fb.record) in dropped):
                    fb.record = None
            if logs:
                InferenceLog.objects.bulk_create(logs)
            if feedback:
                FeedbackEvent.objects.bulk_create(feedback)
    except Exception:
        with live.lock:  # keep the unsaved rows for the next attempt
            live.logs[:0], live.feedback[:0], live.discarded[:0] = logs, feedback, discarded
            live.dirty = True
        raise


@atexit.register
def _flush_all_on_exit() -> None:
    stop_writer(timeout=10)
    with _registry_lock:
        lives = list(_registry.values())
    for live in lives:
        try:
            _flush(live)
        except Exception:
            logger.exception("Saving live session %s at shutdown failed", live.session.pk)
