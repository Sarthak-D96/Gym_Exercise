"""
Model Storage (DFD store D2) — loads the active model for each pipeline stage.

The `recognition.MLModel` table says which implementation/version is active;
this module maps that to a Python class and caches loaded instances per process.

To plug in a real model:
  1. Put the weights under settings.RECOGNITION["MODEL_DIR"].
  2. Implement a subclass of PoseDetector / ExerciseClassifier.
  3. Add it to POSE_BACKENDS / CLASSIFIER_BACKENDS below.
  4. Create an MLModel row (Django admin) with is_dummy=False, name=<backend key>,
     and activate it.
"""

from __future__ import annotations

import logging
import os
import threading
import time

from django.conf import settings

from .classifier import DummyExerciseClassifier, ExerciseClassifier
from .engine import RecognitionEngine
from .pose_detector import DummyPoseDetector, PoseDetector
from .trained_models import SklearnClassifier, TorchScriptClassifier, TwoStageClassifier, YoloPoseDetector
from .types import ExerciseSpec

POSE_BACKENDS: dict[str, type[PoseDetector]] = {
    "dummy": DummyPoseDetector,
    "yolo_pose": YoloPoseDetector,
}
CLASSIFIER_BACKENDS: dict[str, type[ExerciseClassifier]] = {
    "dummy": DummyExerciseClassifier,
    "torchscript": TorchScriptClassifier,   # LSTM / GRU / 1D-CNN (.pt from training/train_dl.py)
    "sklearn": SklearnClassifier,           # Random Forest / XGBoost (.joblib from training/train_ml.py)
    "two_stage": TwoStageClassifier,        # router + specialists (two_stage.json from training/select_two_stage.py)
}

logger = logging.getLogger("recognition")
_lock = threading.Lock()
_cache: dict[tuple, object] = {}

# Database lookups made for every frame (active models, exercise catalogue) are cached for
# CATALOG_TTL_S seconds: the database can be ~300 ms away per query. Changes made in the admin
# or by install_model apply within that time (clear_cache() applies them at once in-process).
CATALOG_TTL_S = 30.0
_catalog: dict[str, tuple[float, object]] = {}


def _cached(key: str, load):
    now = time.monotonic()
    hit = _catalog.get(key)
    if hit is None or now - hit[0] > settings.RECOGNITION.get("CATALOG_TTL_S", CATALOG_TTL_S):
        hit = (now, load())
        _catalog[key] = hit
    return hit[1]


def _active(kind: str):
    from recognition.models import MLModel

    return _cached(f"active:{kind}", lambda: MLModel.objects.filter(kind=kind, is_active=True).first())


def _exercises() -> dict:
    from workouts.models import Exercise

    return _cached("exercises", lambda: {e.slug: e for e in Exercise.objects.all()})


def exercise_by_slug(slug: str):
    """The Exercise row for a slug, from the cached catalogue."""
    ex = _exercises().get(slug)
    if ex is None:  # added since the cache was filled
        _catalog.pop("exercises", None)
        ex = _exercises()[slug]
    return ex


def _model_path(row) -> str | None:
    if row and row.model_path:
        return str(settings.RECOGNITION["MODEL_DIR"] / row.model_path)
    return None


def get_pose_detector() -> PoseDetector:
    row = _active("pose")
    backend = "dummy" if (row is None or row.is_dummy) else row.name
    key = ("pose", backend, row.version if row else None)
    with _lock:
        if key not in _cache:
            det = POSE_BACKENDS.get(backend, DummyPoseDetector)(model_path=_model_path(row))
            det.load()
            _cache[key] = det
        return _cache[key]


def get_classifier(classes: list[str]) -> ExerciseClassifier:
    row = _active("classifier")
    backend = "dummy" if (row is None or row.is_dummy) else row.name
    key = ("classifier", backend, row.version if row else None, tuple(classes))
    with _lock:
        if key not in _cache:
            clf = CLASSIFIER_BACKENDS.get(backend, DummyExerciseClassifier)(
                classes=(row.classes if row and row.classes else classes), model_path=_model_path(row)
            )
            clf.load()
            _cache[key] = clf
        return _cache[key]


def clear_cache():
    with _lock:
        _cache.clear()
        _catalog.clear()


def build_engine() -> RecognitionEngine:
    pose = get_pose_detector()
    tune_threads(pose)
    specs = {
        e.slug: ExerciseSpec(
            slug=e.slug, name=e.name, angle_points=tuple(e.angle_points),
            low_angle=e.low_angle, high_angle=e.high_angle, start_phase=e.start_phase,
            form_profile=e.form_profile or None,
        )
        for e in _exercises().values() if e.is_active
    }
    cfg = settings.RECOGNITION
    return RecognitionEngine(
        specs,
        pose,
        get_classifier(sorted(specs)),
        input_size=cfg["INPUT_SIZE"],
        smoothing_window=cfg["SMOOTHING_WINDOW"],
        min_confidence=cfg["MIN_CONFIDENCE"],
        count_only_good_form=cfg.get("COUNT_ONLY_GOOD_FORM", True),
    )


# ---------------------------------------------------------------- speed
_tune_lock = threading.Lock()
_tuned: dict = {}


def _test_frame(size: int):
    """A letterboxed frame like the ones the live page sends (content doesn't matter for timing)."""
    import io

    from PIL import Image, ImageDraw

    from .preprocess import preprocess_frame

    img = Image.new("RGB", (640, 480), (70, 70, 70))
    d = ImageDraw.Draw(img)
    d.ellipse((290, 60, 350, 120), fill=(200, 170, 150))
    d.rectangle((280, 120, 360, 300), fill=(60, 90, 160))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=60)
    return preprocess_frame(buf.getvalue(), size)


def tune_threads(pose_detector=None) -> dict:
    """
    Pick how many CPU threads PyTorch uses (YOLO-pose is most of a frame's time).

    RECOGNITION_TORCH_THREADS=<n> sets it; "auto" (default) times the pose model with 1, 2 and
    4 threads on this machine once per process and keeps the fastest: more threads is not
    always faster for a small model, and the best choice depends on the server's CPU.
    Returns {"threads": n, "ms": {n: median ms per frame}}.
    """
    with _tune_lock:
        if _tuned:
            return _tuned
        try:
            import torch
        except ImportError:
            _tuned.update(threads=None, ms={})
            return _tuned
        choice = str(settings.RECOGNITION.get("TORCH_THREADS", "auto")).strip().lower()
        if choice not in ("", "auto"):
            torch.set_num_threads(max(1, int(choice)))
            _tuned.update(threads=torch.get_num_threads(), ms={})
            return _tuned
        pose_detector = pose_detector or get_pose_detector()
        if getattr(pose_detector, "model", None) is None:  # dummy detector: nothing to time
            torch.set_num_threads(1)
            _tuned.update(threads=1, ms={})
            return _tuned
        frame = _test_frame(settings.RECOGNITION["INPUT_SIZE"])
        cpus = os.cpu_count() or 1
        results = {}
        for n in sorted({1, min(2, cpus), min(4, cpus)}):
            torch.set_num_threads(n)
            for _ in range(2):
                pose_detector.detect_pose(frame, timestamp_ms=0, context={})
            times = []
            for _ in range(6):
                t = time.perf_counter()
                pose_detector.detect_pose(frame, timestamp_ms=0, context={})
                times.append((time.perf_counter() - t) * 1000)
            results[n] = round(sorted(times)[len(times) // 2], 1)
        best = min(results, key=results.get)
        torch.set_num_threads(best)
        logger.info("PyTorch threads: %s (pose model ms per frame by threads: %s)", best, results)
        _tuned.update(threads=best, ms=results)
        return _tuned


def warm_up() -> dict:
    """Load every model and run one frame through them, so the first real frame is fast."""
    t = time.perf_counter()
    engine = build_engine()
    frame = _test_frame(settings.RECOGNITION["INPUT_SIZE"])
    engine.pose_detector.detect_pose(frame, timestamp_ms=0, context={})
    engine.classifier.predict_proba([[0.1] * 42] * 16, context={"pose_meta": {}})
    return {"seconds": round(time.perf_counter() - t, 1), **_tuned}
