"""
How fast is camera recognition on this machine? Run it on the server after deploying:

    python manage.py benchmark_recognition                 # (Docker: docker compose exec web python manage.py ...)
    python manage.py benchmark_recognition --image me.jpg  # time a real photo of a person

Times every step of a frame with the active models and says whether the live page will keep up.
The live page sends a frame every ~150 ms (about 6-7 per second) and waits for each answer.
"""

import io
import statistics
import time
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand

from recognition.pipeline import model_store
from recognition.pipeline.features import extract_features
from recognition.pipeline.preprocess import preprocess_frame

FRAME_INTERVAL_MS = 150  # static/js/live.js


class Command(BaseCommand):
    help = "Time pose detection + classification per frame and report the frame rate this server can do."

    def add_arguments(self, parser):
        parser.add_argument("--image", type=Path, help="a photo (ideally of a person exercising) to use as the frame")
        parser.add_argument("--runs", type=int, default=30)

    def handle(self, *args, image, runs, **opts):
        import os

        t = time.perf_counter()
        info = model_store.warm_up()
        self.stdout.write(f"Models loaded and warmed up in {time.perf_counter() - t:.1f} s")
        self.stdout.write(f"CPUs: {os.cpu_count()} | PyTorch threads: {info.get('threads')} "
                          f"(pose ms by thread count: {info.get('ms') or 'fixed by RECOGNITION_TORCH_THREADS'})")

        engine = model_store.build_engine()
        size = settings.RECOGNITION["INPUT_SIZE"]
        if image:
            raw = image.read_bytes()
        else:
            buf = io.BytesIO()
            model_store._test_frame(640).convert("RGB").save(buf, "JPEG", quality=60)
            raw = buf.getvalue()

        def timed(fn):
            out, ts = None, []
            for _ in range(runs):
                s = time.perf_counter()
                out = fn()
                ts.append((time.perf_counter() - s) * 1000)
            return out, statistics.median(ts), max(ts)

        frame, prep_ms, _ = timed(lambda: preprocess_frame(raw, size))
        pose, pose_ms, pose_max = timed(lambda: engine.pose_detector.detect_pose(frame, timestamp_ms=0, context={}))
        window = [extract_features(pose.keypoints)] * 16 if pose.detected else [[0.1] * 42] * 16
        _, clf_ms, _ = timed(lambda: engine.classifier.predict_proba(window, context={"pose_meta": {}}))
        total = prep_ms + pose_ms + clf_ms

        self.stdout.write(f"\nPer frame at RECOGNITION_INPUT_SIZE={size} (median of {runs}):")
        self.stdout.write(f"  decode + resize   {prep_ms:7.1f} ms")
        self.stdout.write(f"  pose (YOLO)       {pose_ms:7.1f} ms   (slowest {pose_max:.0f} ms)"
                          + ("" if pose.detected else "   [no person found in the test frame]"))
        self.stdout.write(f"  classifier        {clf_ms:7.1f} ms")
        self.stdout.write(f"  total             {total:7.1f} ms  ->  up to {1000 / max(total, FRAME_INTERVAL_MS):.1f} frames/s "
                          f"(the live page asks for {1000 / FRAME_INTERVAL_MS:.1f})")
        self.stdout.write("  + network: the browser waits for each frame's answer, so add the round trip to the server.")

        if total <= FRAME_INTERVAL_MS:
            self.stdout.write(self.style.SUCCESS("\nFast enough: recognition keeps up with the live page."))
        elif total <= 300:
            self.stdout.write(self.style.WARNING(
                "\nUsable (3-6 frames/s) but not full speed. Rep counting works from 3 frames/s. Faster: a "
                "compute-optimised instance (c7i.large) or RECOGNITION_INPUT_SIZE=480 (a little less accurate)."))
        else:
            self.stdout.write(self.style.ERROR(
                "\nToo slow: the live view will lag. Use a non-burstable compute instance (c7i.large / c7a.large); "
                "on t2/t3 instances check that CPU credits haven't run out. RECOGNITION_INPUT_SIZE=480 also helps."))
