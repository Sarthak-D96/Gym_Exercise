"""Write-behind live sessions: frames don't touch the database; pause/end save everything."""

import json

from django.conf import settings
from django.contrib.auth.models import User
from django.db import connection
from django.test import TransactionTestCase, override_settings
from django.test.utils import CaptureQueriesContext
from django.urls import reverse

from recognition.models import InferenceLog
from recognition.pipeline import model_store
from workouts import live_state
from workouts.models import Exercise, FeedbackEvent, WorkoutSession
from workouts.services import process_frame

WRITE_BEHIND = {**settings.RECOGNITION, "WRITE_BEHIND": True, "CATALOG_TTL_S": 30, "ALLOW_SIMULATION": True}


@override_settings(RECOGNITION=WRITE_BEHIND)
class WriteBehindTests(TransactionTestCase):
    serialized_rollback = True  # keep the seeded exercises / dummy models for later tests

    def setUp(self):
        model_store.clear_cache()
        self.user = User.objects.create_user("sam", password="pw-12345-xyz")
        self.client.force_login(self.user)
        self.session = WorkoutSession.objects.create(user=self.user, target_exercise=Exercise.objects.get(slug="squat"))
        self.session.transition("begin")

    def tearDown(self):
        live_state.flush_now(self.session.pk, evict=True)
        live_state.stop_writer()  # closes its database connection before the next test / test DB drop
        model_store.clear_cache()

    def frames(self, n, start=0):
        out = None
        for i in range(start, start + n):
            out = process_frame(self.session.pk, self.user, None, i * 150.0)
        return out

    def test_frames_run_without_database_queries(self):
        self.frames(3)  # loads the session and the model catalogue once
        with CaptureQueriesContext(connection) as q:
            self.frames(20, start=3)
        self.assertEqual(len(q), 0, [x["sql"][:80] for x in q.captured_queries])

    def test_end_saves_everything(self):
        last = self.frames(120)  # 18 s of simulated squats
        reps = last["session"]["total_reps"]
        self.assertGreaterEqual(reps, 3)
        res = self.client.post(reverse("workouts:api_session_transition", args=[self.session.pk, "end"]),
                               json.dumps({}), content_type="application/json")
        self.assertEqual(res.status_code, 200)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "completed")
        self.assertEqual(self.session.frames_processed, 120)
        self.assertEqual(self.session.total_reps, reps)
        self.assertEqual(InferenceLog.objects.filter(session=self.session).count(), 120)
        self.assertTrue(FeedbackEvent.objects.filter(session=self.session, code="good_rep").exists())
        self.assertEqual(res.json()["total_reps"], reps)

    def test_pause_saves_and_resume_continues(self):
        self.frames(40)
        self.client.post(reverse("workouts:api_session_transition", args=[self.session.pk, "pause"]))
        self.session.refresh_from_db()
        self.assertEqual(self.session.frames_processed, 40)
        self.client.post(reverse("workouts:api_session_transition", args=[self.session.pk, "resume"]))
        self.frames(10, start=40)
        live_state.flush_now(self.session.pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.frames_processed, 50)

    def test_other_user_cannot_use_a_live_session(self):
        self.frames(1)
        eve = User.objects.create_user("eve", password="pw-12345-xyz")
        with self.assertRaises(WorkoutSession.DoesNotExist):
            process_frame(self.session.pk, eve, None, 0)

    def test_delete_drops_pending_rows(self):
        self.frames(5)
        self.client.post(reverse("workouts:delete_session", args=[self.session.pk]))
        self.assertFalse(WorkoutSession.objects.filter(pk=self.session.pk).exists())
        self.assertEqual(InferenceLog.objects.count(), 0)
