"""Email OTP verification and workout report emails (Django's test runner keeps mail in mail.outbox)."""

import json
import re
from datetime import timedelta
from unittest import mock

from django.contrib.auth.models import User
from django.core import mail
from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from accounts import otp
from accounts.models import EmailOTP
from workouts.models import Exercise, FeedbackEvent, WorkoutRecord, WorkoutSession

PW = "Str0ng-pass-123"


def code_from(message) -> str:
    return re.search(r"\b(\d{6})\b", message.subject).group(1)


class SignupOTPTests(TestCase):
    def register(self, username="riya", email="riya@example.com"):
        return self.client.post(reverse("accounts:register"), {
            "first_name": "Riya", "username": username, "email": email, "password1": PW, "password2": PW})

    def test_signup_requires_code_then_logs_in(self):
        res = self.register()
        self.assertRedirects(res, reverse("accounts:verify_email"))
        user = User.objects.get(username="riya")
        self.assertFalse(user.is_active)
        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].to, ["riya@example.com"])
        code = code_from(mail.outbox[0])
        self.assertIn(code, mail.outbox[0].body)
        self.assertNotIn(code, EmailOTP.objects.get().code_hash)  # only a hash is stored

        # can't log in before verifying: the login page sends a new code instead
        self.assertFalse(self.client.login(username="riya", password=PW))

        res = self.client.post(reverse("accounts:verify_email"), {"action": "verify", "code": code}, follow=True)
        self.assertRedirects(res, reverse("workouts:dashboard"))
        user.refresh_from_db()
        self.assertTrue(user.is_active and user.profile.email_verified)
        self.assertEqual(int(self.client.session["_auth_user_id"]), user.pk)

    def test_wrong_codes_lock_the_code(self):
        self.register()
        code = code_from(mail.outbox[0])
        wrong = f"{(int(code) + 1) % 10**6:06d}"
        for left in (4, 3, 2, 1):
            res = self.client.post(reverse("accounts:verify_email"), {"action": "verify", "code": wrong})
            self.assertContains(res, f"{left} attempt")
        res = self.client.post(reverse("accounts:verify_email"), {"action": "verify", "code": wrong})
        self.assertContains(res, "Too many wrong codes")
        res = self.client.post(reverse("accounts:verify_email"), {"action": "verify", "code": code})
        self.assertContains(res, "Too many wrong codes")  # even the right code is void now
        self.assertFalse(User.objects.get(username="riya").is_active)

    def test_expired_code(self):
        self.register()
        code = code_from(mail.outbox[0])
        EmailOTP.objects.update(expires_at=timezone.now() - timedelta(seconds=1))
        res = self.client.post(reverse("accounts:verify_email"), {"action": "verify", "code": code})
        self.assertContains(res, "expired")

    def test_resend_is_rate_limited_and_voids_old_code(self):
        self.register()
        old = code_from(mail.outbox[0])
        res = self.client.post(reverse("accounts:verify_email"), {"action": "resend"}, follow=True)
        self.assertContains(res, "Please wait")
        self.assertEqual(len(mail.outbox), 1)
        EmailOTP.objects.update(created_at=timezone.now() - timedelta(seconds=61))
        self.client.post(reverse("accounts:verify_email"), {"action": "resend"})
        self.assertEqual(len(mail.outbox), 2)
        new = code_from(mail.outbox[1])
        if new != old:
            res = self.client.post(reverse("accounts:verify_email"), {"action": "verify", "code": old})
            self.assertContains(res, "Wrong code")
        res = self.client.post(reverse("accounts:verify_email"), {"action": "verify", "code": new})
        self.assertRedirects(res, reverse("workouts:dashboard"))

    def test_hourly_limit(self):
        self.register()
        user = User.objects.get(username="riya")
        for _ in range(4):
            EmailOTP.objects.update(created_at=timezone.now() - timedelta(seconds=61))
            otp.issue(user, user.email, EmailOTP.Purpose.SIGNUP)
        EmailOTP.objects.update(created_at=timezone.now() - timedelta(seconds=61))
        with self.assertRaises(otp.OTPRateLimited):
            otp.issue(user, user.email, EmailOTP.Purpose.SIGNUP)

    def test_login_of_unverified_account_goes_to_code_page(self):
        self.register()
        self.client.logout()
        EmailOTP.objects.update(created_at=timezone.now() - timedelta(seconds=61))
        res = self.client.post(reverse("accounts:login"), {"username": "riya", "password": PW})
        self.assertRedirects(res, reverse("accounts:verify_email"))
        self.assertEqual(len(mail.outbox), 2)
        res = self.client.post(reverse("accounts:login"), {"username": "riya", "password": "wrong-password"})
        self.assertEqual(res.status_code, 200)  # wrong password: normal error, no code
        self.assertEqual(len(mail.outbox), 2)

    def test_email_send_failure_is_reported_not_crashing(self):
        with mock.patch("accounts.otp.EmailMultiAlternatives.send", side_effect=OSError("smtp down")), \
                self.assertLogs("accounts.views", "ERROR"):
            res = self.client.post(reverse("accounts:register"), {
                "first_name": "Riya", "username": "riya", "email": "riya@example.com",
                "password1": PW, "password2": PW}, follow=True)
        self.assertEqual(res.redirect_chain[-1][0], reverse("accounts:verify_email"))
        self.assertContains(res, "couldn&#x27;t send the email")

    def test_verify_page_without_pending_signup(self):
        self.assertRedirects(self.client.get(reverse("accounts:verify_email")), reverse("accounts:login"))


class ProfileEmailTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user("sam", email="sam@example.com", password=PW, first_name="Sam")
        self.user.profile.email_verified = True
        self.user.profile.save()
        self.client.force_login(self.user)

    def post_profile(self, email):
        return self.client.post(reverse("accounts:profile"), {
            "first_name": "Sam", "email": email, "fitness_goal": "general", "weekly_target_sessions": 3,
            "email_reports": "on"})

    def test_changing_email_needs_code_from_new_address(self):
        res = self.post_profile("new@example.com")
        self.assertRedirects(res, reverse("accounts:verify_email"))
        self.user.refresh_from_db()
        self.assertEqual(self.user.email, "sam@example.com")  # unchanged until verified
        self.assertEqual(mail.outbox[0].to, ["new@example.com"])
        self.client.post(reverse("accounts:verify_email"), {"action": "verify", "code": code_from(mail.outbox[0])})
        self.user.refresh_from_db()
        self.assertEqual(self.user.email, "new@example.com")
        self.assertTrue(self.user.profile.email_verified)

    def test_same_email_saves_without_code(self):
        res = self.post_profile("sam@example.com")
        self.assertRedirects(res, reverse("accounts:profile"))
        self.assertEqual(len(mail.outbox), 0)

    def test_email_taken_by_other_account(self):
        User.objects.create_user("other", email="taken@example.com", password=PW)
        res = self.post_profile("taken@example.com")
        self.assertContains(res, "Another account already uses this email")


class WorkoutReportEmailTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user("sam", email="sam@example.com", password=PW, first_name="Sam")
        self.user.profile.email_verified = True
        self.user.profile.email_reports = True
        self.user.profile.save()
        self.client.force_login(self.user)
        squat = Exercise.objects.get(slug="squat")
        self.session = WorkoutSession.objects.create(user=self.user, target_exercise=squat)
        self.session.transition("begin")
        WorkoutRecord.objects.create(session=self.session, exercise=squat, repetitions=12, good_form_reps=9,
                                     rejected_reps=2, form_points=1100)
        for _ in range(3):
            FeedbackEvent.objects.create(session=self.session, level="warning", code="torso_lean_major",
                                         message="Too much forward lean (55°): chest up, brace your core.")
        FeedbackEvent.objects.create(session=self.session, level="good", code="good_rep", message="Rep 1: good form!")

    def end(self):
        return self.client.post(reverse("workouts:api_session_transition", args=[self.session.pk, "end"]),
                                json.dumps({}), content_type="application/json")

    def test_report_sent_when_workout_ends(self):
        res = self.end()
        self.assertEqual(res.json()["report_email"], "sent")
        self.assertEqual(len(mail.outbox), 1)
        m = mail.outbox[0]
        self.assertEqual(m.to, ["sam@example.com"])
        self.assertIn("12 reps", m.subject)
        self.assertIn("Squat: 12 reps, 2 not counted", m.body)
        self.assertIn("Too much forward lean", m.body)     # top tip
        self.assertNotIn("good form!", m.body)
        self.assertIn(f"/history/{self.session.pk}/", m.body)
        html = m.alternatives[0][0]
        self.assertIn("Open the full report", html)
        # the report page then shows where it went
        page = self.client.get(reverse("workouts:session_detail", args=[self.session.pk]))
        self.assertContains(page, "Workout report emailed to s**@example.com")

    def test_no_report_when_turned_off_or_unverified(self):
        self.user.profile.email_reports = False
        self.user.profile.save()
        self.assertEqual(self.end().json()["report_email"], "off")
        self.assertEqual(len(mail.outbox), 0)

    def test_manual_button_with_cooldown(self):
        self.session.transition("end")
        url = reverse("workouts:email_report", args=[self.session.pk])
        res = self.client.post(url, follow=True)
        self.assertContains(res, "Report emailed to s**@example.com")
        res = self.client.post(url, follow=True)
        self.assertContains(res, "Report just sent")
        self.assertEqual(len(mail.outbox), 1)

    def test_manual_button_needs_verified_email(self):
        self.session.transition("end")
        self.user.profile.email_verified = False
        self.user.profile.save()
        res = self.client.post(reverse("workouts:email_report", args=[self.session.pk]), follow=True)
        self.assertContains(res, "Verify your email address")
        self.assertEqual(len(mail.outbox), 0)

    def test_other_users_report_is_not_sendable(self):
        other = User.objects.create_user("eve", email="eve@example.com", password=PW)
        self.client.force_login(other)
        res = self.client.post(reverse("workouts:email_report", args=[self.session.pk]))
        self.assertEqual(res.status_code, 404)


class LoginOptionsTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user("sam", email="sam@example.com", password=PW, first_name="Sam")

    def test_keep_me_signed_in(self):
        self.client.post(reverse("accounts:login"), {"username": "sam", "password": PW, "remember": "1"})
        self.assertFalse(self.client.session.get_expire_at_browser_close())
        self.client.logout()
        self.client.post(reverse("accounts:login"), {"username": "sam", "password": PW})
        self.assertTrue(self.client.session.get_expire_at_browser_close())

    def test_failed_login_shows_error_banner(self):
        res = self.client.post(reverse("accounts:login"), {"username": "sam", "password": "wrong-one"})
        self.assertContains(res, "Login failed")
        self.assertContains(res, 'class="alert alert-error"')

    def test_forgot_password_flow(self):
        res = self.client.post(reverse("accounts:password_reset"), {"email": "sam@example.com"})
        self.assertRedirects(res, reverse("accounts:password_reset_done"))
        self.assertEqual(len(mail.outbox), 1)
        link = re.search(r"https?://\S+/reset/\S+/", mail.outbox[0].body).group(0)
        path = link.split("://", 1)[1].split("/", 1)[1]
        res = self.client.get("/" + path, follow=True)  # redirects to the token-less "set-password" URL
        self.assertContains(res, "Choose a new password")
        res = self.client.post(res.redirect_chain[-1][0], {"new_password1": "An0ther-pass-456",
                                                          "new_password2": "An0ther-pass-456"})
        self.assertRedirects(res, reverse("accounts:password_reset_complete"))
        self.assertTrue(self.client.login(username="sam", password="An0ther-pass-456"))

    def test_unknown_email_gives_no_hint(self):
        res = self.client.post(reverse("accounts:password_reset"), {"email": "nobody@example.com"})
        self.assertRedirects(res, reverse("accounts:password_reset_done"))
        self.assertEqual(len(mail.outbox), 0)
