"""Workout report by email: sent when a workout ends (Profile.email_reports) or on request."""

from __future__ import annotations

import logging
from collections import Counter

from django.conf import settings
from django.core.mail import EmailMultiAlternatives
from django.template.loader import render_to_string
from django.urls import reverse

from accounts.otp import mask_email

from .models import FeedbackEvent, WorkoutSession

logger = logging.getLogger(__name__)
SKIP_TIP_CODES = {"good_rep", "rep_with_issues", "no_pose", "mismatch"}


class ReportNotSent(Exception):
    """The report can't be sent; the message says why (shown to the user)."""


def _duration(seconds: float) -> str:
    seconds = int(round(seconds or 0))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _tips(session: WorkoutSession, limit: int = 3) -> list[str]:
    """The most frequent form problems of this workout, one message each."""
    events = (FeedbackEvent.objects.filter(session=session)
              .exclude(level=FeedbackEvent.Level.GOOD).exclude(code__in=SKIP_TIP_CODES)
              .values_list("code", "message"))
    counts, example = Counter(), {}
    for code, message in events:
        key = (code or message).split("_major")[0].split("_minor")[0]  # minor + major of one check
        counts[key] += 1
        example.setdefault(key, message)
    return [example[k] for k, _ in counts.most_common(limit)]


def send_workout_report(session: WorkoutSession, request=None) -> str:
    """Email the report of a finished workout to its user. Returns the masked address."""
    user = session.user
    if session.status != WorkoutSession.Status.COMPLETED:
        raise ReportNotSent("The workout isn't finished yet.")
    if not user.email:
        raise ReportNotSent("Add an email address in your profile first.")
    if not user.profile.email_verified:
        raise ReportNotSent("Verify your email address in your profile first.")
    path = reverse("workouts:session_detail", args=[session.pk])
    records = list(session.records.select_related("exercise"))
    context = {
        "user": user, "session": session, "records": records,
        "active": _duration(session.active_seconds),
        "not_counted": sum(r.rejected_reps for r in records),
        "tips": _tips(session),
        "url": request.build_absolute_uri(path) if request else path,
    }
    msg = EmailMultiAlternatives(
        subject=f"Your GymRec workout: {session.total_reps} reps on {session.created_at:%a %d %b}",
        body=render_to_string("emails/workout_report.txt", context),
        from_email=settings.DEFAULT_FROM_EMAIL,
        to=[user.email],
    )
    msg.attach_alternative(render_to_string("emails/workout_report.html", context), "text/html")
    try:
        msg.send()
    except Exception as exc:
        logger.exception("Sending the workout report failed")
        raise ReportNotSent("The email couldn't be sent right now. Try again later.") from exc
    return mask_email(user.email)
