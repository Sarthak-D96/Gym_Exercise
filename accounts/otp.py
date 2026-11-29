"""
Email one-time codes (OTP): issue, send and check them.

Rules:
  * 6 digits, valid for OTP_TTL_MINUTES (10); only an HMAC of the code is stored;
  * at most OTP_MAX_ATTEMPTS (5) wrong entries per code, then it is void;
  * a new code at most every OTP_RESEND_SECONDS (60) and OTP_MAX_PER_HOUR (5) per user,
    so the form can't be used to flood someone's inbox;
  * issuing a code voids the user's earlier unused codes for the same purpose.
"""

from __future__ import annotations

import hmac
import secrets
from dataclasses import dataclass
from datetime import timedelta

from django.conf import settings
from django.core.mail import EmailMultiAlternatives
from django.template.loader import render_to_string
from django.utils import timezone
from django.utils.crypto import salted_hmac

from .models import EmailOTP

OTP_TTL_MINUTES = 10
OTP_MAX_ATTEMPTS = 5
OTP_RESEND_SECONDS = 60
OTP_MAX_PER_HOUR = 5


class OTPRateLimited(Exception):
    def __init__(self, wait_seconds: int):
        super().__init__(f"Please wait {wait_seconds} s before requesting another code.")
        self.wait_seconds = wait_seconds


def _hash(code: str, user_id: int, purpose: str) -> str:
    return salted_hmac("accounts.otp", f"{user_id}:{purpose}:{code}").hexdigest()


def mask_email(email: str) -> str:
    """j***@example.com"""
    local, _, domain = email.partition("@")
    return f"{local[:1]}{'*' * max(len(local) - 1, 2)}@{domain}" if domain else email


def issue(user, email: str, purpose: str) -> EmailOTP:
    """Create and email a new code. Raises OTPRateLimited when asked too often."""
    now = timezone.now()
    recent = EmailOTP.objects.filter(user=user, created_at__gte=now - timedelta(hours=1))
    last = recent.filter(purpose=purpose).first()
    if last and (now - last.created_at).total_seconds() < OTP_RESEND_SECONDS:
        raise OTPRateLimited(OTP_RESEND_SECONDS - int((now - last.created_at).total_seconds()))
    if recent.count() >= OTP_MAX_PER_HOUR:
        oldest = recent.order_by("created_at").first()
        raise OTPRateLimited(int((oldest.created_at + timedelta(hours=1) - now).total_seconds()) + 1)

    EmailOTP.objects.filter(user=user, purpose=purpose, used_at__isnull=True).update(used_at=now)
    code = f"{secrets.randbelow(10 ** 6):06d}"
    otp = EmailOTP.objects.create(user=user, email=email, purpose=purpose, code_hash=_hash(code, user.pk, purpose),
                                  expires_at=now + timedelta(minutes=OTP_TTL_MINUTES))
    context = {"user": user, "code": code, "minutes": OTP_TTL_MINUTES,
               "reason": "finish creating your GymRec account" if purpose == EmailOTP.Purpose.SIGNUP
               else "confirm your new email address for GymRec"}
    msg = EmailMultiAlternatives(
        subject=f"{code} is your GymRec verification code",
        body=render_to_string("emails/otp.txt", context),
        from_email=settings.DEFAULT_FROM_EMAIL,
        to=[email],
    )
    msg.attach_alternative(render_to_string("emails/otp.html", context), "text/html")
    msg.send()
    return otp


@dataclass
class CheckResult:
    ok: bool
    error: str = ""
    otp: EmailOTP | None = None


def check(user, purpose: str, code: str) -> CheckResult:
    """Validate the latest unused code for this user and purpose; marks it used on success."""
    code = "".join(ch for ch in (code or "") if ch.isdigit())
    otp = EmailOTP.objects.filter(user=user, purpose=purpose, used_at__isnull=True).first()
    now = timezone.now()
    if otp is None:
        return CheckResult(False, "No active code. Request a new one.")
    if otp.expires_at < now:
        return CheckResult(False, "This code has expired. Request a new one.")
    if otp.attempts >= OTP_MAX_ATTEMPTS:
        return CheckResult(False, "Too many wrong codes. Request a new one.")
    if len(code) != 6 or not hmac.compare_digest(otp.code_hash, _hash(code, user.pk, purpose)):
        otp.attempts += 1
        otp.save(update_fields=["attempts"])
        left = OTP_MAX_ATTEMPTS - otp.attempts
        return CheckResult(False, f"Wrong code. {left} attempt{'s' if left != 1 else ''} left." if left
                           else "Too many wrong codes. Request a new one.")
    otp.used_at = now
    otp.save(update_fields=["used_at"])
    return CheckResult(True, otp=otp)
