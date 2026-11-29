import logging

from django.contrib import messages
from django.contrib.auth import get_user_model, login
from django.contrib.auth import views as auth_views
from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.shortcuts import redirect, render
from django.views.decorators.http import require_POST

from . import otp
from .forms import OTPForm, ProfileForm, RegisterForm, UserForm
from .models import EmailOTP

logger = logging.getLogger(__name__)
User = get_user_model()

PENDING_SIGNUP = "pending_signup_user"   # session: id of an inactive user verifying their email
PENDING_EMAIL = "pending_email_change"   # session: new address a logged-in user is verifying


def _send_code(request, user, email, purpose) -> bool:
    try:
        otp.issue(user, email, purpose)
    except otp.OTPRateLimited as exc:
        messages.warning(request, str(exc))
        return False
    except Exception:  # SMTP down, wrong credentials, ...
        logger.exception("Sending the verification email failed")
        messages.error(request, "We couldn't send the email right now. Try \"Send a new code\" in a minute.")
        return False
    messages.info(request, f"We sent a 6-digit code to {otp.mask_email(email)}.")
    return True


def register(request):
    if request.user.is_authenticated:
        return redirect("workouts:dashboard")
    form = RegisterForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        with transaction.atomic():
            user = form.save(commit=False)
            user.is_active = False  # until the email code is entered
            user.save()
        request.session[PENDING_SIGNUP] = user.pk
        _send_code(request, user, user.email, EmailOTP.Purpose.SIGNUP)
        return redirect("accounts:verify_email")
    return render(request, "accounts/register.html", {"form": form})


class LoginView(auth_views.LoginView):
    """Log in; an account that never verified its email is sent to the code page instead."""

    template_name = "accounts/login.html"
    redirect_authenticated_user = True

    def form_valid(self, form):
        response = super().form_valid(form)
        if not self.request.POST.get("remember"):
            self.request.session.set_expiry(0)  # "Keep me signed in" off: log out when the browser closes
        return response

    def form_invalid(self, form):
        user = User.objects.filter(username=form.data.get("username", ""), is_active=False).first()
        if (user is not None and not user.profile.email_verified
                and user.check_password(form.data.get("password", ""))):
            self.request.session[PENDING_SIGNUP] = user.pk
            messages.warning(self.request, "Please verify your email address to finish signing up.")
            _send_code(self.request, user, user.email, EmailOTP.Purpose.SIGNUP)
            return redirect("accounts:verify_email")
        return super().form_invalid(form)


def _pending(request):
    """(user, email, purpose) being verified, or None."""
    if request.user.is_authenticated:
        email = request.session.get(PENDING_EMAIL)
        return (request.user, email, EmailOTP.Purpose.CHANGE_EMAIL) if email else None
    user = User.objects.filter(pk=request.session.get(PENDING_SIGNUP), is_active=False).first()
    if user is None or user.profile.email_verified:
        return None
    return user, user.email, EmailOTP.Purpose.SIGNUP


def verify_email(request):
    pending = _pending(request)
    if pending is None:
        return redirect("accounts:profile" if request.user.is_authenticated else "accounts:login")
    user, email, purpose = pending
    form = OTPForm(request.POST or None)

    if request.method == "POST" and request.POST.get("action") == "resend":
        _send_code(request, user, email, purpose)
        return redirect("accounts:verify_email")

    if request.method == "POST" and form.is_valid():
        result = otp.check(user, purpose, form.cleaned_data["code"])
        if not result.ok:
            form.add_error("code", result.error)
        elif purpose == EmailOTP.Purpose.SIGNUP:
            user.is_active = True
            user.save(update_fields=["is_active"])
            user.profile.email_verified = True
            user.profile.save(update_fields=["email_verified"])
            request.session.pop(PENDING_SIGNUP, None)
            login(request, user, backend="django.contrib.auth.backends.ModelBackend")
            messages.success(request, f"Email verified. Welcome, {user.first_name or user.username}!")
            return redirect("workouts:dashboard")
        else:
            if User.objects.filter(email__iexact=result.otp.email).exclude(pk=user.pk).exists():
                form.add_error("code", "Another account started using this email in the meantime.")
            else:
                user.email = result.otp.email
                user.save(update_fields=["email"])
                user.profile.email_verified = True
                user.profile.save(update_fields=["email_verified"])
                request.session.pop(PENDING_EMAIL, None)
                messages.success(request, f"Email address verified: {user.email}.")
                return redirect("accounts:profile")

    return render(request, "accounts/verify_email.html", {
        "form": form, "masked_email": otp.mask_email(email), "minutes": otp.OTP_TTL_MINUTES,
        "is_signup": purpose == EmailOTP.Purpose.SIGNUP,
    })


@login_required
@require_POST
def send_verification(request):
    """Verify the current address (accounts created before email verification existed)."""
    request.session[PENDING_EMAIL] = request.user.email
    _send_code(request, request.user, request.user.email, EmailOTP.Purpose.CHANGE_EMAIL)
    return redirect("accounts:verify_email")


@login_required
def profile(request):
    old_email = request.user.email
    user_form = UserForm(request.POST or None, instance=request.user)
    profile_form = ProfileForm(request.POST or None, instance=request.user.profile)
    if request.method == "POST" and user_form.is_valid() and profile_form.is_valid():
        new_email = user_form.cleaned_data["email"]
        user = user_form.save(commit=False)
        user.email = old_email  # the new address only replaces it once verified
        user.save()
        profile_form.save()
        if new_email.lower() != (old_email or "").lower():
            request.session[PENDING_EMAIL] = new_email
            _send_code(request, request.user, new_email, EmailOTP.Purpose.CHANGE_EMAIL)
            return redirect("accounts:verify_email")
        messages.success(request, "Profile updated.")
        return redirect("accounts:profile")
    return render(request, "accounts/profile.html", {"user_form": user_form, "profile_form": profile_form})
