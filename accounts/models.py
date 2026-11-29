from django.conf import settings
from django.db import models
from django.db.models.signals import post_save
from django.dispatch import receiver


class Profile(models.Model):
    """Extra user information (class diagram: User — name, email via auth.User)."""

    class Goal(models.TextChoices):
        STRENGTH = "strength", "Build strength"
        ENDURANCE = "endurance", "Improve endurance"
        WEIGHT_LOSS = "weight_loss", "Lose weight"
        GENERAL = "general", "General fitness"

    user = models.OneToOneField(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="profile")
    height_cm = models.PositiveSmallIntegerField(null=True, blank=True)
    weight_kg = models.DecimalField(max_digits=5, decimal_places=1, null=True, blank=True)
    fitness_goal = models.CharField(max_length=20, choices=Goal.choices, default=Goal.GENERAL)
    weekly_target_sessions = models.PositiveSmallIntegerField(default=3)
    email_verified = models.BooleanField(default=False, help_text="The user proved they own their email (OTP).")
    email_reports = models.BooleanField(
        "Email me a report after each workout", default=True,
        help_text="Sent to your verified email address when you end a workout.")
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Profile<{self.user.username}>"


@receiver(post_save, sender=settings.AUTH_USER_MODEL)
def create_profile(sender, instance, created, **kwargs):
    if created:
        Profile.objects.get_or_create(user=instance)


class EmailOTP(models.Model):
    """
    A one-time code sent by email to prove the user owns an address: at sign-up (the account
    stays inactive until then) or when changing the email address. Only a keyed hash of the
    code is stored. See accounts/otp.py for the rules (expiry, attempts, resend limits).
    """

    class Purpose(models.TextChoices):
        SIGNUP = "signup", "Verify email at sign-up"
        CHANGE_EMAIL = "change_email", "Verify a new email address"

    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="email_otps")
    email = models.EmailField(help_text="The address the code was sent to (and that gets verified).")
    purpose = models.CharField(max_length=20, choices=Purpose.choices)
    code_hash = models.CharField(max_length=64)
    created_at = models.DateTimeField(auto_now_add=True)
    expires_at = models.DateTimeField()
    attempts = models.PositiveSmallIntegerField(default=0)
    used_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["user", "purpose", "-created_at"])]

    def __str__(self):
        return f"OTP<{self.user.username}, {self.purpose}, {self.email}>"
