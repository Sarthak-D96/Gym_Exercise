from django import forms
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.models import User

from .models import Profile


class RegisterForm(UserCreationForm):
    first_name = forms.CharField(max_length=150, label="Name")
    email = forms.EmailField()

    class Meta(UserCreationForm.Meta):
        model = User
        fields = ("username", "first_name", "email")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["username"].help_text = "Letters, digits and @ . + - _ only."
        self.fields["password1"].help_text = "At least 8 characters; not all numbers or too common."
        self.fields["password2"].help_text = ""
        placeholders = {"first_name": "Your name", "username": "e.g. riya_lifts", "email": "you@example.com"}
        for name, text in placeholders.items():
            self.fields[name].widget.attrs["placeholder"] = text

    def clean_email(self):
        email = self.cleaned_data["email"].lower()
        if User.objects.filter(email__iexact=email).exists():
            raise forms.ValidationError("An account with this email already exists.")
        return email


class UserForm(forms.ModelForm):
    email = forms.EmailField(help_text="Changing it sends a verification code to the new address.")

    class Meta:
        model = User
        fields = ("first_name", "email")
        labels = {"first_name": "Name"}

    def clean_email(self):
        email = self.cleaned_data["email"].lower()
        if User.objects.filter(email__iexact=email).exclude(pk=self.instance.pk).exists():
            raise forms.ValidationError("Another account already uses this email.")
        return email


class OTPForm(forms.Form):
    code = forms.CharField(
        label="Verification code", max_length=12,
        widget=forms.TextInput(attrs={"inputmode": "numeric", "autocomplete": "one-time-code",
                                      "placeholder": "••••••", "autofocus": True, "class": "code-input"}))


class ProfileForm(forms.ModelForm):
    class Meta:
        model = Profile
        fields = ("height_cm", "weight_kg", "fitness_goal", "weekly_target_sessions", "email_reports")
        labels = {
            "height_cm": "Height (cm)",
            "weight_kg": "Weight (kg)",
            "weekly_target_sessions": "Weekly target (sessions)",
        }
