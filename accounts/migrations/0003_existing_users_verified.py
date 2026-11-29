"""Accounts created before email verification existed stay usable: mark them verified.
Their automatic report emails stay off (their addresses were never checked, e.g. demo users)."""

from django.db import migrations


def forwards(apps, schema_editor):
    Profile = apps.get_model("accounts", "Profile")
    Profile.objects.update(email_verified=True, email_reports=False)


class Migration(migrations.Migration):
    dependencies = [("accounts", "0002_email_verification")]
    operations = [migrations.RunPython(forwards, migrations.RunPython.noop)]
