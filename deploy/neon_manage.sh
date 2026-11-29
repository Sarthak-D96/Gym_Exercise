#!/bin/sh
# Run a manage.py command against the Neon database (instead of the local one).
#
#   deploy/neon_manage.sh migrate
#   deploy/neon_manage.sh install_model ml_models/gymrec_model_two_stage-20261125-1933
#   deploy/neon_manage.sh seed_demo
#
# Plain `python manage.py ...` and runserver use the local PostgreSQL (POSTGRES_* in .env);
# the Neon URLs are kept in .env as NEON_DATABASE_URL / NEON_DATABASE_URL_UNPOOLED.
set -e
cd "$(dirname "$0")/.."
. deploy/neon_env.sh
exec .venv/bin/python manage.py "$@"
