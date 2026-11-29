# Sourced by deploy/*.sh: point DATABASE_URL(_UNPOOLED) at Neon, from NEON_* in .env.
_neon_get() { grep -E "^$1=" .env 2>/dev/null | head -1 | cut -d= -f2- | sed -e 's/^["'"'"']//' -e 's/["'"'"']$//'; }
NEON_URL="${NEON_DATABASE_URL:-$(_neon_get NEON_DATABASE_URL)}"
NEON_URL_UNPOOLED="${NEON_DATABASE_URL_UNPOOLED:-$(_neon_get NEON_DATABASE_URL_UNPOOLED)}"
if [ -z "$NEON_URL" ]; then
    echo "NEON_DATABASE_URL is not set in .env (see DEPLOY.md)." >&2
    exit 1
fi
export DATABASE_URL="$NEON_URL"
export DATABASE_URL_UNPOOLED="${NEON_URL_UNPOOLED:-$NEON_URL}"
unset NEON_URL NEON_URL_UNPOOLED
