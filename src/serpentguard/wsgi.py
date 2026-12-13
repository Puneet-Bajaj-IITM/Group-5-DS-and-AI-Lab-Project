"""Production WSGI entry point for Cloud Run and other managed hosts."""

import os

from serpentguard.voting_api import make_app


database_url = os.environ.get("DATABASE_URL")
if not database_url:
    raise RuntimeError("DATABASE_URL must point to a persistent SQLAlchemy database")

app = make_app(database_url)
