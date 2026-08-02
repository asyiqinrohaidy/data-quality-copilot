"""
Mounts REST endpoints at /, GraphQL at /graphql, and the static frontend
at / (as a fallback for paths not matched by the API/GraphQL routes above).
Run with: uvicorn main:app --reload (from src/api/)
"""

from pathlib import Path

from fastapi.staticfiles import StaticFiles

from rest import app
from graphql_api import graphql_router

app.include_router(graphql_router, prefix="/graphql")

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="frontend")
