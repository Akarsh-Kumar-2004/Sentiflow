"""Database engine and session handling (SQLAlchemy 2 + psycopg 3)."""
from __future__ import annotations

import os
from collections.abc import Iterator

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

load_dotenv()

DEFAULT_URL = "postgresql+psycopg://sentiflow:sentiflow@localhost:5432/sentiflow"


def database_url() -> str:
    """Accept plain postgres:// or postgresql:// URLs (Neon, Supabase) and force psycopg 3."""
    url = os.getenv("DATABASE_URL", DEFAULT_URL).strip()
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


class Base(DeclarativeBase):
    pass


engine = create_engine(database_url(), pool_pre_ping=True)
SessionLocal = sessionmaker(engine, expire_on_commit=False)


def get_session() -> Iterator[Session]:
    with SessionLocal() as session:
        yield session
