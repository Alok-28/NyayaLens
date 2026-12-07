"""
SQLAlchemy async engine and session factory.
All database access goes through the async session provided here.
"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from apps.api.config import get_settings


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""

    pass


def _build_engine():
    """Create the async engine from settings."""
    settings = get_settings()
    # Without DATABASE_URL the engine is never used (main.py skips the database),
    # but modules import it, so it is built against a placeholder URL. Creating an
    # engine does not open a connection.
    url = settings.async_database_url or "postgresql+asyncpg://unconfigured@localhost:1/none"
    return create_async_engine(
        url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_timeout=settings.db_pool_timeout,
        pool_pre_ping=True,
        echo=settings.debug,
    )


engine = _build_engine()

async_session_factory = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


async def get_async_session():
    """
    Dependency-injectable async session generator.
    Commits on success, rolls back on exception, always closes.
    """
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()
