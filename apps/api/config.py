"""
NyayaLens API — Environment Configuration
Loads and validates all environment variables at startup.
"""

from functools import lru_cache
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application ---
    app_name: str = "NyayaLens"
    app_version: str = "3.0.0"
    debug: bool = False
    environment: str = "development"  # development | staging | production

    # --- Groq ---
    # Set GROQ_API_KEY, GROQ_MODEL_PRIMARY, GROQ_MODEL_FALLBACK in .env
    # List the models your key can use: GET https://api.groq.com/openai/v1/models
    groq_api_key: str
    groq_model_primary: str = "openai/gpt-oss-120b"  # override via GROQ_MODEL_PRIMARY
    groq_model_fallback: str = "openai/gpt-oss-20b"  # override via GROQ_MODEL_FALLBACK
    groq_timeout_seconds: int = 30
    groq_temperature: float = 0.1
    # Groq counts prompt + max_tokens against the per-minute token limit (8K on
    # the free tier), so this is sized to a real answer (about 1.5K), not 4K.
    groq_max_tokens: int = 2048
    # gpt-oss models think before answering; "low" roughly halves that thinking,
    # which makes analyses faster and lets more fit in the token limits.
    # Empty disables it (needed for models without reasoning).
    groq_reasoning_effort: str = "low"

    # --- Pinecone (optional: without it, retrieval uses keyword matching) ---
    pinecone_api_key: str = ""
    pinecone_index: str = "nyayalens-legal"
    # Embeddings come from Pinecone Inference, so no model runs on this server.
    # The index dimension must match the model (llama-text-embed-v2: 1024).
    pinecone_embed_model: str = "llama-text-embed-v2"
    # Where the indexing script creates the index (serverless).
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    # Covers both hosted calls (embed the query, then search), so it is above 2 s.
    pinecone_timeout_seconds: float = 5.0

    # --- PostgreSQL (optional: without it, cases are kept in memory) ---
    database_url: str = ""
    db_pool_size: int = 5
    db_max_overflow: int = 10
    db_pool_timeout: int = 30

    # --- Redis ---
    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = 3600  # 1 hour

    # --- Rate Limiting ---
    rate_limit_per_hour: int = 10

    # --- Proxy ---
    # Shared with the Next.js proxy. When a request carries this secret, the API
    # trusts its X-Client-IP header, so rate limits apply per visitor rather than
    # to the proxy's own address. Leave empty to use the connecting address.
    proxy_secret: str = ""

    # --- CORS ---
    cors_origins: str = "http://localhost:3000"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",")]

    @property
    def async_database_url(self) -> str:
        """The database URL with the asyncpg driver and asyncpg's query parameters.

        Hosted providers (Neon, Supabase, Render) hand out libpq-style URLs such as
        ``postgresql://...?sslmode=require&channel_binding=require``. asyncpg takes
        ``ssl`` instead of ``sslmode`` and rejects ``channel_binding``.
        """
        url = self.database_url
        if url.startswith("postgresql://"):
            url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
        elif url.startswith("postgres://"):
            url = url.replace("postgres://", "postgresql+asyncpg://", 1)

        parts = urlsplit(url)
        if not parts.query:
            return url
        params = []
        for key, value in parse_qsl(parts.query, keep_blank_values=True):
            if key == "sslmode":
                params.append(("ssl", value))
            elif key != "channel_binding":
                params.append((key, value))
        return urlunsplit(parts._replace(query=urlencode(params)))


@lru_cache
def get_settings() -> Settings:
    """Singleton settings instance — cached after first call."""
    return Settings()
