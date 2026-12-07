"""
Build the Pinecone index from the bundled law dataset.

Embeds every section in laws.json with the Pinecone-hosted model
(PINECONE_EMBED_MODEL) and upserts it into PINECONE_INDEX, creating the
serverless index first if it does not exist. Re-running it updates the
vectors in place, so run it again after editing laws.json.

Usage (from the repository root, with PINECONE_API_KEY in .env):
  python packages/legal-data/embed_laws.py
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from apps.api.config import get_settings
from apps.api.services.embeddings import EmbeddingService
from apps.api.services.law_catalog import LawRecord, all_laws

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
logger = logging.getLogger("embed_laws")

UPSERT_BATCH = 100


def prepare_chunk(law: LawRecord) -> str:
    """The text embedded for one section: what it is, what it says, plain words."""
    parts = [
        f"{law.act} section {law.section_number}: {law.title}",
        f"Replaces: {law.replaces}" if law.replaces else "",
        law.full_text,
        f"In plain words: {law.simplified}" if law.simplified else "",
        f"Related terms: {', '.join(law.keywords)}" if law.keywords else "",
    ]
    return "\n".join(p for p in parts if p)


def build_metadata(law: LawRecord) -> dict[str, Any]:
    """Metadata stored with each vector. The API rebuilds sections from laws.json,
    so this is a fallback and a convenience for browsing the index."""
    return {
        "section_id": law.section_id,
        "act": law.act,
        "section_number": law.section_number,
        "title": law.title,
        "domain": law.domain,
        "replaces": law.replaces,
        "in_force": law.in_force,
    }


def ensure_index(pc: Any, name: str, dimension: int, cloud: str, region: str) -> None:
    """Create the serverless index if it does not exist, and wait until it is ready."""
    from pinecone import ServerlessSpec

    existing = {i.name: i for i in pc.list_indexes()}
    if name in existing:
        if existing[name].dimension != dimension:
            raise SystemExit(
                f"Index '{name}' has dimension {existing[name].dimension}, but the model "
                f"produces {dimension}. Delete the index or set PINECONE_INDEX to a new name."
            )
        logger.info("Index '%s' exists (dim=%d)", name, dimension)
        return

    logger.info("Creating index '%s' (dim=%d, cosine, %s/%s)", name, dimension, cloud, region)
    pc.create_index(
        name=name,
        dimension=dimension,
        metric="cosine",
        spec=ServerlessSpec(cloud=cloud, region=region),
    )
    while not pc.describe_index(name).status["ready"]:
        time.sleep(1)
    logger.info("Index '%s' is ready", name)


def main() -> None:
    settings = get_settings()
    if not settings.pinecone_api_key:
        raise SystemExit("PINECONE_API_KEY is not set (add it to .env).")

    from pinecone import Pinecone

    pc = Pinecone(api_key=settings.pinecone_api_key)
    embedder = EmbeddingService(settings, client=pc)

    laws = list(all_laws().values())
    chunks = [prepare_chunk(law) for law in laws]
    logger.info("Embedding %d sections with %s", len(chunks), embedder.model)
    vectors = embedder.encode_documents(chunks)

    ensure_index(
        pc,
        settings.pinecone_index,
        dimension=len(vectors[0]),
        cloud=settings.pinecone_cloud,
        region=settings.pinecone_region,
    )
    index = pc.Index(settings.pinecone_index)

    records = [
        {"id": law.section_id, "values": vec, "metadata": build_metadata(law)}
        for law, vec in zip(laws, vectors, strict=True)
    ]
    for start in range(0, len(records), UPSERT_BATCH):
        index.upsert(vectors=records[start : start + UPSERT_BATCH])
    logger.info("Upserted %d vectors into '%s'", len(records), settings.pinecone_index)

    # Serverless indexes are eventually consistent; wait until the count shows up.
    for _ in range(30):
        count = index.describe_index_stats().get("total_vector_count", 0)
        if count >= len(records):
            break
        time.sleep(1)
    logger.info("Index now holds %d vectors", count)


if __name__ == "__main__":
    main()
