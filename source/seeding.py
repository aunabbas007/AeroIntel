"""Fill an empty Pinecone namespace from the bundled ./data files.

Uses the same chunking and stable IDs as migrate_pinecone_embeddings.py, so it
is safe to run repeatedly: existing chunks are replaced, not duplicated.
"""
import logging

from source.chunking import split_documents
from source.indexing import stable_document_ids
from source.loader import load_documents

logger = logging.getLogger("aerointel.seeding")

BATCH_SIZE = 16


def seed_namespace(vector_store, expected_min: int = 1) -> int:
    """Embed and upsert every source chunk; return the number of chunks."""
    chunks = split_documents(load_documents())
    if not chunks:
        raise RuntimeError("No source chunks found under ./data.")

    ids = stable_document_ids(chunks)
    logger.info("seeding_started chunks=%d", len(chunks))

    for start in range(0, len(chunks), BATCH_SIZE):
        end = start + BATCH_SIZE
        vector_store.add_documents(chunks[start:end], ids=ids[start:end])
        logger.info("seeding_progress indexed=%d/%d", min(end, len(chunks)), len(chunks))

    logger.info("seeding_completed chunks=%d", len(chunks))
    return len(chunks)
