"""Re-index AeroIntel's source documents with Pinecone-hosted embeddings.

Run locally after setting PINECONE_API_KEY and PINECONE_INDEX_NAME:
    python migrate_pinecone_embeddings.py

This writes to namespace 'llama384' and leaves the old default namespace intact.
"""
import os

from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore

from source.embeddings import PineconeHosted
from source.loader import load_documents
from source.chunking import split_documents
from source.indexing import stable_document_ids


INDEX_NAME = os.environ["PINECONE_INDEX_NAME"]
NAMESPACE = os.getenv("PINECONE_NAMESPACE", "llama384")
BATCH_SIZE = 16


def main():
    documents = load_documents()
    chunks = split_documents(documents)
    if not chunks:
        raise RuntimeError("No source chunks found under ./data.")

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    if INDEX_NAME not in pc.list_indexes().names():
        raise RuntimeError(f"Pinecone index '{INDEX_NAME}' does not exist.")

    description = pc.describe_index(INDEX_NAME)
    if description.dimension != 384:
        raise RuntimeError(
            f"Index dimension is {description.dimension}; expected 384."
        )

    store = PineconeVectorStore(
        index=pc.Index(INDEX_NAME),
        embedding=PineconeHosted(),
        namespace=NAMESPACE,
    )
    ids = stable_document_ids(chunks)

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        batch_ids = ids[start:start + BATCH_SIZE]
        store.add_documents(batch, ids=batch_ids)
        print(f"Indexed {min(start + len(batch), len(chunks))}/{len(chunks)} chunks")

    stats = pc.Index(INDEX_NAME).describe_index_stats()
    namespace_stats = (stats.namespaces or {}).get(NAMESPACE)
    count = namespace_stats.vector_count if namespace_stats else 0
    if count < len(chunks):
        raise RuntimeError(
            f"Migration verification failed: namespace has {count} vectors; "
            f"expected at least {len(chunks)}."
        )
    print(f"Migration complete: {count} vectors in namespace '{NAMESPACE}'.")


if __name__ == "__main__":
    main()
