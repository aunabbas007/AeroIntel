"""In-process aviation retrieval tools for the Google ADK agent."""
import logging
import re

logger = logging.getLogger("aerointel.retrieval")

_vector_store = None


def configure_vector_store(vector_store):
    global _vector_store
    _vector_store = vector_store


def _format_documents(documents):
    formatted = []
    for document in documents:
        metadata = document.metadata or {}
        source = metadata.get("source") or metadata.get("display_name")
        if source:
            source = str(source).replace("\\", "/").rsplit("/", 1)[-1]
            formatted.append(f"[Source: {source}]\n{document.page_content}")
        else:
            formatted.append(document.page_content)
    return "\n\n".join(formatted)


def search_aircraft(aircraft: str) -> str:
    """Search AeroIntel's knowledge base for a specific aircraft."""
    return _search_entity(aircraft, "aircraft")


def search_airline(airline: str) -> str:
    """Search AeroIntel's knowledge base for a specific airline."""
    return _search_entity(airline, "airline")


def search_aviation_knowledge(query: str) -> str:
    """Search AeroIntel's knowledge base for general aviation information."""
    if _vector_store is None:
        raise RuntimeError("Aviation retrieval is not initialized.")
    documents = _vector_store.similarity_search(query, k=3)
    logger.info("retrieval_tool tool=general query=%r docs=%d", query, len(documents))
    return _format_documents(documents) or "No relevant aviation information found."


def _search_entity(name: str, entity_type: str) -> str:
    if _vector_store is None:
        raise RuntimeError("Aviation retrieval is not initialized.")
    aliases = {
        "a350 900": "a350_900", "airbus a350 900": "a350_900",
        "a350 1000": "a350_1000", "airbus a350 1000": "a350_1000",
        "a320neo": "a320neo", "airbus a320neo": "a320neo",
        "787 9": "787_9", "boeing 787 9": "787_9",
        "787 10": "787_10", "boeing 787 10": "787_10",
        "777 200lr": "777_200lr", "boeing 777 200lr": "777_200lr",
        "777 300er": "777_300er", "boeing 777 300er": "777_300er",
        "air india": "air_india", "british airways": "british_airways",
        "emirates": "emirates", "etihad": "etihad_airways",
        "etihad airways": "etihad_airways", "lufthansa": "lufthansa",
        "qatar": "qatar_airways", "qatar airways": "qatar_airways",
        "singapore airlines": "singapore_airlines",
        "turkish airlines": "turkish_airlines",
    }
    normalized = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    entity_id = aliases.get(normalized)
    if entity_id:
        docs = _vector_store.similarity_search(
            name, k=1, filter={"type": entity_type, "entity_id": entity_id}
        )
        logger.info("retrieval_tool tool=%s name=%r entity_id=%s docs=%d", entity_type, name, entity_id, len(docs))
        if docs:
            return _format_documents(docs)
    docs = _vector_store.similarity_search(
        f"Information about {entity_type} {name}",
        k=3,
        filter={"type": entity_type},
    )
    logger.info("retrieval_tool tool=%s name=%r fallback=true docs=%d", entity_type, name, len(docs))
    if not docs:
        return f"No {entity_type} information found for {name}."
    return _format_documents(docs)
