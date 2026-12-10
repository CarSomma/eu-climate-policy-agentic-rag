"""Document retrieval behind a small interface.

The search tool depends on the ``Retriever`` protocol, not on ChromaDB, so a
different backend (BM25, a hosted vector database, a fake in tests) can be
swapped in without touching the tool or the agent.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from chromadb.api.models.Collection import Collection

from eu_climate_policy_rag.qa.vector_store import (
    DEFAULT_CHROMA_DIR,
    open_collection,
    search_collection,
    write_records,
)


class Retriever(Protocol):
    """Return the records most relevant to a query, best match first."""

    def search(self, query: str, num_results: int) -> list[dict[str, Any]]:
        """Return up to ``num_results`` records ranked by relevance."""
        ...


class ChromaRetriever:
    """Retrieve records from a ChromaDB collection by cosine distance.

    Vector search always returns the nearest records, so a query unrelated to
    the corpus still gets results; the LLM decides whether they are relevant.
    """

    def __init__(self, collection: Collection) -> None:
        """Wrap an existing collection (stored or in memory)."""
        self.collection = collection

    @classmethod
    def from_documents(
        cls,
        documents: Sequence[dict[str, Any]],
        embedding_function: Any | None = None,
    ) -> "ChromaRetriever":
        """Embed ``documents`` into a temporary in-memory collection."""
        return cls(
            write_records(list(documents), embedding_function=embedding_function)
        )

    @classmethod
    def from_directory(
        cls,
        persist_directory: str | Path = DEFAULT_CHROMA_DIR,
    ) -> "ChromaRetriever":
        """Open the stored collection built by ``eu-climate-index``."""
        return cls(open_collection(persist_directory))

    def search(self, query: str, num_results: int) -> list[dict[str, Any]]:
        """Return the ``num_results`` nearest records to ``query``."""
        return search_collection(self.collection, query, num_results)
