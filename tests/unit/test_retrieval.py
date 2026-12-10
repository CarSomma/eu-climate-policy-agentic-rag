"""The search tool and agent accept any object that follows ``Retriever``."""

from typing import Any

import pytest

from eu_climate_policy_rag.qa.rag import ClimatePolicyAgent
from eu_climate_policy_rag.qa.tools import SearchDocumentsTool

pytestmark = pytest.mark.unit

RECORD = {
    "source": "European Climate Law",
    "reference": "Regulation (EU) 2021/1119",
    "article": "Article 4",
    "topic": "climate_law",
    "text": "Net greenhouse gas emissions shall be reduced by at least 55% by 2030.",
}


class FakeRetriever:
    """In-memory retriever that records the calls it receives."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, num_results: int) -> list[dict[str, Any]]:
        self.calls.append((query, num_results))
        return self.records[:num_results]


def test_search_tool_uses_injected_retriever() -> None:
    retriever = FakeRetriever([RECORD])
    tool = SearchDocumentsTool(num_results=3, retriever=retriever)

    result = tool.run("2030 target")

    assert retriever.calls == [("2030 target", 3)]
    assert result.sources == ["Regulation (EU) 2021/1119: European Climate Law"]
    assert "at least 55%" in result.context


def test_agent_passes_retriever_to_default_search_tool() -> None:
    retriever = FakeRetriever([RECORD])
    agent = ClimatePolicyAgent([], openai_client=object(), retriever=retriever)

    assert agent.search_tool.retriever is retriever
    assert agent.search("2030 target") == [RECORD]
