"""Agentic RAG wrapper for EU climate policy Q&A.

The agent lives here. Prompts, web search configuration, answer rendering and
the command-line app live in sibling modules and are re-exported below, so the
historical ``eu_climate_policy_rag.qa.rag`` import paths keep working.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from chromadb.api.models.Collection import Collection
from openai import OpenAI
from pydantic import ValidationError

from eu_climate_policy_rag.core.agent import AbstractAgent
from eu_climate_policy_rag.core.logging_utils import get_logger
from eu_climate_policy_rag.core.metrics import DEFAULT_PRICING, ResponseUsageTracker
from eu_climate_policy_rag.core.models import (
    CleanedDocumentRecordModel,
    ClimateAnswerOutputModel,
    RagAnswerModel,
    RagConfigModel,
    StructuredRagAnswerModel,
    UsageModel,
)
from eu_climate_policy_rag.core.tools import ToolRegistry
from eu_climate_policy_rag.qa.citations import (
    WEB_CITATION_MARKER as WEB_CITATION_MARKER,
)
from eu_climate_policy_rag.qa.citations import strip_citation_markers
from eu_climate_policy_rag.qa.prompts import (
    DEFAULT_INSTRUCTIONS,
    WEB_SEARCH_INSTRUCTIONS,
)
from eu_climate_policy_rag.qa.rendering import ANSWER_THEME as ANSWER_THEME
from eu_climate_policy_rag.qa.rendering import print_answer as print_answer
from eu_climate_policy_rag.qa.retrieval import ChromaRetriever, Retriever
from eu_climate_policy_rag.qa.tools import (
    SearchDocumentsResultMiddleware,
    SearchDocumentsTool,
)
from eu_climate_policy_rag.qa.tools import (
    format_context_item as format_context_item,
)
from eu_climate_policy_rag.qa.vector_store import DEFAULT_CHROMA_DIR
from eu_climate_policy_rag.qa.web_search import (
    DEFAULT_WEB_ALLOWED_DOMAINS,
    build_web_search_tool,
)

LOGGER = get_logger(__name__)


class ClimatePolicyAgent(AbstractAgent):
    """Answer EU climate policy questions with an LLM-driven search loop."""

    def __init__(
        self,
        documents: Sequence[dict[str, Any]],
        openai_client: OpenAI | None = None,
        model: str = "gpt-5.4-mini",
        instructions: str | None = None,
        num_results: int = 5,
        max_chars_per_doc: int = 2000,
        max_turns: int = 10,
        search_tool: SearchDocumentsTool | None = None,
        enable_web_search: bool = False,
        web_search_location: dict[str, str] | None = None,
        web_allowed_domains: Sequence[str] | None = DEFAULT_WEB_ALLOWED_DOMAINS,
        collection: Collection | None = None,
        retriever: Retriever | None = None,
    ) -> None:
        self.documents = [
            CleanedDocumentRecordModel.model_validate(document).model_dump()
            for document in documents
        ]

        # Use web_search-aware instructions if web_search is enabled
        if instructions is None:
            instructions = (
                WEB_SEARCH_INSTRUCTIONS if enable_web_search else DEFAULT_INSTRUCTIONS
            )

        self.config = RagConfigModel(
            model=model,
            num_results=num_results,
            instructions=instructions,
            max_chars_per_doc=max_chars_per_doc,
        )
        self.search_tool = search_tool or SearchDocumentsTool(
            documents=self.documents,
            num_results=self.config.num_results,
            max_chars_per_doc=self.config.max_chars_per_doc,
            collection=collection,
            retriever=retriever,
        )
        self._current_run_sources: list[str] = []

        builtin_tools = (
            [build_web_search_tool(web_allowed_domains, web_search_location)]
            if enable_web_search
            else []
        )

        super().__init__(
            openai_client=openai_client,
            model=self.config.model,
            instructions=self.config.instructions,
            tools=ToolRegistry(
                function_tools=[self.search_tool.function_tool],
                builtin_tools=builtin_tools,
                middleware=[
                    SearchDocumentsResultMiddleware(
                        collect_sources=self._current_run_sources.extend,
                    )
                ],
            ),
            max_turns=max_turns,
        )

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        openai_client: OpenAI | None = None,
        model: str = "gpt-5.4-mini",
        instructions: str | None = None,
        num_results: int = 5,
        max_chars_per_doc: int = 2000,
        max_turns: int = 10,
        enable_web_search: bool = False,
        web_search_location: dict[str, str] | None = None,
        web_allowed_domains: Sequence[str] | None = DEFAULT_WEB_ALLOWED_DOMAINS,
    ) -> "ClimatePolicyAgent":
        """Load cleaned JSON records and build a configured RAG agent."""
        with Path(path).open(encoding="utf-8") as file:
            documents = json.load(file)
        return cls(
            documents=documents,
            openai_client=openai_client,
            model=model,
            instructions=instructions,
            num_results=num_results,
            max_chars_per_doc=max_chars_per_doc,
            max_turns=max_turns,
            enable_web_search=enable_web_search,
            web_search_location=web_search_location,
            web_allowed_domains=web_allowed_domains,
        )

    @classmethod
    def from_chroma(
        cls,
        persist_directory: str | Path = DEFAULT_CHROMA_DIR,
        openai_client: OpenAI | None = None,
        model: str = "gpt-5.4-mini",
        instructions: str | None = None,
        num_results: int = 5,
        max_chars_per_doc: int = 2000,
        max_turns: int = 10,
        enable_web_search: bool = False,
        web_search_location: dict[str, str] | None = None,
        web_allowed_domains: Sequence[str] | None = DEFAULT_WEB_ALLOWED_DOMAINS,
    ) -> "ClimatePolicyAgent":
        """Open the stored ChromaDB vector store and build an agent that searches it."""
        return cls(
            documents=[],
            openai_client=openai_client,
            model=model,
            instructions=instructions,
            num_results=num_results,
            max_chars_per_doc=max_chars_per_doc,
            max_turns=max_turns,
            enable_web_search=enable_web_search,
            web_search_location=web_search_location,
            web_allowed_domains=web_allowed_domains,
            retriever=ChromaRetriever.from_directory(persist_directory),
        )

    def search(self, query: str) -> list[dict[str, Any]]:
        """Search the local document index for relevant records."""
        return self.search_tool.search(query)

    def _execute_tool_call(self, tool_call: Any) -> dict[str, Any]:
        """Dispatch a function_call to the search tool and collect sources as a side-effect."""
        arguments = json.loads(tool_call.arguments)
        if self.tools.get(tool_call.name) is None:
            LOGGER.error("Unknown RAG tool requested: %s", tool_call.name)
        elif tool_call.name == self.search_tool.name:
            LOGGER.info("Searching: %s", arguments["query"])

        result = self._tool_executor.run_sync(
            tool_call.name,
            arguments,
            call_id=tool_call.call_id,
        )
        if result.ok:
            output = str(result.value)
        else:
            output = result.error.message if result.error is not None else result.output

        return {
            "type": "function_call_output",
            "call_id": tool_call.call_id,
            "output": output,
        }

    def run(self, query: str) -> RagAnswerModel:
        """Implement the abstract ``run`` method; delegates to ``answer``."""
        return self.answer(query)

    def answer(self, query: str) -> RagAnswerModel:
        """Answer a user question using iterative document search."""
        self._current_run_sources.clear()
        final_answer, _ = self._run_loop(query)
        sources = list(dict.fromkeys(s for s in self._current_run_sources if s))
        return RagAnswerModel(
            query=query, answer=strip_citation_markers(final_answer), sources=sources
        )

    def answer_structured(self, query: str) -> StructuredRagAnswerModel:
        """Answer with JSON that follows ``ClimateAnswerOutputModel`` (OpenAI structured output).

        The tool loop runs as usual; only the final message is constrained to the
        schema. If the run ends without valid JSON (for example the turn limit is
        reached), the text comes back as ``answer`` with no targets.
        """
        self._current_run_sources.clear()
        self.usage_tracker = ResponseUsageTracker(DEFAULT_PRICING)
        self.web_search_calls = 0
        self.text_format = {
            "type": "json_schema",
            "name": "climate_answer",
            "schema": ClimateAnswerOutputModel.model_json_schema(),
            "strict": True,
        }
        try:
            final_answer, _ = self._run_loop(query)
        finally:
            self.text_format = None
            tracker, self.usage_tracker = self.usage_tracker, None
        usage = self._usage_summary(tracker)
        final_answer = strip_citation_markers(final_answer)
        try:
            output = ClimateAnswerOutputModel.model_validate_json(final_answer)
        except ValidationError:
            LOGGER.warning(
                "Final answer was not valid structured JSON; returning it as text"
            )
            sources = list(dict.fromkeys(s for s in self._current_run_sources if s))
            return StructuredRagAnswerModel(
                query=query,
                answer=final_answer,
                targets=[],
                sources=sources,
                usage=usage,
            )
        return StructuredRagAnswerModel(query=query, usage=usage, **output.model_dump())

    def _usage_summary(self, tracker: ResponseUsageTracker) -> UsageModel:
        """Sum token use and estimated cost over every model call of one answer."""
        models = [record.model for record in tracker.records if record.model]
        return UsageModel(
            model=models[-1] if models else None,
            model_calls=len(tracker.records),
            input_tokens=tracker.total_input_tokens,
            cached_input_tokens=sum(
                record.cached_input_tokens for record in tracker.records
            ),
            output_tokens=tracker.total_output_tokens,
            total_tokens=tracker.total_tokens,
            web_search_calls=self.web_search_calls,
            estimated_cost_usd=tracker.total_estimated_cost_usd,
        )


def __getattr__(name: str) -> Any:
    """Resolve the CLI names lazily: ``qa.cli`` imports this module."""
    if name in {"app", "main"}:
        from eu_climate_policy_rag.qa import cli

        return getattr(cli, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
