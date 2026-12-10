"""The LLM client interface the agents depend on.

Agents only need ``client.responses.create(...)`` from the OpenAI Responses
API. Typing the dependency as this protocol, rather than ``openai.OpenAI``,
lets tests and other providers pass any object with the same shape.
"""

from typing import Any, Protocol


class ResponsesAPI(Protocol):
    """The ``responses`` resource of an OpenAI-compatible client."""

    def create(self, *args: Any, **kwargs: Any) -> Any:
        """Create one model response."""
        ...


class LLMClient(Protocol):
    """An OpenAI-compatible client exposing the Responses API."""

    @property
    def responses(self) -> ResponsesAPI:
        """Return the Responses API resource."""
        ...
