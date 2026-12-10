"""Configuration of the OpenAI built-in ``web_search`` tool."""

from collections.abc import Mapping, Sequence
from typing import Any

# Domains web_search may read (subdomains included). Official sources only, so
# arbitrary pages, the main route for indirect prompt injection, are never seen.
# Extend per run with --allow-domain, or turn the filter off with --any-domain.
DEFAULT_WEB_ALLOWED_DOMAINS: tuple[str, ...] = (
    "europa.eu",
    "unfccc.int",
    "ipcc.ch",
    "oecd.org",
    "iea.org",
    "comune.torino.it",
)


def build_web_search_tool(
    allowed_domains: Sequence[str] | None = DEFAULT_WEB_ALLOWED_DOMAINS,
    location: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return the Responses API schema of the built-in ``web_search`` tool.

    ``allowed_domains`` limits the sites the tool may read (``None`` or empty
    means any site). ``location`` adds approximate user location context, for
    example ``{"city": "Turin", "country": "IT"}``.
    """
    tool: dict[str, Any] = {"type": "web_search"}
    if allowed_domains:
        tool["filters"] = {"allowed_domains": list(allowed_domains)}
    if location:
        tool["user_location"] = {"type": "approximate", **location}
    return tool
