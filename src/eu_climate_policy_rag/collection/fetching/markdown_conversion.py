"""Markdown conversion helpers for fetched content."""

import io
from pathlib import Path

from markitdown import MarkItDown

from eu_climate_policy_rag.core.types import CachedContent


class MarkdownConverter:
    """Convert cached HTML or file content to Markdown."""

    def __init__(self, converter: MarkItDown | None = None) -> None:
        self.converter = converter or MarkItDown()

    def convert_cached(self, cached: CachedContent) -> str:
        """Convert one cached HTML or file payload to Markdown."""
        if cached.get("format") == "html":
            html = cached.get("html")
            if html is None:
                msg = "Cached HTML content has no 'html' field."
                raise ValueError(msg)
            converted = self.converter.convert_stream(
                io.BytesIO(html.encode("utf-8")),
                file_extension=".html",
            )
            return converted.markdown

        tmp_path = cached.get("tmp_path")
        if tmp_path is None:
            msg = "Cached file content has no 'tmp_path' field."
            raise ValueError(msg)
        converted = self.converter.convert(tmp_path)
        Path(tmp_path).unlink()
        return converted.markdown
