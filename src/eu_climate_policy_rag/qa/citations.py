"""Clean-up of citation tokens in model answers."""

import re

WEB_CITATION_MARKER = re.compile(r"\s*\ue200[^\ue201]*\ue201")


def strip_citation_markers(text: str) -> str:
    """Remove the model's private-use web citation tokens (e.g. "\ue200cite\ue202turn0search0\ue201").

    With web_search available the model sometimes emits them even for answers
    from local documents; they render as junk like "citeturn0search0".
    """
    return WEB_CITATION_MARKER.sub("", text)
