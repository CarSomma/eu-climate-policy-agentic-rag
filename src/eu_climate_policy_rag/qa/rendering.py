"""Rich terminal rendering of RAG answers."""

from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.theme import Theme

from eu_climate_policy_rag.core.models import RagAnswerModel

# Explicit colours for every part of the answer, so nothing falls back to the
# terminal's default (white) foreground.
ANSWER_TEXT_COLOUR = "#8fbcbb"  # muted teal: readable, softer than bright cyan
ANSWER_THEME = Theme(
    {
        "markdown.item.bullet": "bold #88c0d0",
        "markdown.item.number": "bold #88c0d0",
        "markdown.h1": "bold #88c0d0",
        "markdown.h2": "bold #88c0d0",
        "markdown.h3": "bold #88c0d0",
        "markdown.link": "underline bright_blue",
        "markdown.link_url": "bright_blue",
        "markdown.code": "bold yellow",
    }
)


def print_answer(console: Console, question: str, result: RagAnswerModel) -> None:
    """Render the answer's Markdown in a panel, with the retrieved documents below it."""
    console.print(
        f"[bold green]Question:[/bold green] [yellow]{escape(question)}[/yellow]",
        highlight=False,
    )
    console.print(
        Panel(
            Markdown(result.answer, style=ANSWER_TEXT_COLOUR),
            title="[bold]Answer[/bold]",
            title_align="left",
            border_style="green",
            padding=(1, 2),
        )
    )
    if result.sources:
        console.print("[bold green]Documents searched:[/bold green]")
        for source in result.sources:
            console.print(
                f"  [green]•[/green] [magenta]{escape(source)}[/magenta]",
                highlight=False,
            )
