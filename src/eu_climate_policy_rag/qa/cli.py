"""The ``eu-climate-ask`` command-line interface."""

from typing import Annotated

import typer
from rich.console import Console

from eu_climate_policy_rag.core.models import DEFAULT_MODEL
from eu_climate_policy_rag.qa.rag import AgentOptions, ClimatePolicyAgent
from eu_climate_policy_rag.qa.rendering import ANSWER_THEME, print_answer
from eu_climate_policy_rag.qa.vector_store import DEFAULT_CHROMA_DIR
from eu_climate_policy_rag.qa.web_search import DEFAULT_WEB_ALLOWED_DOMAINS

app = typer.Typer(add_completion=False)


@app.command()
def main(
    question: Annotated[
        str,
        typer.Argument(help="The question to ask the RAG assistant."),
    ],
    data: Annotated[
        str | None,
        typer.Option(
            help="Search a JSON file instead of the vector store (embeds it in memory on every run).",
        ),
    ] = None,
    model: Annotated[str, typer.Option(help="OpenAI model to use.")] = DEFAULT_MODEL,
    num_results: Annotated[
        int,
        typer.Option(help="Number of documents to retrieve."),
    ] = 5,
    max_chars_per_doc: Annotated[
        int,
        typer.Option(help="Max characters per retrieved document."),
    ] = 2000,
    max_turns: Annotated[
        int,
        typer.Option(help="Max agent turns before stopping."),
    ] = 10,
    enable_web_search: Annotated[
        bool,
        typer.Option(
            "--enable-web-search/--no-web-search",
            help="Let the agent use web search when the local documents are not enough. "
            "On by default; the agent decides when to use it.",
        ),
    ] = True,
    web_search_city: Annotated[
        str | None,
        typer.Option(help="City for web search location context."),
    ] = None,
    web_search_country: Annotated[
        str | None,
        typer.Option(
            help="Country code for web search location context (e.g., IT, GB)."
        ),
    ] = None,
    chroma_dir: Annotated[
        str,
        typer.Option(
            help="Folder of the ChromaDB vector store built by eu-climate-index."
        ),
    ] = str(DEFAULT_CHROMA_DIR),
    allow_domain: Annotated[
        list[str] | None,
        typer.Option(
            "--allow-domain",
            help="Extra domain web search may read, on top of the official allowlist. Repeatable.",
        ),
    ] = None,
    any_domain: Annotated[
        bool,
        typer.Option(
            "--any-domain", help="Let web search read any site (no allowlist)."
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json", help="Print a structured JSON answer (answer, targets, sources)."
        ),
    ] = False,
) -> None:
    """Ask a question about EU climate policy and get a cited answer."""
    # Build web_search_location dict if city or country provided
    web_search_location = None
    if web_search_city or web_search_country:
        web_search_location = {}
        if web_search_city:
            web_search_location["city"] = web_search_city
        if web_search_country:
            web_search_location["country"] = web_search_country

    options: AgentOptions = {
        "model": model,
        "num_results": num_results,
        "max_chars_per_doc": max_chars_per_doc,
        "max_turns": max_turns,
        "enable_web_search": enable_web_search,
        "web_search_location": web_search_location,
        "web_allowed_domains": None
        if any_domain
        else [*DEFAULT_WEB_ALLOWED_DOMAINS, *(allow_domain or [])],
    }
    if data is not None:
        rag = ClimatePolicyAgent.from_json(data, **options)
    else:
        try:
            rag = ClimatePolicyAgent.from_chroma(chroma_dir, **options)
        except FileNotFoundError as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(code=1) from error
    console = Console(theme=ANSWER_THEME)
    if json_output:
        console.print_json(rag.answer_structured(question).model_dump_json())
        return
    result = rag.answer(question)
    print_answer(console, question, result)


if __name__ == "__main__":
    app()
