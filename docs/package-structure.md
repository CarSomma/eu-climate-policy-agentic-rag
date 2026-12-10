# Package Structure

The implementation is split by concern:

- `collection/`: document discovery, fetching, cleaning, and pipeline CLI
- `qa/`: RAG question-answering code
- `core/`: shared agent loop, provider-neutral tool framework, validation
  models, typed dictionaries, and logging utilities

Important modules:

- `collection/discovery/`: scrapes and selects source document candidates
- `collection/fetching/`: uses Playwright, MarkItDown, and OpenAI tool calls to fetch and save documents
- `collection/cleaning/`: cleans Markdown, curates records, and provides the ingestion CLI
- `collection/pipeline.py`: command-line pipeline that wires discovery, title preselection, fetch, and save
- `collection/fetch_pipeline_steps.py`: helper functions for running pipeline fetch steps and status checks
- `collection/content_hashing.py`: Markdown normalization and duplicate-detection hashes
- `collection/document_quality.py`: quality checks for fetched and cleaned document content
- `collection/document_urls.py`: URL normalization, document detection, and filename helpers
- `collection/fetching/fetch_tools.py` and `collection/cleaning/cleaning_tools.py`: collection-specific native function-tool builders
- `qa/rag.py`: agentic RAG orchestration with an LLM-driven tool loop and `RagAnswerModel` responses (`ClimatePolicyAgent`); re-exports the names below so older imports keep working
- `qa/prompts.py`: the agent's system prompts, with and without web search
- `qa/web_search.py`: the official-domain allowlist and the builder for the built-in `web_search` tool schema
- `qa/citations.py`: removal of the model's private-use web citation tokens from answers
- `qa/rendering.py`: Rich terminal rendering of an answer and its sources
- `qa/cli.py`: the `eu-climate-ask` CLI
- `qa/tools.py`: class-based RAG tools, including the `search_documents` tool and prompt context formatting
- `qa/retrieval.py`: the `Retriever` protocol the search tool depends on, and its ChromaDB implementation (`ChromaRetriever`)
- `qa/vector_store.py`: the ChromaDB vector store (chunk text, metadata and all-MiniLM-L6-v2 embeddings in one collection, cosine distance) and the `eu-climate-index` CLI
- `core/agent.py`: reusable base agent that connects OpenAI Responses calls to the shared tool loop
- `core/llm_client.py`: the `LLMClient` protocol agents depend on (anything with `responses.create`), so the OpenAI client can be replaced in tests or by another provider
- `core/agent_loop.py`: reusable OpenAI Responses function-calling loop
- `core/tools/`: provider-neutral tool framework, including function tools,
  built-ins, schema providers, registry, executor, results, errors, and
  middleware
- `core/tools/adapters/`: provider-specific adapters, currently OpenAI
  Responses schema export and result conversion
- `core/logging_utils.py`: provides colored project loggers for CLI progress output
- `core/models.py`: data models that validate links, configs, results, and cleaned records
- `core/types.py`: core typed dictionaries
