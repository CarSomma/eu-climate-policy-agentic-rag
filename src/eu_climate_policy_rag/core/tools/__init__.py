"""Provider-neutral tool framework primitives."""

from eu_climate_policy_rag.core.tools.builtin import BuiltinTool
from eu_climate_policy_rag.core.tools.context import ToolContext
from eu_climate_policy_rag.core.tools.executor import ToolExecutor
from eu_climate_policy_rag.core.tools.function import FunctionTool, ToolExecutionConfig
from eu_climate_policy_rag.core.tools.middleware import (
    ToolMetricsMiddleware,
    ToolMiddleware,
)
from eu_climate_policy_rag.core.tools.providers import (
    PydanticSchemaProvider,
    RawJsonSchemaProvider,
    SchemaProvider,
)
from eu_climate_policy_rag.core.tools.registry import ToolRegistry
from eu_climate_policy_rag.core.tools.result import ToolResult

__all__ = [
    "BuiltinTool",
    "FunctionTool",
    "PydanticSchemaProvider",
    "RawJsonSchemaProvider",
    "SchemaProvider",
    "ToolContext",
    "ToolExecutionConfig",
    "ToolExecutor",
    "ToolMetricsMiddleware",
    "ToolMiddleware",
    "ToolRegistry",
    "ToolResult",
]
