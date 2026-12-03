"""Agent Harness: цикл с лимитом шагов, реестр, права allow/ask/deny, хуки ПДн, скиллы и трасса JSONL."""
from .engine import AgentHarness, HarnessState, PendingApproval
from .hooks import HookReport, post_external_read_hook, redact_pii
from .permissions import PermissionPolicy, load_permissions
from .registry import ToolRegistry, ToolSchemaError, ToolSpec, UnknownToolError, build_default_registry
from .skills import SkillError, SkillManager
from .trace import TraceLogger, list_trace_files, load_trace

__all__ = [
    "AgentHarness",
    "HarnessState",
    "HookReport",
    "PendingApproval",
    "PermissionPolicy",
    "SkillError",
    "SkillManager",
    "ToolRegistry",
    "ToolSchemaError",
    "ToolSpec",
    "TraceLogger",
    "UnknownToolError",
    "build_default_registry",
    "list_trace_files",
    "load_permissions",
    "load_trace",
    "post_external_read_hook",
    "redact_pii",
]
