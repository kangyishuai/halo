"""Halo NativeToolUseEnvironment adapter for the tool-table task.

Importing this module registers ``tool_tables``. The tools read the per-episode store built from the row's hidden
session, so the model sees only the active tables and never a file or a process. The grade is 75% exact final
answer and 25% structured tool sequence.
"""

from __future__ import annotations

import json
from typing import Any

from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY, CONTEXT_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolArgumentError, ToolParameter

from .generator import tool_schemas
from .grading import episode_objective
from .mock_tools import ToolStore, render_observation
from .tables import tables_for_split


class ToolTableEnvironment(NativeToolUseEnvironment):
    """Read-only table tools over the session's in-memory family; the answer and trace both count."""

    DEFAULT_MAX_TURNS = 6
    requires_answer = True

    def __init__(self, tool_registry: NativeToolRegistry | None = None, **kwargs):
        super().__init__(tool_registry=tool_registry or build_registry(), **kwargs)

    def _grade_episode(self, trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        ctx = context or trajectory.info.get(CONTEXT_KEY) or {}
        if not trajectory.info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0)
        expected = ctx.get(ANSWER_KEY)
        reference = ctx.get("reference")
        if expected is None or reference is None:
            return EpisodeGrade(0.0)
        final = self._final_answer(trajectory)
        objective = episode_objective(final, expected, trajectory.messages, reference)
        return EpisodeGrade(objective)


def _episode_store() -> ToolStore:
    trajectory = NativeToolUseEnvironment.active_trajectory()
    if trajectory is None:
        raise RuntimeError("a tool-table tool ran outside an episode binding")
    context = trajectory.info.get(CONTEXT_KEY) or {}
    session = context.get("session")
    if isinstance(session, str):
        session = json.loads(session)
    if not isinstance(session, dict):
        raise RuntimeError("the episode context carries no session object")
    split = session["split"]
    family = session["family"]
    tables = tables_for_split(split)[family]
    return ToolStore(tables, session["active_tables"])


def _call(name: str, arguments: dict[str, Any]) -> str:
    outcome = _episode_store().call(name, arguments)
    if not outcome.ok:
        assert outcome.issue is not None
        raise ToolArgumentError(outcome.issue.message)
    return render_observation(outcome)


def _list_active_tables() -> str:
    return _call("list_active_tables", {})


def _sum_values(table: str, value_column: str, key_column: str, key_value: str) -> str:
    return _call(
        "sum_values",
        {"table": table, "value_column": value_column, "key_column": key_column, "key_value": key_value},
    )


def _read_rows(table: str, key_column: str, key_value: str, limit: int, offset: int) -> str:
    return _call(
        "read_rows",
        {"table": table, "key_column": key_column, "key_value": key_value, "limit": limit, "offset": offset},
    )


def build_registry() -> NativeToolRegistry:
    """The same three declarations the SFT rows carry, bound to the episode's store."""
    declarations = {schema["function"]["name"]: schema["function"] for schema in tool_schemas()}
    registry = NativeToolRegistry()
    registry.register(
        NativeTool(
            name="list_active_tables",
            description=declarations["list_active_tables"]["description"],
            parameters=[],
            handler=_list_active_tables,
            input_schema=declarations["list_active_tables"]["parameters"],
        )
    )
    registry.register(
        NativeTool(
            name="sum_values",
            description=declarations["sum_values"]["description"],
            parameters=[
                ToolParameter("table", "string", "An active table name."),
                ToolParameter("value_column", "string", "Integer column to sum."),
                ToolParameter("key_column", "string", "Column to match the key against."),
                ToolParameter("key_value", "string", "Key to match; 1 to 48 characters."),
            ],
            handler=_sum_values,
            input_schema=declarations["sum_values"]["parameters"],
        )
    )
    registry.register(
        NativeTool(
            name="read_rows",
            description=declarations["read_rows"]["description"],
            parameters=[
                ToolParameter("table", "string", "An active table name."),
                ToolParameter("key_column", "string", "Column to match the key against."),
                ToolParameter("key_value", "string", "Key to match; 1 to 48 characters."),
                ToolParameter("limit", "integer", "Rows to return, 1 to 5."),
                ToolParameter("offset", "integer", "Rows to skip, 0 to 20."),
            ],
            handler=_read_rows,
            input_schema=declarations["read_rows"]["parameters"],
        )
    )
    return registry


register_environment("tool_tables", lambda env_config: ToolTableEnvironment(**env_config))
