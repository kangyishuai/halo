"""Read-only mock tools over an in-memory table store.

A request is exactly one JSON object with a ``tool`` name and an ``arguments`` object. The tools validate every
argument, look up only the active tables in the store they are given, and return a deterministic JSON envelope.
They open no file, import no network or process module, and never mutate the tables.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

MAX_REQUEST_CHARS = 8192
MAX_TABLE_NAME_CHARS = 64
MAX_COLUMN_NAME_CHARS = 64
MAX_KEY_VALUE_CHARS = 48
READ_ROW_LIMIT_MIN = 1
READ_ROW_LIMIT_MAX = 5
READ_ROW_OFFSET_MIN = 0
READ_ROW_OFFSET_MAX = 20
TOOL_NAMES = ("list_active_tables", "read_rows", "sum_values")


@dataclass(frozen=True)
class ToolIssue:
    code: str
    message: str


@dataclass(frozen=True)
class ToolOutcome:
    ok: bool
    value: Any = None
    issue: ToolIssue | None = None

    def to_payload(self) -> dict[str, Any]:
        """The JSON shape a request returns: ``value`` on success, ``error`` on refusal."""
        if self.ok:
            return {"ok": True, "value": self.value}
        assert self.issue is not None
        return {"ok": False, "error": {"code": self.issue.code, "message": self.issue.message}}


def _ok(value: Any) -> ToolOutcome:
    return ToolOutcome(True, value=value)


def _fail(code: str, message: str) -> ToolOutcome:
    return ToolOutcome(False, issue=ToolIssue(code, message))


@dataclass(frozen=True)
class _Table:
    name: str
    description: str
    columns: tuple[tuple[str, str], ...]
    rows: tuple[dict[str, Any], ...]

    def column_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.columns)


class ToolStore:
    """The tables one session may read plus the subset active for it.

    Construction copies the rows, so a caller that later changes its input cannot change an answer. ``active``
    names must exist in ``tables``; a typo is a harness error and raises, not a model-facing tool error.
    """

    def __init__(self, tables: Mapping[str, Mapping[str, Any]], active: Sequence[str]):
        self._tables: dict[str, _Table] = {}
        for name, table in tables.items():
            columns = tuple((column["name"], column["type"]) for column in table["columns"])
            rows = tuple(dict(row) for row in table["rows"])
            self._tables[name] = _Table(name, table.get("description", ""), columns, rows)
        active_set = set(active)
        self._active = tuple(name for name in self._tables if name in active_set)
        unknown = sorted(active_set - set(self._tables))
        if unknown:
            raise ValueError(f"active table(s) {unknown} are not in the store")

    @property
    def active_names(self) -> tuple[str, ...]:
        return self._active

    def call(self, name: str, arguments: Mapping[str, Any]) -> ToolOutcome:
        """Run one declared tool, or return a refusal for an unknown tool or bad arguments."""
        if not isinstance(name, str) or name not in TOOL_NAMES:
            return _fail("unknown_tool", f"{name!r} is not a tool; available tools: {', '.join(TOOL_NAMES)}")
        if not isinstance(arguments, Mapping):
            return _fail("invalid_arguments", f"{name}: arguments must be a JSON object")
        if any(not isinstance(key, str) for key in arguments):
            return _fail("invalid_arguments", f"{name}: every argument name must be a string")
        arguments = dict(arguments)
        if name == "list_active_tables":
            return self._list_active_tables(arguments)
        if name == "sum_values":
            return self._sum_values(arguments)
        if name == "read_rows":
            return self._read_rows(arguments)
        return _fail("unknown_tool", f"{name!r} is not a tool; available tools: {', '.join(TOOL_NAMES)}")

    def _list_active_tables(self, arguments: Mapping[str, Any]) -> ToolOutcome:
        problem = _check_arguments("list_active_tables", arguments, ())
        if problem is not None:
            return problem
        return _ok(
            {
                "active": [
                    {
                        "table": table.name,
                        "columns": [{"name": name, "type": kind} for name, kind in table.columns],
                    }
                    for table in self._active_tables()
                ]
            }
        )

    def _sum_values(self, arguments: Mapping[str, Any]) -> ToolOutcome:
        allowed = ("table", "value_column", "key_column", "key_value")
        problem = _check_arguments("sum_values", arguments, allowed)
        if problem is not None:
            return problem
        table, problem = self._active_table("sum_values", arguments.get("table"))
        if problem is not None:
            return problem
        value_column, problem = _column("sum_values", table, "value_column", arguments.get("value_column"))
        if problem is not None:
            return problem
        key_column, problem = _column("sum_values", table, "key_column", arguments.get("key_column"))
        if problem is not None:
            return problem
        key_value, problem = _key_value("sum_values", arguments.get("key_value"))
        if problem is not None:
            return problem
        rows = [row for row in table.rows if row.get(key_column) == key_value]
        if not rows:
            return _fail(
                "no_rows",
                f"sum_values: no rows in {table.name!r} where {key_column} = {key_value!r}",
            )
        try:
            total = sum(int(row[value_column]) for row in rows)
        except (KeyError, TypeError, ValueError):
            return _fail("invalid_data", f"sum_values: {table.name}.{value_column} does not hold integers")
        return _ok(total)

    def _read_rows(self, arguments: Mapping[str, Any]) -> ToolOutcome:
        allowed = ("table", "key_column", "key_value", "limit", "offset")
        problem = _check_arguments("read_rows", arguments, allowed)
        if problem is not None:
            return problem
        table, problem = self._active_table("read_rows", arguments.get("table"))
        if problem is not None:
            return problem
        key_column, problem = _column("read_rows", table, "key_column", arguments.get("key_column"))
        if problem is not None:
            return problem
        key_value, problem = _key_value("read_rows", arguments.get("key_value"))
        if problem is not None:
            return problem
        limit, problem = _integer("read_rows", "limit", arguments.get("limit"), READ_ROW_LIMIT_MIN, READ_ROW_LIMIT_MAX)
        if problem is not None:
            return problem
        offset, problem = _integer(
            "read_rows", "offset", arguments.get("offset"), READ_ROW_OFFSET_MIN, READ_ROW_OFFSET_MAX
        )
        if problem is not None:
            return problem
        rows = [dict(row) for row in table.rows if row.get(key_column) == key_value]
        return _ok(
            {
                "table": table.name,
                "total": len(rows),
                "offset": offset,
                "limit": limit,
                "rows": rows[offset : offset + limit],
            }
        )

    def _active_tables(self) -> tuple[_Table, ...]:
        return tuple(self._tables[name] for name in self._active)

    def _active_table(self, tool: str, name: Any) -> tuple[_Table | None, ToolOutcome | None]:
        if not isinstance(name, str) or not name:
            return None, _fail("wrong_type", f"{tool}: table must be a non-empty string")
        if len(name) > MAX_TABLE_NAME_CHARS:
            return None, _fail(
                "range",
                f"{tool}: table name must be at most {MAX_TABLE_NAME_CHARS} characters, got {len(name)}",
            )
        if name not in self._tables:
            return None, _fail(
                "unknown_table",
                f"{tool}: unknown table {name!r}; active tables are {', '.join(self._active)}",
            )
        if name not in self._active:
            return None, _fail(
                "inactive_table",
                f"{tool}: table {name!r} is not active in this session; active tables are {', '.join(self._active)}",
            )
        return self._tables[name], None


def _check_arguments(tool: str, arguments: Mapping[str, Any], allowed: Sequence[str]) -> ToolOutcome | None:
    unknown = sorted(set(arguments) - set(allowed))
    if unknown:
        listed = ", ".join(allowed) if allowed else "none"
        return _fail(
            "unknown_argument",
            f"{tool}: unknown argument {', '.join(repr(name) for name in unknown)}; its arguments are {listed}",
        )
    missing = [name for name in allowed if name not in arguments]
    if missing:
        return _fail(
            "missing_argument",
            f"{tool}: missing a required argument: {', '.join(repr(name) for name in missing)}",
        )
    return None


def _column(tool: str, table: _Table, argument: str, value: Any) -> tuple[str | None, ToolOutcome | None]:
    if not isinstance(value, str) or not value:
        return None, _fail("wrong_type", f"{tool}: {argument} must be a non-empty string")
    if len(value) > MAX_COLUMN_NAME_CHARS:
        return None, _fail(
            "range",
            f"{tool}: {argument} must be at most {MAX_COLUMN_NAME_CHARS} characters, got {len(value)}",
        )
    if value not in table.column_names():
        return None, _fail(
            "unknown_column",
            f"{tool}: unknown column {value!r} in table {table.name!r}; columns are {', '.join(table.column_names())}",
        )
    return value, None


def _key_value(tool: str, value: Any) -> tuple[str | None, ToolOutcome | None]:
    if not isinstance(value, str):
        return None, _fail("wrong_type", f"{tool}: key_value must be a string")
    if not 1 <= len(value) <= MAX_KEY_VALUE_CHARS:
        return None, _fail(
            "range",
            f"{tool}: key_value must be 1 to {MAX_KEY_VALUE_CHARS} characters, got {len(value)}",
        )
    if value != value.strip():
        return None, _fail("range", f"{tool}: key_value must not start or end with whitespace")
    return value, None


def _integer(
    tool: str, argument: str, value: Any, minimum: int, maximum: int
) -> tuple[int | None, ToolOutcome | None]:
    if isinstance(value, bool) or not isinstance(value, int):
        return None, _fail(
            "wrong_type",
            f"{tool}: {argument} must be an integer, got {type(value).__name__}",
        )
    if not minimum <= value <= maximum:
        return None, _fail(
            "range",
            f"{tool}: {argument} must be an integer between {minimum} and {maximum}, got {value}",
        )
    return value, None


def render_observation(outcome: ToolOutcome) -> str:
    """What the model reads for a call: the scalar/JSON value, or ``Error: <message>``."""
    if not outcome.ok:
        assert outcome.issue is not None
        return f"Error: {outcome.issue.message}"
    if isinstance(outcome.value, str):
        return outcome.value
    if isinstance(outcome.value, int):
        return str(outcome.value)
    return json.dumps(outcome.value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def handle_request(raw: str, store: ToolStore) -> str:
    """Parse one strict JSON request against ``store`` and return one JSON envelope.

    The request must be an object with exactly ``tool`` and ``arguments``. ``arguments`` must be an object. A
    request over ``MAX_REQUEST_CHARS`` is refused before parsing.
    """
    if not isinstance(raw, str):
        return _dump(_fail("invalid_json", "request must be a JSON string"))
    if len(raw) > MAX_REQUEST_CHARS:
        return _dump(_fail("range", f"request must be at most {MAX_REQUEST_CHARS} characters, got {len(raw)}"))
    try:
        request = json.loads(raw)
    except (ValueError, RecursionError) as error:
        return _dump(_fail("invalid_json", f"request is not valid JSON: {error}"))
    if not isinstance(request, dict):
        return _dump(_fail("invalid_request", "request must be a JSON object"))
    extra = sorted(set(request) - {"tool", "arguments"})
    if extra:
        return _dump(_fail("invalid_request", f"request has unknown key(s): {', '.join(extra)}"))
    if "tool" not in request or "arguments" not in request:
        return _dump(_fail("invalid_request", "request needs exactly 'tool' and 'arguments'"))
    if not isinstance(request["tool"], str):
        return _dump(_fail("invalid_request", "request.tool must be a string"))
    if not isinstance(request["arguments"], dict):
        return _dump(_fail("invalid_request", "request.arguments must be a JSON object"))
    return _dump(store.call(request["tool"], request["arguments"]))


def _dump(outcome: ToolOutcome) -> str:
    return json.dumps(outcome.to_payload(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
