"""Which source tools an analyse task starts with, and how its model gets the others.

A task that names its sources starts with those sources' tools, beside every
operation, render and area tool, which any task may need. The rest are listed
in the ``add_sources`` tool, which shows them from the next model call on. A
task that names none, or one that does not exist, has the whole bundle.

Every tool is registered with the agent throughout, so selection only decides
what the model is shown: a call to a tool it was not shown still runs. Shown
tools never leave or change place, and added ones go last.
"""
from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Iterable, Sequence
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.tools import BaseTool, StructuredTool

from tta_backend.harness.capabilities.registry import CapabilityRegistry, Group, UnknownCapability
from tta_backend.harness.handles.model import HandleRecord
from tta_backend.harness.specialists.bundles import get_bundle

ADD_SOURCES = "add_sources"
AREAS = "sources.areas"
# The one bundle large enough to narrow.
NARROWED_BUNDLE = "analyse"

# What a source brings with it. The two monitor networks cover different dates, which is known only once
# one is asked; the weather sources need the notes on choosing between them.
COMPANIONS: dict[str, tuple[str, ...]] = {
    "sources.airnow": ("sources.monitors",),
    "sources.monitors": ("sources.airnow",),
    "sources.airnow_weather": ("sources.weather",),
    "sources.hrrr": ("sources.weather",),
    "sources.merra2": ("sources.weather",),
    "sources.noaa_stations": ("sources.weather",),
}

NARROWED_NOTE = (
    f"You start with the tools of the sources this task named. {ADD_SOURCES} lists the others: when a step needs "
    f"one, or a note names a tool you do not have, call {ADD_SOURCES} first. Never report a source as unavailable "
    "because you have no tool for it yet."
)
DESCRIPTION = "Get the tools of more data sources; they are there from your next turn. Add only what the task needs."


def is_source(group: str) -> bool:
    return group.startswith("sources.") and group != AREAS


def selectable(registry: CapabilityRegistry) -> tuple[str, ...]:
    """The source groups a task can name."""
    return tuple(g.name for g in get_bundle(NARROWED_BUNDLE).groups(registry) if is_source(g.name))


def starting_sources(
    registry: CapabilityRegistry,
    bundle: str,
    named: Sequence[str],
    records: Iterable[HandleRecord] = (),
    used: Iterable[str] = (),
) -> frozenset[str] | None:
    """The source groups a task starts with; None when it has its whole bundle.

    Beside the ``named`` ones and their companions: the source that found
    each points handle given, as its readings are asked for with those ids,
    and the groups a resumed run already ``used``.
    """
    known = set(selectable(registry))
    if bundle != NARROWED_BUNDLE or not named or not set(named) <= known:
        return None
    chosen = set(named) | (set(used) & known)
    for record in records:
        if record.kind == "points" and record.operation is not None:
            try:
                chosen |= {registry.get(record.operation).group} & known
            except UnknownCapability:
                continue
    for name in tuple(chosen):
        chosen.update(COMPANIONS.get(name, ()))
    return frozenset(chosen & known)


class SourceSelection(AgentMiddleware[Any, Any, Any]):
    """Shows the model the tools of the sources in play; build one per task.

    It goes before the guard in the middleware list, so a re-prompt still
    offers the answer tool alone.
    """

    def __init__(self, tools: Sequence[tuple[Group, BaseTool]], start: frozenset[str]) -> None:
        super().__init__()
        self._groups = {group.name: group for group, _ in tools}
        self._start = start
        self._added: list[str] = []
        always = [tool for group, tool in tools if not is_source(group.name)]
        self._of = {
            name: [tool for group, tool in tools if group.name == name] for name in self._groups if is_source(name)
        }
        self._others = [name for name in sorted(self._of) if name not in start]
        self._first = [*always, *(tool for name in sorted(self._of) if name in start for tool in self._of[name])]
        if self._others:
            self._first.append(self._add_tool())

    @property
    def registered(self) -> list[BaseTool]:
        """Every tool, shown or not."""
        return [*self._first, *(tool for name in self._others for tool in self._of[name])]

    def shown(self) -> list[BaseTool]:
        return [*self._first, *(tool for name in self._added for tool in self._of[name])]

    def shown_groups(self) -> tuple[Group, ...]:
        """The groups the system prompt's usage notes cover; an added one's come with the call that adds it."""
        return tuple(self._groups[name] for name in sorted(self._groups) if not is_source(name) or name in self._start)

    def _add_tool(self) -> BaseTool:
        listed = "\n".join(f"- {name}: {self._groups[name].description}" for name in self._others)

        async def add(**params: Any) -> str:
            return self._add(params.get("sources"))

        return StructuredTool.from_function(
            coroutine=add,
            name=ADD_SOURCES,
            description=f"{DESCRIPTION}\n{listed}",
            args_schema={
                "type": "object",
                "properties": {"sources": {
                    "type": "array", "items": {"type": "string", "enum": self._others}, "minItems": 1,
                }},
                "required": ["sources"],
            },
        )

    def _add(self, wanted: Any) -> str:
        names = [wanted] if isinstance(wanted, str) else wanted
        if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
            return json.dumps({"status": "refused", "reason": f"sources is a list from: {', '.join(self._others)}."})
        notes: dict[str, str] = {}
        unknown: list[str] = []
        for name in dict.fromkeys(names):
            if name not in self._of:
                unknown.append(name)
            elif name in self._others and name not in self._added:
                self._added.append(name)
                notes[name] = self._groups[name].notes
        view: dict[str, Any] = {
            "status": "refused" if len(unknown) == len(set(names)) else "done",
            "tools": [tool.name for name in dict.fromkeys(names) for tool in self._of.get(name, ())],
        }
        if notes:
            view["notes"] = notes
        if unknown:
            view["reason"] = f"There is no such source here. The others are: {', '.join(self._others)}."
        return json.dumps(view, ensure_ascii=False, separators=(",", ":"))

    def wrap_model_call(
        self, request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        return handler(request.override(tools=list(self.shown())))

    async def awrap_model_call(
        self, request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        return await handler(request.override(tools=list(self.shown())))
