"""Tool-calling agent: an LLM plans, calls tools, and writes a summary.

The agent only chooses tools and arguments; the toolbox validates every
call, places every output, and asks the operator before processing full
measured datasets. Every call, its arguments and its result are written to
``transcript.json`` beside the summary, so each number in the summary can
be traced to a tool result.
"""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from photonic_engineering.orchestrator.llm import ChatClient, Message
from photonic_engineering.orchestrator.tools import Approver, Toolbox

logger = logging.getLogger(__name__)

# Tool results are cut to this many characters before the LLM sees them;
# the transcript keeps them whole.
MAX_RESULT_CHARS = 8000

SYSTEM_PROMPT = """\
You are the engineering assistant of a silicon-photonics characterisation
and design platform for microring resonators. You act only through the
tools provided; each returns JSON.

Rules:
- Start by inspecting what exists (list_datasets, list_specs, list_suites)
  before running anything, and run only what the goal needs.
- Provenance: synthetic datasets are model-generated, not measurements.
  UBC SiP-variability data was fabricated by IME A*STAR, never call it
  CORNERSTONE data. CORNERSTONE layouts and designs use the cspdk models
  and an assumed fabrication variation, not foundry measurements.
- Some tools need operator approval. If a call is not approved, do not
  retry it; continue with what you have and say what was not run.
- If a tool returns an error, correct the arguments once or explain it.

Finish with a concise engineering summary in Markdown, with no further tool
calls: what was run, the key results with units, what passed or failed
against the specification or targets, data provenance, and limitations.
Quote numbers only from tool results; never estimate or invent values.
"""


@dataclass(frozen=True)
class ToolCallRecord:
    """One executed tool call."""

    step: int
    tool: str
    arguments: Any
    result: dict[str, Any]
    seconds: float


@dataclass
class AgentRun:
    """The outcome of an agent run.

    ``stopped`` is ``"answered"`` when the model ended with a summary, or
    ``"max_steps"`` when the step budget ran out first (a final summary is
    then requested without tools).
    """

    goal: str
    model: str
    summary: str
    stopped: str
    calls: list[ToolCallRecord] = field(default_factory=list)


def run_agent(
    goal: str,
    client: ChatClient,
    toolbox: Toolbox,
    approve: Approver | None = None,
    max_steps: int = 12,
    on_call: Callable[[ToolCallRecord], None] | None = None,
) -> AgentRun:
    """Lets the model work towards ``goal`` with the toolbox's tools.

    Args:
        goal: The operator's request in natural language.
        client: Chat model with tool calling.
        toolbox: Tools and the workspace they write to.
        approve: Asked before tools that need approval; ``None`` denies.
        max_steps: Model turns that may call tools.
        on_call: Notified after each tool call (progress display).

    Returns:
        The summary and every tool call. Also written to
        ``<workspace>/transcript.json`` and ``summary.md``.

    Raises:
        LLMError: The endpoint failed.
    """
    messages: list[Message] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": goal},
    ]
    run = AgentRun(goal=goal, model=client.model, summary="", stopped="")
    tools = toolbox.schemas()
    for step in range(1, max_steps + 1):
        reply = client.complete(messages, tools)
        messages.append(_assistant(reply))
        tool_calls = reply.get("tool_calls") or []
        if not tool_calls:
            run.summary, run.stopped = reply.get("content") or "", "answered"
            break
        for call in tool_calls:
            function = call.get("function", {})
            name = function.get("name", "")
            arguments = function.get("arguments")
            start = time.perf_counter()
            result = toolbox.call(name, arguments, approve)
            record = ToolCallRecord(
                step, name, _parsed(arguments), result,
                round(time.perf_counter() - start, 2),
            )  # fmt: skip
            run.calls.append(record)
            if on_call is not None:
                on_call(record)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", ""),
                    "name": name,
                    "content": _truncated(json.dumps(result, default=str)),
                }
            )
    else:
        messages.append(
            {
                "role": "user",
                "content": "The tool budget is used up. Write the final "
                "summary now from the results above.",
            }
        )
        run.summary = client.complete(messages, []).get("content") or ""
        run.stopped = "max_steps"
    _save(run, toolbox.workspace)
    return run


def _assistant(reply: Message) -> Message:
    """The reply as a history message (servers differ in extra fields)."""
    message: Message = {"role": "assistant", "content": reply.get("content")}
    if reply.get("tool_calls"):
        message["tool_calls"] = reply["tool_calls"]
    return message


def _parsed(arguments: Any) -> Any:
    if isinstance(arguments, str):
        try:
            return json.loads(arguments)
        except json.JSONDecodeError:
            return arguments
    return arguments


def _truncated(text: str) -> str:
    if len(text) <= MAX_RESULT_CHARS:
        return text
    return text[:MAX_RESULT_CHARS] + " …[truncated; full result in transcript]"


def _save(run: AgentRun, workspace: Path) -> None:
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "transcript.json").write_text(
        json.dumps(asdict(run), indent=2, default=str) + "\n"
    )
    (workspace / "summary.md").write_text(run.summary + "\n")
    logger.info("Agent run saved to %s", workspace)
