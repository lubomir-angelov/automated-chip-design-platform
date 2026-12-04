import json
import threading
from collections.abc import Iterator, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from photonic_engineering.orchestrator.agent import run_agent
from photonic_engineering.orchestrator.llm import (
    LLMError,
    Message,
    OpenAICompatibleClient,
)
from photonic_engineering.orchestrator.tools import TOOLS, Toolbox


class ScriptedClient:
    """Replays assistant messages and records what it was sent."""

    model = "scripted"

    def __init__(self, replies: list[Message]) -> None:
        self.replies = replies
        self.requests: list[tuple[list[Message], int]] = []

    def complete(
        self, messages: Sequence[Message], tools: Sequence[Mapping[str, Any]]
    ) -> Message:
        """Records the request and returns the next scripted reply."""
        self.requests.append((list(messages), len(tools)))
        return self.replies.pop(0)


def _call(name: str, arguments: object, call_id: str = "c1") -> Message:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


@pytest.fixture
def toolbox(tmp_path: Path) -> Toolbox:
    return Toolbox(tmp_path / "ws", tmp_path / "registry")


def test_every_tool_has_an_object_schema_and_a_handler(
    toolbox: Toolbox,
) -> None:
    schemas = toolbox.schemas()
    assert [s["function"]["name"] for s in schemas] == [t.name for t in TOOLS]
    for schema in schemas:
        assert schema["function"]["parameters"]["type"] == "object"
        assert hasattr(toolbox, f"_{schema['function']['name']}")


@pytest.mark.parametrize(
    ("name", "arguments", "message"),
    [
        ("nope", "{}", "Unknown tool"),
        ("layout_ring", '{"radius_um": -1, "gap_um": 0.2}', "greater than 0"),
        ("layout_ring", '{"radius_um": 10, "gap_um": 0.2, "x": 1}', "Extra"),
        ("list_specs", "{not json", "Expecting property name"),
        (
            "design_ring",
            '{"spec": "../../etc/passwd"}',
            "No '../../etc/passwd'",
        ),
        ("ingest_ubc", '{"archive": "chip10"}', "did not approve"),
    ],
)
def test_rejected_calls_return_errors_instead_of_raising(
    toolbox: Toolbox, name: str, arguments: str, message: str
) -> None:
    result = toolbox.call(name, arguments)
    assert message in result["error"]


def test_approval_is_asked_with_the_validated_arguments(
    toolbox: Toolbox,
) -> None:
    asked: list[tuple[str, Mapping[str, Any]]] = []

    def deny(name: str, arguments: Mapping[str, Any]) -> bool:
        asked.append((name, arguments))
        return False

    result = toolbox.call(
        "analyze_dataset", {"dataset": "d", "tile_mm": 2}, approve=deny
    )
    assert "did not approve" in result["error"]
    [(name, arguments)] = asked
    assert name == "analyze_dataset" and arguments["tile_mm"] == 2
    assert arguments["usable_band_db"] == 12.0  # defaults are shown too


def test_agent_runs_tools_and_records_a_traceable_transcript(
    toolbox: Toolbox,
) -> None:
    client = ScriptedClient(
        [
            _call("list_specs", {}),
            _call(
                "run_synthetic_demo",
                {"dies": 3, "devices_per_die": 2, "spec": "mrr_filter_example"},
            ),
            _call("analyze_dataset", {"dataset": "synthetic-demo-seed0"}),
            {"role": "assistant", "content": "## Summary\nAll synthetic."},
        ]
    )
    run = run_agent("Calibrate a synthetic demo", client, toolbox)

    assert run.stopped == "answered" and run.summary.startswith("## Summary")
    assert [c.tool for c in run.calls] == [
        "list_specs",
        "run_synthetic_demo",
        "analyze_dataset",
    ]
    demo = run.calls[1].result
    assert demo["status"] == "ok" and demo["metrics"]["n_devices"] == 6
    assert "did not approve" in run.calls[2].result["error"]
    # The model saw each result as a tool message answering its call.
    last_request, n_tools = client.requests[-1]
    assert n_tools == len(TOOLS)
    tool_messages = [m for m in last_request if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["c1"] * 3
    transcript = json.loads((toolbox.workspace / "transcript.json").read_text())
    assert transcript["model"] == "scripted"
    assert transcript["calls"][1]["arguments"]["dies"] == 3
    assert (toolbox.workspace / "summary.md").read_text().startswith("## Sum")


def test_agent_asks_for_a_summary_when_the_step_budget_ends(
    toolbox: Toolbox,
) -> None:
    client = ScriptedClient(
        [_call("list_specs", {}), {"role": "assistant", "content": "Done."}]
    )
    run = run_agent("x", client, toolbox, max_steps=1)
    assert run.stopped == "max_steps" and run.summary == "Done."
    final_request, n_tools = client.requests[-1]
    assert n_tools == 0 and "budget" in final_request[-1]["content"]


class _Endpoint(BaseHTTPRequestHandler):
    received: list[tuple[str, dict[str, str], dict[str, Any]]] = []
    status = 200

    def do_POST(self) -> None:  # noqa: N802 (http.server API)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Endpoint.received.append((self.path, dict(self.headers), body))
        payload = (
            {"choices": [{"message": {"role": "assistant", "content": "hi"}}]}
            if _Endpoint.status == 200
            else {"error": "model not found"}
        )
        data = json.dumps(payload).encode()
        self.send_response(_Endpoint.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def endpoint() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Endpoint)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _Endpoint.received, _Endpoint.status = [], 200
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


def test_client_speaks_the_openai_compatible_protocol(endpoint: str) -> None:
    client = OpenAICompatibleClient.from_env(
        {
            "PHOTONIC_LLM_BASE_URL": endpoint + "/",
            "PHOTONIC_LLM_MODEL": "qwen-test",
            "PHOTONIC_LLM_API_KEY": "secret-token",
        }
    )
    tools = [{"type": "function", "function": {"name": "f"}}]
    reply = client.complete([{"role": "user", "content": "q"}], tools)
    assert reply["content"] == "hi"
    [(path, headers, body)] = _Endpoint.received
    assert path == "/v1/chat/completions"
    assert headers["Authorization"] == "Bearer secret-token"
    assert body["model"] == "qwen-test" and body["tools"] == tools
    assert "secret-token" not in repr(client)


def test_client_errors_name_the_status_but_not_the_endpoint(
    endpoint: str,
) -> None:
    _Endpoint.status = 404
    client = OpenAICompatibleClient(endpoint, "m")
    with pytest.raises(LLMError, match="HTTP 404") as raised:
        client.complete([], [])
    assert "127.0.0.1" not in str(raised.value)


def test_client_configuration_requires_endpoint_and_model() -> None:
    with pytest.raises(LLMError, match="PHOTONIC_LLM_BASE_URL and PHOTONIC"):
        OpenAICompatibleClient.from_env({})
