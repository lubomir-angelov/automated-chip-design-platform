"""Chat client for an OpenAI-compatible endpoint (vLLM, Ollama, llama.cpp).

The plan's local Qwen, or any existing endpoint, is configured by
environment variables; nothing about the endpoint is logged or stored
apart from the model name, since base URLs may be private.

- ``PHOTONIC_LLM_BASE_URL``: e.g. ``http://localhost:11434/v1`` (required)
- ``PHOTONIC_LLM_MODEL``: e.g. ``qwen2.5:14b-instruct`` (required)
- ``PHOTONIC_LLM_API_KEY``: bearer token, if the endpoint needs one
- ``PHOTONIC_LLM_TIMEOUT_S``: request timeout, default 300
"""

import json
import os
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

Message = dict[str, Any]


class ChatClient(Protocol):
    """Returns the assistant message for a conversation and tool list."""

    @property
    def model(self) -> str:
        """Model name, recorded in the transcript."""
        ...

    def complete(
        self, messages: Sequence[Message], tools: Sequence[Mapping[str, Any]]
    ) -> Message:
        """One chat completion; ``tools`` may be empty."""
        ...


class LLMError(RuntimeError):
    """The endpoint failed or answered with something unusable."""


@dataclass(frozen=True)
class OpenAICompatibleClient:
    """``POST {base_url}/chat/completions`` with tool calling."""

    base_url: str
    model: str
    api_key: str | None = field(default=None, repr=False)
    timeout_s: float = 300.0
    temperature: float = 0.0

    @classmethod
    def from_env(
        cls, environ: Mapping[str, str] = os.environ
    ) -> "OpenAICompatibleClient":
        """Builds a client from ``PHOTONIC_LLM_*`` variables.

        Raises:
            LLMError: A required variable is unset.
        """
        missing = [
            name
            for name in ("PHOTONIC_LLM_BASE_URL", "PHOTONIC_LLM_MODEL")
            if not environ.get(name)
        ]
        if missing:
            raise LLMError(
                f"Set {' and '.join(missing)} to an OpenAI-compatible "
                "endpoint (e.g. a local vLLM or Ollama serving Qwen)."
            )
        return cls(
            base_url=environ["PHOTONIC_LLM_BASE_URL"].rstrip("/"),
            model=environ["PHOTONIC_LLM_MODEL"],
            api_key=environ.get("PHOTONIC_LLM_API_KEY") or None,
            timeout_s=float(environ.get("PHOTONIC_LLM_TIMEOUT_S", "300")),
        )

    def complete(
        self, messages: Sequence[Message], tools: Sequence[Mapping[str, Any]]
    ) -> Message:
        """Sends the conversation; returns ``choices[0].message``.

        Raises:
            LLMError: HTTP or connection failure, or a malformed response.
                The message carries the HTTP status and the start of the
                body, never the URL or key.
        """
        body: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature,
        }
        if tools:
            body |= {"tools": list(tools), "tool_choice": "auto"}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self.timeout_s
            ) as response:
                payload = json.loads(response.read())
        except urllib.error.HTTPError as error:
            detail = error.read()[:300].decode(errors="replace")
            raise LLMError(
                f"LLM endpoint returned HTTP {error.code}: {detail}"
            ) from None
        except (urllib.error.URLError, TimeoutError) as error:
            reason = getattr(error, "reason", error)
            raise LLMError(f"LLM endpoint unreachable: {reason}") from None
        except json.JSONDecodeError:
            raise LLMError("LLM endpoint returned non-JSON.") from None
        try:
            message: Message = payload["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise LLMError("LLM response has no choices[0].message.") from None
        return message
