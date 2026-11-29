"""Provider-agnostic chat client for the reasoning engine.

Works with any OpenAI-compatible ``/chat/completions`` endpoint (OpenAI, Groq,
Together, DeepSeek, OpenRouter, LM Studio, Ollama's compatibility layer, vLLM …),
configured entirely through environment variables so nothing secret is committed:

===========================  ==========================================
``LLM_BASE_URL``             e.g. ``https://api.groq.com/openai/v1``
``LLM_API_KEY``              bearer token (any value for local servers)
``LLM_MODEL``                e.g. ``llama-3.3-70b-versatile``
``LLM_TIMEOUT``               seconds per request (default 60)
``LLM_TEMPERATURE``          default 0.2 — clinical answers want low entropy
``LLM_MAX_TOKENS``           default 2000
``LLM_JSON_MODE``            ``1``/``0`` — request ``response_format=json_object``
``LLM_RETRIES``              transport retries (default 2)
``LLM_HEADERS``              extra headers, ``Key: Value`` pairs separated by ``;``
===========================  ==========================================

If no endpoint is configured — or every call fails — the caller falls back to the
offline heuristic engine, so the demo never breaks in front of the judges.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "LLMConfig",
    "LLMError",
    "LLMClient",
    "ChatMessage",
    "PERUN_CHAT_MODELS",
    "get_client",
]

#: Model names that indicate a local server which needs no API key.
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "0.0.0.0", "host.docker.internal")
PERUN_CHAT_MODELS = (
    "deepseek-v4.1-flash",
    "glm-5.3-flash",
    "gpt-oss-120b",
)

#: Provider defaults keyed by the environment variable carrying its token. Lets a
#: bare ``GROQ_API_KEY`` work without also spelling out the endpoint and model,
#: and — more importantly — keeps a Groq token from ever being paired with an
#: OpenAI model name. Order matters: the first variable found wins.
_PROVIDER_DEFAULTS: Sequence[Tuple[Tuple[str, ...], str, str]] = (
    (("LLM_API_KEY",), "", ""),
    # PERUN (TU Košice hackathon supercomputer) is OpenAI-compatible.
    (
        ("PERUN_API_KEY",),
        "https://api.telit-hackathon2026.com/v1",
        "deepseek-v4.1-flash",
    ),
    (("OPENAI_API_KEY",), "https://api.openai.com/v1", "gpt-4o-mini"),
    (("GROQ_API_KEY",), "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    (
        ("TOGETHER_API_KEY",),
        "https://api.together.xyz/v1",
        "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    ),
    (("DEEPSEEK_API_KEY",), "https://api.deepseek.com/v1", "deepseek-chat"),
    (
        ("OPENROUTER_API_KEY",),
        "https://openrouter.ai/api/v1",
        "openai/gpt-4o-mini",
    ),
)


class LLMError(RuntimeError):
    """Raised when the model endpoint is unreachable or returns garbage."""


@dataclass
class ChatMessage:
    role: str
    content: str

    def to_dict(self) -> Dict[str, str]:
        return {"role": self.role, "content": self.content}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(float(os.environ.get(name, "") or default))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on", "y"}


#: Error text a provider returns when it does not implement ``response_format``.
#: Matched case-insensitively against the HTTP error body so the client can
#: transparently retry without the parameter instead of failing the run.
_JSON_MODE_REJECTED = (
    "response_format",
    "json_object",
    "json mode",
    "unsupported parameter",
    "unknown parameter",
    "unrecognized request argument",
    "not supported",
    "does not support",
)


def _rejects_json_mode(error_text: str) -> bool:
    """True when an error looks like ``response_format`` being unsupported."""
    lowered = (error_text or "").lower()
    return any(marker in lowered for marker in _JSON_MODE_REJECTED)


#: Variables this module cares about, used to decide what a ``.env`` may fill in.
_ENV_KEYS = (
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "LLM_MODEL",
    "LLM_TIMEOUT",
    "LLM_TEMPERATURE",
    "LLM_MAX_TOKENS",
    "LLM_JSON_MODE",
    "LLM_RETRIES",
    "LLM_HEADERS",
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "PERUN_API_KEY",
    "GROQ_API_KEY",
    "TOGETHER_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENROUTER_API_KEY",
)

_DOTENV_LOADED = False


def load_dotenv(path: Optional[Path] = None) -> Dict[str, str]:
    """Read a ``.env`` file into ``os.environ``, without overriding real values.

    Keeping the credentials in an untracked ``.env`` (already in ``.gitignore``)
    is safer than exporting them in a shell, and it survives a new terminal. A
    real environment variable always wins, so CI and the shell keep control.
    Returns only the keys that were actually applied.
    """
    global _DOTENV_LOADED
    if path is None:
        path = Path(__file__).resolve().parents[1] / ".env"
    elif isinstance(path, str):
        path = Path(path)
    applied: Dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        _DOTENV_LOADED = True
        return applied

    for raw_line in text.splitlines():
        # A leading space is tolerated: copy-pasted snippets often keep it, and a
        # silently ignored credential line is a painful way to lose an hour.
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("export "):
            line = line[7:].strip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not key or key not in _ENV_KEYS:
            continue
        value = value.strip()
        # Allow an inline comment after the value ("LLM_TIMEOUT=60  # seconds"),
        # but never when the value is quoted, where '#' is part of the secret.
        if value[:1] in {'"', "'"}:
            quote = value[0]
            end = value.find(quote, 1)
            if end > 0:
                value = value[1:end]
        elif "#" in value:
            value = value.split("#", 1)[0].strip()
        if os.environ.get(key, "").strip():
            continue  # A real environment variable takes precedence.
        os.environ[key] = value
        applied[key] = value

    _DOTENV_LOADED = True
    return applied


def ensure_dotenv() -> None:
    """Load ``.env`` once per process (a no-op on later calls)."""
    if not _DOTENV_LOADED:
        load_dotenv()


@dataclass
class LLMConfig:
    """Resolved endpoint configuration."""

    base_url: str = ""
    api_key: str = ""
    model: str = ""
    timeout: float = 60.0
    temperature: float = 0.2
    max_tokens: int = 2000
    json_mode: bool = False
    retries: int = 2
    extra_headers: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_env(cls, environ: Optional[Mapping[str, str]] = None) -> "LLMConfig":
        if environ is None:
            ensure_dotenv()
        env = environ if environ is not None else os.environ
        base_url = (env.get("LLM_BASE_URL") or env.get("OPENAI_BASE_URL") or "").strip()
        api_key = (
            env.get("LLM_API_KEY")
            or env.get("PERUN_API_KEY")
            or env.get("OPENAI_API_KEY")
            or env.get("GROQ_API_KEY")
            or env.get("TOGETHER_API_KEY")
            or env.get("DEEPSEEK_API_KEY")
            or env.get("OPENROUTER_API_KEY")
            or ""
        ).strip()
        model = (env.get("LLM_MODEL") or env.get("OPENAI_MODEL") or "").strip()

        # Derive the endpoint and a sensible model from whichever provider token
        # was supplied, so a lone OPENAI_API_KEY / GROQ_API_KEY is enough.
        if api_key and (not base_url or not model):
            for names, provider_url, provider_model in _PROVIDER_DEFAULTS:
                if not provider_url:
                    continue  # LLM_API_KEY is generic: the URL must be explicit.
                if any((env.get(name) or "").strip() for name in names):
                    base_url = base_url or provider_url
                    model = model or provider_model
                    break
        if not base_url and model:
            base_url = "https://api.openai.com/v1"

        headers: Dict[str, str] = {}
        raw_headers = (env.get("LLM_HEADERS") or "").strip()
        for chunk in raw_headers.split(";"):
            if ":" in chunk:
                key, _, value = chunk.partition(":")
                if key.strip():
                    headers[key.strip()] = value.strip()

        return cls(
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            model=model,
            timeout=_env_float("LLM_TIMEOUT", 60.0),
            temperature=_env_float("LLM_TEMPERATURE", 0.2),
            max_tokens=_env_int("LLM_MAX_TOKENS", 2000),
            json_mode=_env_bool("LLM_JSON_MODE", False),
            retries=_env_int("LLM_RETRIES", 2),
            extra_headers=headers,
        )

    @property
    def is_configured(self) -> bool:
        if not self.base_url or not self.model:
            return False
        if self.api_key:
            return True
        # Local servers accept any (or no) token.
        return any(host in self.base_url for host in _LOCAL_HOSTS)

    def endpoint(self) -> str:
        base = self.base_url
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def describe(self) -> str:
        if not self.is_configured:
            return "offline (no LLM endpoint configured)"
        return f"{self.model} @ {self.base_url}"

    def safe_dict(self) -> Dict[str, Any]:
        """Config snapshot without the credential — safe to log or return to the UI."""
        return {
            "base_url": self.base_url,
            "model": self.model,
            "timeout": self.timeout,
            "temperature": self.temperature,
            "json_mode": self.json_mode,
            "api_key_set": bool(self.api_key),
        }


class LLMClient:
    """Minimal OpenAI-compatible chat client with retries and useful errors."""

    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        self.config = config or LLMConfig.from_env()
        self._session: Any = None
        self.calls: int = 0
        self.last_error: str = ""

    # -- public api ------------------------------------------------------- #
    @property
    def available(self) -> bool:
        return self.config.is_configured

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: Optional[bool] = None,
    ) -> str:
        """Send one system+user turn and return the assistant text."""
        messages: List[ChatMessage] = [
            ChatMessage("system", system),
            ChatMessage("user", user),
        ]
        return self.chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )

    def chat(
        self,
        messages: Sequence[ChatMessage | Mapping[str, str]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: Optional[bool] = None,
    ) -> str:
        if not self.available:
            raise LLMError(
                "no LLM endpoint configured (set LLM_BASE_URL and LLM_MODEL, "
                "plus LLM_API_KEY for remote providers)"
            )

        payload: Dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                message.to_dict() if isinstance(message, ChatMessage) else dict(message)
                for message in messages
            ],
            "temperature": (
                self.config.temperature if temperature is None else temperature
            ),
            "max_tokens": self.config.max_tokens if max_tokens is None else max_tokens,
        }
        want_json = self.config.json_mode if json_mode is None else json_mode
        if want_json:
            payload["response_format"] = {"type": "json_object"}

        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            **self.config.extra_headers,
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        attempts = max(1, self.config.retries + 1)
        last_exc: Optional[Exception] = None
        json_mode_disabled = False
        for attempt in range(1, attempts + 1):
            try:
                self.calls += 1
                raw = self._post(self.config.endpoint(), headers, body)
                return self._extract_text(raw)
            except LLMError as exc:
                # A provider that rejects response_format should still be usable;
                # drop it and retry once before giving up on the endpoint.
                if (
                    want_json
                    and not json_mode_disabled
                    and _rejects_json_mode(str(exc))
                ):
                    json_mode_disabled = True
                    payload.pop("response_format", None)
                    body = json.dumps(payload).encode("utf-8")
                    self.last_error = "response_format unsupported; retrying without it"
                    continue
                raise
            except Exception as exc:  # noqa: BLE001 - transport errors are open-ended
                last_exc = exc
                self.last_error = f"{type(exc).__name__}: {exc}"
                if attempt < attempts:
                    time.sleep(min(2.0 * attempt, 6.0))

        raise LLMError(
            f"LLM request failed after {attempts} attempt(s): {self.last_error}"
        ) from last_exc

    def check(self) -> Dict[str, Any]:
        """Cheap connectivity probe used by the CLI ``--check-llm`` flag."""
        if not self.available:
            return {"ok": False, "reason": "not configured", "config": self.config.safe_dict()}
        try:
            text = self.complete(
                "You are a health check. Reply with the single word OK.",
                "Reply with OK.",
                max_tokens=8,
            )
            reply = text.strip()
            reply_matches_expected = reply.casefold().strip(".! \r\n") == "ok"
            report = {
                "ok": True,
                "reply": reply[:40],
                "reply_matches_expected": reply_matches_expected,
                "config": self.config.safe_dict(),
            }
            if not reply_matches_expected:
                report["warning"] = (
                    "endpoint responded, but the model did not follow the one-word "
                    "health-check prompt"
                )
            return report
        except LLMError as exc:
            return {"ok": False, "reason": str(exc), "config": self.config.safe_dict()}

    # -- transport -------------------------------------------------------- #
    def _post(self, url: str, headers: Mapping[str, str], body: bytes) -> Any:
        try:
            import requests
        except ImportError as exc:  # pragma: no cover - requests ships with the project
            raise LLMError(
                "the 'requests' package is required for LLM mode: pip install requests"
            ) from exc

        response = requests.post(
            url,
            headers=dict(headers),
            data=body,
            timeout=self.config.timeout,
        )
        if response.status_code >= 400:
            detail = response.text[:600] if response.text else "(empty body)"
            raise LLMError(f"HTTP {response.status_code} from {url}: {detail}")
        try:
            return response.json()
        except ValueError as exc:
            raise LLMError(f"endpoint returned non-JSON: {response.text[:400]}") from exc

    @staticmethod
    def _extract_text(raw: Any) -> str:
        if isinstance(raw, str):
            return raw
        if not isinstance(raw, Mapping):
            raise LLMError(f"unexpected response type: {type(raw).__name__}")

        choices = raw.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, Mapping):
                message = first.get("message")
                if isinstance(message, Mapping):
                    content = message.get("content")
                    if isinstance(content, str) and content.strip():
                        return content
                    if isinstance(content, list):
                        # Some providers return content parts.
                        parts = [
                            part.get("text", "")
                            for part in content
                            if isinstance(part, Mapping)
                        ]
                        joined = "".join(parts).strip()
                        if joined:
                            return joined
                    # Reasoning models may spend the whole budget thinking and
                    # leave `content` empty, putting the text in a sibling field.
                    # Returning it beats discarding an otherwise valid answer.
                    for key in ("reasoning_content", "reasoning"):
                        reasoning = message.get(key)
                        if isinstance(reasoning, str) and reasoning.strip():
                            return reasoning
                text = first.get("text")
                if isinstance(text, str) and text.strip():
                    return text
            if isinstance(first, str) and first.strip():
                return first

        for key in ("content", "output", "response", "text"):
            value = raw.get(key)
            if isinstance(value, str) and value.strip():
                return value

        error = raw.get("error")
        if error:
            raise LLMError(f"provider error: {error}")
        raise LLMError(f"response contains no assistant message: {str(raw)[:300]}")


_SHARED_CLIENT: Optional[LLMClient] = None


def get_client(config: Optional[LLMConfig] = None, *, fresh: bool = False) -> LLMClient:
    """Return a process-wide client (or a new one when ``fresh``)."""
    global _SHARED_CLIENT
    if config is not None or fresh or _SHARED_CLIENT is None:
        _SHARED_CLIENT = LLMClient(config)
    return _SHARED_CLIENT
