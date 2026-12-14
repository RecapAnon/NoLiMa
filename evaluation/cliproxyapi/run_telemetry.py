"""Crash-tolerant, PII-safe telemetry for long NoLiMa benchmark runs."""

from __future__ import annotations

import getpass
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

from .benchmark_common import atomic_write_json, is_secret_key, open_regular, read_regular

ABSOLUTE_PATH_RE = re.compile(
    r"(?<![\w:])/(?:[^/\s\"']+/)*[^/\s\"']+"
)
URL_RE = re.compile(r"https?://[^\s\"']+")
MAX_LOG_STRING = 4096


# Structured telemetry keys that hold benchmark identifiers or states rather than freeform text;
# secrets, URLs and paths are still stripped, but local username substring redaction is skipped
# so usernames such as "sol", "run", or "claude" never corrupt machine-parsed status fields.
STRUCTURED_FIELDS = frozenset({
    "run_id", "model", "provider", "profile", "state", "event",
    "current_suite", "current_result", "selected_jobs", "suite", "result_id",
    "error_type", "failure_stage", "category",
})


def _private_values() -> tuple[str, ...]:
    sensitive_names = ("TOKEN", "SECRET", "AUTH", "PASSWORD", "CREDENTIAL", "COOKIE")
    values = {
        value
        for name, value in os.environ.items()
        if value
        and len(value) >= 8
        and (any(word in name.upper() for word in sensitive_names)
             or any(part.endswith("KEY") for part in name.upper().split("_")))
    }
    return tuple(sorted(values, key=len, reverse=True))


def _private_tokens() -> tuple[str, ...]:
    candidates = set()
    for getter in (getpass.getuser, lambda: Path.home().name):
        try:
            candidate = getter()
        except (OSError, KeyError, RuntimeError):
            continue
        if isinstance(candidate, str) and len(candidate) >= 3:
            candidates.add(candidate)
    return tuple(sorted(candidates, key=len, reverse=True))


PRIVATE_TOKENS = _private_tokens()
PRIVATE_TOKENS_RE = (
    re.compile("|".join(re.escape(token) for token in PRIVATE_TOKENS), re.IGNORECASE)
    if PRIVATE_TOKENS
    else None
)


def sanitize_string(
    value: str,
    *,
    secrets: tuple[str, ...] | None = None,
    redact_user: bool = True,
) -> str:
    """Remove secrets, local paths, URLs, and (for freeform text) the local account name."""
    # Secrets go first, because a key can hold "/" and the path pattern would then leave its
    # start in place. They are read on each call: the doctor exports the client settings
    # after this module is imported.
    sanitized = value
    for secret in _private_values() if secrets is None else secrets:
        sanitized = sanitized.replace(secret, "<redacted-secret>")
    sanitized = URL_RE.sub("<redacted-url>", sanitized)
    sanitized = ABSOLUTE_PATH_RE.sub("<redacted-path>", sanitized)
    if redact_user and PRIVATE_TOKENS_RE is not None:
        sanitized = PRIVATE_TOKENS_RE.sub("<redacted-user>", sanitized)
    if sanitized.startswith("/"):
        sanitized = "<redacted-path>"
    return sanitized[:MAX_LOG_STRING]


def sanitize_value(
    value: Any,
    *,
    key: str = "",
    _secrets: tuple[str, ...] | None = None,
    _redact_user: bool = True,
) -> Any:
    """Return a JSON-safe telemetry value with secrets and private paths removed."""
    lowered = key.lower()
    if is_secret_key(key) or lowered == "token" or lowered.endswith("_token"):
        return "<redacted>"
    if isinstance(value, float) and not math.isfinite(value):
        # json.dumps would write NaN or Infinity, which is not JSON.
        return None
    if value is None or isinstance(value, (bool, int, float)):
        return value
    secrets = _private_values() if _secrets is None else _secrets
    redact_user = _redact_user and key not in STRUCTURED_FIELDS
    if isinstance(value, (str, Path)):
        return sanitize_string(str(value), secrets=secrets, redact_user=redact_user)
    if isinstance(value, dict):
        return {
            str(child_key): sanitize_value(
                child_value, key=str(child_key), _secrets=secrets, _redact_user=redact_user
            )
            for child_key, child_value in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [sanitize_value(item, _secrets=secrets, _redact_user=redact_user) for item in value]
    return sanitize_string(repr(value), secrets=secrets, redact_user=redact_user)


def failure_fields(error: BaseException) -> dict[str, Any]:
    """Describe a failure for the status and event log by its class and any HTTP status.

    Its message stays out: a provider's error, or an error raised while reading a value from
    a reply, can quote the request. The message still reaches the console.
    """
    fields: dict[str, Any] = {"error_type": type(error).__name__}
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    if type(status) is int:
        fields["status_code"] = status
    return fields


class RunTelemetry:
    """Maintain one atomic status snapshot and one append-only event stream."""

    def __init__(
        self,
        *,
        status_file: str | Path | None,
        event_log_file: str | Path | None,
        run_id: str | None,
        model: str,
        provider: str,
        profile: str | None = None,
    ) -> None:
        self.status_path = Path(status_file) if status_file else None
        self.event_path = Path(event_log_file) if event_log_file else None
        self.base = {
            "schema_version": 2,
            "run_id": sanitize_string(run_id or "standalone", redact_user=False),
            "model": sanitize_string(model, redact_user=False),
            "provider": sanitize_string(provider, redact_user=False),
            "profile": sanitize_string(profile, redact_user=False) if profile else None,
        }
        self.state: dict[str, Any] = self._read_persisted()

    def _read_persisted(self) -> dict[str, Any]:
        if not self.status_path:
            return {}
        try:
            existing = json.loads(read_regular(self.status_path))
        except (FileNotFoundError, ValueError, RecursionError):
            return {}
        if (
            isinstance(existing, dict)
            and existing.get("run_id") == self.base["run_id"]
            and existing.get("model") == self.base["model"]
        ):
            return existing
        return {}

    @classmethod
    def from_config(
        cls,
        config: dict,
        *,
        model: str,
        provider: str,
    ) -> RunTelemetry | None:
        status_file = config.get("status_file")
        event_log_file = config.get("event_log_file")
        if not status_file and not event_log_file:
            return None
        return cls(
            status_file=status_file,
            event_log_file=event_log_file,
            run_id=config.get("run_id"),
            model=config.get("benchmark_model_id", model),
            provider=provider,
            profile=config.get("protocol"),
        )

    def update(self, state: str | None = None, **fields: Any) -> dict:
        persisted = self._read_persisted()
        payload = {
            **self.state,
            **persisted,
            **self.base,
            **sanitize_value(fields),
            "updated_unix": time.time(),
        }
        # The connector, worker and parent report the same failure in succession.
        # Keep the first specific diagnosis when the parent sees only an exit code.
        previous = persisted if state == "failed" else {}
        if previous.get("state") in ("quota_wait_exceeded", "service_wait_exceeded", "failed"):
            state = previous["state"]
            if previous.get("error_type"):
                payload["error_type"] = previous["error_type"]
        if state is not None:
            payload["state"] = sanitize_string(state, redact_user=False)
        self.state = payload
        if self.status_path:
            # Status files stay private: the directory is 0700 and mkstemp makes the file 0600.
            self.status_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            atomic_write_json(self.status_path, payload)
        return payload

    def event(self, event: str, **fields: Any) -> None:
        if not self.event_path:
            return
        self.event_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        payload = {
            **self.base,
            "event": sanitize_string(event, redact_user=False),
            "timestamp_unix": time.time(),
            **sanitize_value(fields),
        }
        encoded = (
            json.dumps(
                payload,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
        with open_regular(self.event_path, "ab") as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(encoded)
