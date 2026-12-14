"""Helpers shared by the benchmark runner, the CLIProxy evaluator and the packaging tools.

Standard library only, so every tool can import it cheaply.
"""

from __future__ import annotations

import functools
import glob
import hashlib
import json
import math
import os
import re
import stat
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

# The one benchmark protocol and transport; both name folders on disk.
PROFILE = "nolima_unbounded"
TRANSPORT = "cliproxy"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
SECRET_KEY_FRAGMENTS = (
    "api_key",
    "api-key",
    "authorization",
    "access_token",
    "refresh_token",
    "secret",
    "password",
    "cookie",
    "credential",
)
SUCCESS_FINISH_REASONS = {
    "stop",
    "completed",
    "end_turn",
    "length",
    "max_tokens",
    "max_output_tokens",
}
# A provider refusal is not an answer. A checkpoint lists the placements a provider refused
# under "skipped_placements" as {"placement_index", "status_code", "category", "route"}, and
# keeps them open; an answer obtained on a requested retry records the refusal as
# "provider_refusal": {"status_code", "category"}. CLIProxy returns a Claude refusal as
# HTTP 400 and providers return theirs as HTTP 200. The route is the one that sent the
# request, as for answers, so a checkpoint holding only refusals still resumes on its own.
REFUSAL_STATUS_CODES = (200, 400)
REFUSAL_CATEGORY = re.compile(r"[a-z][a-z0-9_-]{0,63}")
ROUTES = ("subscription", "api")
# Successful stops at the output cap; such an answer stands only for the cap it was cut at.
TRUNCATED_FINISH_REASONS = {"length", "max_tokens", "max_output_tokens"}
# Generation settings a checkpoint must share with the run that resumes it, because the
# result file records one value for all of its placements.
RESUME_CONFIG_KEYS = ("max_tokens", "thinking_budget")
# Result-file classifications that make a cell unusable until someone looks at it.
INVALID_KINDS = ("conflicting", "empty", "erroneous")
# NoLiMa's effective length is the longest length scoring at least this share of the base score.
EFFECTIVE_LENGTH_RATIO = 0.85
# The model settings a result records. Anything else, such as endpoints, credentials,
# local paths, retry settings or a provider's project and region, stays out of result files.
PUBLIC_CONFIG_KEYS = {
    "model",
    "api_provider",
    "provider_route",
    "max_tokens",
    "temperature",
    "top_p",
    "effort",
    "thinking_mode",
    "thinking_budget",
    "thinking_level",
    "tokenizer_type",
    "tokenizer_model",
    "token_count_scale_factor",
    "protocol",
    "client_proxy_release",
    "client_proxy_sha256",
    "client_cloak_default",
}
# Fields that name a result, hold its answers, or say which client and model answered,
# rather than what it measured.
RESULT_HASH_EXCLUDED_KEYS = {
    "eval_name",
    "results",
    "test_hash",
    "resolved_model",
    "client_version",
    "conversion",
    "skipped_placements",
}
# Recorded settings that differ between stored runs of one test: the proxy build, and the
# output limit with the manual thinking budget that follows it.
RESULT_HASH_EXCLUDED_CONFIG_KEYS = {
    "client_proxy_release",
    "client_proxy_sha256",
    "max_tokens",
    "thinking_budget",
}


def reaches(score: float, bar: float) -> bool:
    """Return whether a mean score is at least a bar, counting a tie that float rounding split.

    Two different means of 0/1 scores differ by far more than this tolerance.
    """
    return score >= bar or math.isclose(score, bar, rel_tol=1e-12)


def json_bytes(payload) -> bytes:
    try:
        return (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    except UnicodeEncodeError:
        # Half of a surrogate pair, which a reply can hold, is not UTF-8; JSON escapes carry it.
        return (json.dumps(payload, indent=2) + "\n").encode("ascii")


def atomic_write_bytes(path: Path, raw: bytes) -> None:
    """Replace path atomically so a reader never sees a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def remove_stale_temporaries(path: Path) -> None:
    """Remove what a write of path left behind when it was killed before its rename.

    Only for the sole writer of path, since another writer's file in flight looks the same.
    """
    for stale in path.parent.glob(f".{glob.escape(path.name)}.*.tmp"):
        stale.unlink(missing_ok=True)


def atomic_write_json(path: Path, payload) -> None:
    atomic_write_bytes(path, json_bytes(payload))


def sha256_json(value, **options) -> str:
    """Hash value as key-sorted JSON; options pass to json.dumps."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, **options).encode("utf-8")).hexdigest()


def open_regular(path: Path, mode: str = "rb"):
    """Open a local result or metadata file without following a link or waiting on a FIFO."""
    def opener(name, flags):
        fd = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise OSError(f"{name} is not a regular file")
        return fd

    return open(path, mode, opener=opener)


def read_regular(path: Path) -> bytes:
    with open_regular(path) as stream:
        return stream.read()


def checkpoint_matches(result: Path, partial: Path) -> bool:
    """A concurrent promotion may have removed the checkpoint since the scan."""
    try:
        raw = read_regular(partial)
    except FileNotFoundError:
        return True
    return raw == read_regular(result)


def file_sha256(path: Path) -> str:
    with open_regular(path) as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def public_model_config(model_config: dict) -> dict:
    """Return the settings a result records, the keys in PUBLIC_CONFIG_KEYS, in config order."""
    return {key: value for key, value in model_config.items() if key in PUBLIC_CONFIG_KEYS}


def result_hash(data: dict) -> str:
    """Hash what a result measured: its test_hash, the one identity of a result."""
    identity = {key: value for key, value in data.items() if key not in RESULT_HASH_EXCLUDED_KEYS}
    config = identity.get("model_config")
    if isinstance(config, dict):
        identity["model_config"] = {
            key: value for key, value in config.items() if key not in RESULT_HASH_EXCLUDED_CONFIG_KEYS
        }
    return sha256_json(identity, ensure_ascii=False)


def finish_reason(result: dict) -> str:
    return str(result.get("finish_reason", "")).lower()


def has_success_finish_reason(result: dict) -> bool:
    """Return whether result records a successful finish_reason without crashing on non-strings."""
    raw = result.get("finish_reason")
    return isinstance(raw, str) and raw.lower() in SUCCESS_FINISH_REASONS


def is_binary_metric(value: object) -> bool:
    """Return whether value is an exact integer 0 or 1 (rejecting booleans)."""
    return type(value) is int and value in (0, 1)


def metric_issue(data: dict, result: dict) -> str | None:
    """Check saved scores using the runner's two upstream substring metrics."""
    metric = data.get("metric")
    if metric not in ("contains", "lastline_contains"):
        return None
    response = result.get("response")
    if not isinstance(response, str):
        return "has an invalid response"
    if metric == "lastline_contains":
        response = response.strip().split("\n")[-1]
    needle = data.get("needle")
    if isinstance(needle, str) and "{CHAR}" in needle:
        selected = result.get("selected_character")
        characters = data.get("character_set")
        if not isinstance(selected, str) or not isinstance(characters, list) or selected not in characters:
            return "has an invalid selected character"
        answers = [selected]
    else:
        answers = data.get("gold_answers")
    if not isinstance(answers, list) or not all(isinstance(answer, str) for answer in answers):
        return "has invalid gold answers"
    if result.get("metric") != int(any(answer in response for answer in answers)):
        return "has a metric inconsistent with the response"
    return None


def placement_issues(
    result: dict,
    *,
    check_metric: bool = True,
    gemini: bool = False,
    include_finish_reason: bool = False,
) -> list[str]:
    """Return validity issue phrases for one placement dict (empty list when valid)."""
    issues: list[str] = []
    response = result.get("response")
    if not isinstance(response, str) or not response.strip():
        issues.append("has an empty response")
    if result.get("error"):
        issues.append(f"has error={result['error']!r}")
    if check_metric and not is_binary_metric(result.get("metric")):
        issues.append("has invalid metric")
    if not has_success_finish_reason(result):
        issues.append(
            f"has invalid finish_reason={finish_reason(result)!r}"
            if include_finish_reason
            else "has invalid finish_reason"
        )
    if gemini and (usage_issue := gemini_usage_issue(result)):
        issues.append(usage_issue)
    provenance = result.get("transport_provenance")
    if "transport_provenance" in result and (
        not isinstance(provenance, dict) or provenance.get("authentication") != "api_key"
    ):
        issues.append("has malformed transport provenance")
    resolved_model = result.get("resolved_model")
    if resolved_model is not None and not isinstance(resolved_model, str):
        issues.append("has an invalid resolved model")
    if "provider_refusal" in result and refusal_record_issue(result["provider_refusal"]):
        issues.append("has an invalid provider refusal record")
    return issues


def resolved_models_in(results) -> set[str]:
    """Return the distinct non-empty resolved_model strings recorded across results."""
    return {
        model
        for item in results
        if isinstance(model := item.get("resolved_model"), str) and model
    }


def calculate_base_score(case_scores: dict[str, dict[int, float]], base_lengths) -> float:
    base_lengths = list(base_lengths)
    return (
        sum(max(scores[length] for length in base_lengths) for scores in case_scores.values())
        / len(case_scores)
    )


def calculate_effective_length(scores: dict[int, float], base: float) -> str:
    effective = "<1K"
    for length, score in sorted(scores.items()):
        if length >= 1000 and reaches(score, base * EFFECTIVE_LENGTH_RATIO):
            effective = context_token(length).upper()
    return effective


def output_cap_issue(saved_config: dict, current_config: dict, results: list[dict]) -> str | None:
    """Say why saved answers cannot stand for a run with a higher output cap, or return None.

    max_tokens is left out of test_hash so answers that ended normally carry over to a new
    cap. An answer cut off at the old cap might have continued, so it does not.
    """
    saved, current = saved_config.get("max_tokens"), current_config.get("max_tokens")
    budget = current_config.get("thinking_budget")
    if budget is not None:
        recorded = saved_config.get("thinking_budget")
        if (type(saved) is not int or type(recorded) is not int or recorded < 1024
                or saved - recorded != current - budget):
            return "saved thinking_budget does not follow max_tokens"
    if saved is None or saved == current:
        return None
    if type(saved) is not int:
        return f"saved max_tokens={saved!r} is not a whole number"
    if current is not None and current < saved:
        return None
    truncated = sum(finish_reason(result) in TRUNCATED_FINISH_REASONS for result in results)
    if not truncated:
        return None
    return (
        f"{truncated} answers were cut off at max_tokens={saved}, "
        f"below this run's {'unbounded output' if current is None else current}"
    )


def resume_config_issue(saved_config: dict, current_config: dict) -> str | None:
    """Say which generation setting a checkpoint ran with differs from this run, or return None."""
    changed = [
        f"{key}={saved_config.get(key)!r} (now {current_config.get(key)!r})"
        for key in RESUME_CONFIG_KEYS
        if saved_config.get(key) != current_config.get(key)
    ]
    return "checkpoint ran with " + ", ".join(changed) if changed else None


def refusal_category(value: object) -> str:
    """Return a provider's refusal category in the recorded form, or "unspecified"."""
    if isinstance(value, str) and REFUSAL_CATEGORY.fullmatch(value):
        return value
    return "unspecified"


def refusal_record_issue(record: object) -> bool:
    """Say whether a {"status_code", "category"} refusal record is malformed."""
    return not (
        isinstance(record, dict)
        and set(record) == {"status_code", "category"}
        and type(record["status_code"]) is int
        and record["status_code"] in REFUSAL_STATUS_CODES
        and isinstance(record["category"], str)
        and REFUSAL_CATEGORY.fullmatch(record["category"]) is not None
    )


def open_refusals(data: dict, expected_count: int, answered) -> dict[int, dict]:
    """Return a checkpoint's open refusals by placement; raise ValueError on an invalid record.

    answered: the placements the file answers, which cannot also be refused.
    """
    records = data.get("skipped_placements", [])
    if not isinstance(records, list):
        raise ValueError("invalid provider refusal record")
    refused = {}
    for record in records:
        index = record.get("placement_index") if isinstance(record, dict) else None
        if not (
            type(index) is int
            and 0 <= index < expected_count
            and index not in answered
            and index not in refused
            and isinstance(record.get("route"), str)
            and record.get("route") in ROUTES
            and not refusal_record_issue(
                {key: value for key, value in record.items() if key not in ("placement_index", "route")}
            )
        ):
            raise ValueError("invalid provider refusal record")
        refused[index] = record
    return refused


def placement_route(result: dict) -> str:
    """Name the route that answered a placement; only API-key answers record one."""
    provenance = result.get("transport_provenance")
    return "api" if isinstance(provenance, dict) and provenance.get("authentication") == "api_key" else "subscription"


def checkpoint_route_issue(answers, refusals, route: str | None) -> str | None:
    """Say why a checkpoint cannot resume on route, or return None.

    The two routes send different prompts, so a checkpoint continues only on the route that
    started it, which its answers and open refusals record. With route None, as when no route
    is chosen or the file is a finished result, only placements that mix them are an issue.
    """
    routes = {placement_route(answer) for answer in answers} | {record["route"] for record in refusals}
    if len(routes) > 1:
        return f"placements mix the {'/'.join(sorted(routes))} routes"
    if route is not None and routes - {route}:
        return f"checkpoint ran through the {routes.pop()} route; this run uses {route}"
    return None


def api_key_and_retried_refusal_counts(results: list[dict]) -> tuple[int, int]:
    """Return how many placements were answered through an API key, and how many on a
    retry after a provider refusal."""
    api_key = retried = 0
    for result in results:
        if placement_route(result) == "api":
            api_key += 1
        if "provider_refusal" in result:
            retried += 1
    return api_key, retried


def gemini_usage_issue(result: dict) -> str | None:
    """Check that a Gemini placement's total equals its answer plus reasoning tokens."""
    usage = {
        field: result.get(field)
        for field in ("answer_tokens", "reasoning_tokens", "completion_tokens")
    }
    for field, value in usage.items():
        if type(value) is not int or value < 0:
            return f"has missing or invalid {field}={value!r}"
    if usage["completion_tokens"] != usage["answer_tokens"] + usage["reasoning_tokens"]:
        return "has inconsistent Gemini token accounting"
    return None


@functools.cache
def is_secret_key(key: str) -> bool:
    lower = key.lower()
    return any(fragment in lower for fragment in SECRET_KEY_FRAGMENTS)


def context_token(length: int) -> str:
    return str(length) if length < 1000 else f"{length // 1000}k"


def context_label(length: int) -> str:
    return f"CL{length}" if length < 1000 else f"CL{length // 1000}K"


def fits_context_window(model: dict, length: int) -> bool:
    """Return whether a registry model holds this input length plus its whole output cap."""
    return length + model.get("max_output_tokens", 0) <= model["context_window"]


def validate_proxy_url(url: str, name: str = "CLIProxy base URL") -> None:
    """Raise ValueError unless url is a bare http(s) origin on a loopback host."""
    # urlsplit drops tabs and line breaks, which the HTTP client then refuses.
    if not isinstance(url, str) or not url.isprintable() or " " in url:
        raise ValueError(f"{name} must be an http(s) URL")
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"{name} must be an http(s) URL")
    try:
        _ = parsed.port
    except ValueError:
        raise ValueError(f"{name} has a malformed port") from None
    if (
        parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in ("", "/")
    ):
        raise ValueError(
            f"{name} must not contain credentials, a path, a query, or a fragment"
        )
    if parsed.hostname not in LOOPBACK_HOSTS:
        raise ValueError("CLIProxy must be loopback-only")


def validate_proxy_key(key: str, name: str = "CLIProxy API key") -> None:
    """Raise ValueError, without the key, unless it can be sent as an HTTP header value.

    A key read from a file with a line break would otherwise reach the HTTP client, whose
    error quotes the whole header.
    """
    if not isinstance(key, str) or not key:
        raise ValueError(f"{name} must be set to a text value")
    if not key.isascii() or not key.isprintable() or key != key.strip():
        raise ValueError(
            f"{name} must be printable ASCII without leading or trailing whitespace"
        )


def reasoning_marker_headers(effort: str) -> dict[str, str]:
    """Return the headers that mark a Responses request for the proxy's payload rules.

    The proxy picks an override rule by these headers, and the doctor checks its rules
    against the same values.
    """
    return {
        "X-NoLiMa-Transport": "benchmark-v1",
        "X-NoLiMa-Reasoning-Effort": effort,
    }
