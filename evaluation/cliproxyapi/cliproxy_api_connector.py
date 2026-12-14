# Copyright 2022 Adobe
# All Rights Reserved.

# NOTICE: Adobe permits you to use, modify, and distribute this file in
# accordance with the terms of the Adobe license agreement accompanying
# it.

"""APIConnector for a loopback CLIProxy, with the harness's own retries and quota waits."""

import asyncio
import datetime as dt
import inspect
import json
import math
import os
import random
import re
import time
from collections import deque
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from functools import cache
from importlib import metadata
from urllib.parse import quote

import anthropic
import httpx
from async_api_connector import APIConnector
from openai import APIConnectionError, AsyncOpenAI, DefaultAsyncHttpxClient

from .benchmark_common import (
    reasoning_marker_headers,
    refusal_category,
    validate_proxy_key,
    validate_proxy_url,
)
from .run_telemetry import RunTelemetry, failure_fields

CLIPROXY_TOKENIZER_MAPPING = {
    "cliproxy-openai-responses": "tiktoken",
    "cliproxy-anthropic": "huggingface",
    "cliproxy-gemini": "huggingface",
}


def _add_jitter(delay: float) -> float:
    return delay + random.uniform(0, max(0.1, delay * 0.1))


def _jittered_backoff(attempt: int) -> float:
    return _add_jitter(min(60.0, 2**attempt))


def _provider_concurrency() -> int:
    """Requests in flight per connector, from NOLIMA_PROVIDER_CONCURRENCY.

    A worker makes one connector per job, so this caps every proxy request the process sends.
    """
    try:
        value = int(os.environ.get("NOLIMA_PROVIDER_CONCURRENCY", "3"))
    except ValueError:
        value = 0
    if value < 1:
        # Zero would leave every request waiting on the semaphore.
        raise ValueError("NOLIMA_PROVIDER_CONCURRENCY must be a positive integer")
    return value


# Quota (429) and proxy outage (503) waits share these limits.
MAX_WAIT_SECONDS = 5 * 60 * 60
FAST_RETRY_WINDOW_SECONDS = 5 * 60
SLOW_RETRY_SECONDS = 60 * 60
RECENT_RATE_STALE_SECONDS = 5 * 60
DEFAULT_EMPTY_RESPONSE_RETRIES = 2
# Timeouts and dropped connections, as httpx raises them or either SDK wraps them.
TRANSIENT_ERRORS = (
    httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError,
    APIConnectionError, anthropic.APIConnectionError, ConnectionError, TimeoutError,
)
DURATION_UNITS = {"ms": 0.001, "s": 1, "m": 60, "h": 3600}
DURATION_PART = r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)"


class EmptyResponseError(Exception):
    """A provider returned no scoreable text after a successful request."""


class UnreadableResponseError(EmptyResponseError):
    """An HTTP 200 reply could not be read; it is retried like an empty one."""


class ProviderRefusalError(RuntimeError):
    """A provider or CLIProxy declined to answer, so the placement has no answer.

    It is not retried: the evaluator records it and leaves the placement open.
    """

    def __init__(self, category: object = "unspecified", status_code: int = 200):
        self.category = refusal_category(category)
        self.status_code = status_code
        super().__init__(f"provider refusal ({self.category}), HTTP {status_code}")


class QuotaWaitExceededError(RuntimeError):
    """A provider quota cannot recover within the bounded wait window."""


class ServiceUnavailableWaitExceededError(RuntimeError):
    """CLIProxy stayed unavailable beyond the bounded recovery window."""


@dataclass(frozen=True)
class WaitPolicy:
    """How one kind of wait (quota or outage) backs off, and what it records."""

    name: str
    # Added to MAX_WAIT_SECONDS, which is read at each wait.
    extra_budget: float
    max_exponent: int
    error: type
    cooldown_stage: str
    reset_reason: str
    limit_reason: str


WAIT_POLICIES = {
    429: WaitPolicy(
        name="quota",
        # The fast probe window comes before the full quota wait.
        extra_budget=FAST_RETRY_WINDOW_SECONDS,
        max_exponent=8,
        error=QuotaWaitExceededError,
        cooldown_stage="provider_quota",
        reset_reason="provider reset exceeds the configured quota wait limit",
        limit_reason="continuous quota wait reached the configured limit",
    ),
    503: WaitPolicy(
        name="service",
        extra_budget=0,
        max_exponent=9,
        error=ServiceUnavailableWaitExceededError,
        cooldown_stage="provider_service_unavailable",
        reset_reason="provider retry-after exceeds the configured service wait limit",
        limit_reason="continuous CLIProxy 503 outage reached the configured limit",
    ),
}


def require_nonempty_response(response: object, provider: str) -> str:
    """Return normalized response text, or signal that the request may be retried."""
    if not isinstance(response, str) or not response.strip():
        raise EmptyResponseError(
            f"{provider} returned an empty response; no result was saved"
        )
    return response.strip()


# Gemini candidate finish reasons that end a reply without its answer: a safety, recitation
# or escalation-rule filter.
GEMINI_REFUSAL_REASONS = {
    "SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "IMAGE_SAFETY", "ESCALATION",
}
# promptFeedback.blockReason values that block the prompt itself; BLOCK_REASON_UNSPECIFIED is
# the unused default, so it stays an unexplained empty reply.
GEMINI_PROMPT_BLOCK_REASONS = {"SAFETY", "OTHER", "BLOCKLIST", "PROHIBITED_CONTENT", "IMAGE_SAFETY"}
# CLIProxyAPI 8.0.56 and later turn a refused non-streaming Claude request into HTTP 400
# invalid_request_error whose message is "claude refusal", optionally followed by
# " (<category>)", then by ": <explanation>" or nothing. The proxy lowercases and trims the
# category but keeps its characters, so any category counts; ProviderRefusalError records one
# outside the recorded form as unspecified.
CLIPROXY_CLAUDE_REFUSAL = re.compile(r"claude refusal(?: \((.*?)\))?(?::.*)?", re.DOTALL)


def responses_refusal(completion: object) -> str | None:
    """Return the refusal category of a Responses reply that its safety layer withheld, or None."""
    if any(
        getattr(part, "type", None) == "refusal"
        for item in getattr(completion, "output", None) or []
        for part in getattr(item, "content", None) or []
    ):
        return "refusal"
    if responses_finish_reason(completion) == "content_filter":
        return "content_filter"
    return None


def proxy_refusal(error: Exception, status: int | None) -> ProviderRefusalError | None:
    """Return the refusal a CLIProxy HTTP 400 reports, or None for any other error.

    Only the error's own message counts, and only when it is the refusal message, so an
    error that merely quotes the phrase still stops the run.
    """
    if status != 400:
        return None
    body = getattr(error, "body", None)
    # The Anthropic client keeps the whole body; the OpenAI client keeps its "error" object.
    detail = body.get("error", body) if isinstance(body, dict) else None
    message = detail.get("message") if isinstance(detail, dict) else None
    match = CLIPROXY_CLAUDE_REFUSAL.fullmatch(message.strip()) if isinstance(message, str) else None
    return None if match is None else ProviderRefusalError(match.group(1) or "unspecified", 400)


def responses_finish_reason(completion: object) -> str:
    """Distinguish a normal output-cap stop from other incomplete Responses."""
    status = str(getattr(completion, "status", ""))
    if status != "incomplete":
        return status
    details = getattr(completion, "incomplete_details", None)
    return str(getattr(details, "reason", None) or status)


@cache
def get_client_version(api_provider: str) -> str:
    """Best-effort client version recorded with every result for reproducibility."""
    package_names = {
        "cliproxy-openai-responses": "openai",
        "cliproxy-anthropic": "anthropic",
        "cliproxy-gemini": "httpx",
    }
    try:
        return metadata.version(package_names[api_provider])
    except metadata.PackageNotFoundError:
        return "unknown"


class CLIProxyConnector(APIConnector):
    # Monotonic time before which no request is sent: a quota or outage reply's wait holds
    # every request on this connector, not only the one it answered.
    _resume_at = 0.0
    _resumed = None
    _stopped = False

    def __init__(
        self,
        api_key: str,
        api_url: str,
        api_provider: str,
        model: str,
        **kwargs
    ) -> None:
        """
        APIConnector for the cliproxy-* providers, which reach a loopback CLIProxy

        Parameters:
            api_key (`str`): API Key for the proxy, unless `api_key_env` names a variable holding it
            api_url (`str`): Proxy origin, unless `api_url_env` names a variable holding it
            api_provider (`str`): cliproxy-openai-responses, cliproxy-anthropic or cliproxy-gemini
            model (`str`): Model alias to request from the proxy
        """
        if api_provider not in CLIPROXY_TOKENIZER_MAPPING:
            raise ValueError(f"Invalid API provider: {api_provider}")
        api_key_env = kwargs.get("api_key_env")
        if api_key_env:
            api_key = os.environ.get(api_key_env, "")
            if not api_key:
                raise ValueError(f"Required API key environment variable is not set: {api_key_env}")
        api_url_env = kwargs.get("api_url_env")
        if api_url_env:
            api_url = os.environ.get(api_url_env, "").rstrip("/")
            if not api_url:
                raise ValueError(f"Required API URL environment variable is not set: {api_url_env}")
        validate_proxy_url(api_url)
        validate_proxy_key(api_key)

        self.concurrency = _provider_concurrency()
        # Upstream builds the tokenizer, and no client for these providers.
        kwargs.setdefault("tokenizer_type", CLIPROXY_TOKENIZER_MAPPING[api_provider])
        super().__init__(api_key, api_url, api_provider, model, **kwargs)

        # trust_env=False: HTTP_PROXY and similar variables must not route the key off loopback.
        # follow_redirects=False: a redirect would send the key and prompt to whatever origin
        # it names; the SDK clients follow redirects by default, so it fails the request instead.
        if api_provider == "cliproxy-openai-responses":
            self.api = AsyncOpenAI(
                api_key=api_key,
                base_url=f"{api_url.rstrip('/')}/v1",
                # The harness owns retry classification and quota reset waits.
                max_retries=0,
                timeout=kwargs["timeout"],
                http_client=DefaultAsyncHttpxClient(trust_env=False, follow_redirects=False),
            )
        elif api_provider == "cliproxy-anthropic":
            self.api = anthropic.AsyncAnthropic(
                api_key=api_key,
                base_url=api_url,
                max_retries=0,
                timeout=kwargs["timeout"],
                # Without a transport of its own, this client reads proxy variables itself.
                http_client=anthropic.DefaultAsyncHttpxClient(
                    trust_env=False, follow_redirects=False, transport=httpx.AsyncHTTPTransport()
                ),
            )
        else:
            self.api = httpx.AsyncClient(
                base_url=api_url,
                headers={"x-goog-api-key": api_key},
                timeout=kwargs["timeout"],
                trust_env=False,
                follow_redirects=False,
            )

        self.token_count_scale_factor = kwargs.get("token_count_scale_factor", 1.0)
        self.client_version = get_client_version(api_provider)
        self._semaphore = asyncio.Semaphore(self.concurrency)
        self._completion_times = deque(maxlen=100)
        # Wait name -> (monotonic start, Unix start) of the current wait episode.
        self._wait_episodes = {}
        self._closed = False
        self.telemetry = RunTelemetry.from_config(
            self.model_config,
            model=self.model,
            provider=self.api_provider,
        )

    def encode(self, text: str) -> list:
        if self.tokenizer_type == "huggingface":
            return self.tokenizer.encode(text, add_special_tokens=False, verbose=False)
        return super().encode(text)

    def _write_status(self, state: str, **fields) -> None:
        if not self.telemetry:
            return
        rate = self.recent_calls_per_second()
        if rate is not None:
            fields["recent_calls_per_second"] = rate
        self.telemetry.update(
            state=state,
            worker_pid=os.getpid(),
            **fields,
        )

    def recent_calls_per_second(self) -> float | None:
        if len(self._completion_times) < 2:
            return None
        now = time.time()
        if now - self._completion_times[-1] >= RECENT_RATE_STALE_SECONDS:
            return 0.0
        elapsed = max(now - self._completion_times[0], 0.001)
        return len(self._completion_times) / elapsed

    def _monotonic(self) -> float:
        return time.monotonic()

    def _event(self, event: str, **fields) -> None:
        if self.telemetry:
            self.telemetry.event(event, worker_pid=os.getpid(), **fields)

    async def aclose(self) -> None:
        """Close an async provider client before its owning event loop exits."""
        if self._closed:
            return
        closer = getattr(self.api, "aclose", None) or getattr(self.api, "close", None)
        try:
            if closer is not None:
                result = closer()
                if inspect.isawaitable(result):
                    await result
        except BaseException as error:
            self._write_status(
                "failed",
                error_type=type(error).__name__,
                failure_stage="connector_close",
            )
            self._event("connector_close_failed", **failure_fields(error))
            raise
        finally:
            self._closed = True
        self._event("connector_closed")

    @staticmethod
    def _status_and_headers(error: Exception) -> tuple[int | None, object]:
        response = getattr(error, "response", None)
        status = getattr(error, "status_code", None)
        if status is None and response is not None:
            status = getattr(response, "status_code", None)
        headers = getattr(response, "headers", {}) if response is not None else {}
        return status, headers

    @staticmethod
    def _reset_seconds(value: str) -> float | None:
        """Read seconds or a Unix time, then an HTTP-date, a duration such as 1m30s, or an ISO time."""
        value = value.strip()
        try:
            seconds = float(value)
        except ValueError:
            pass
        else:
            if not math.isfinite(seconds):
                return None
            # A large number is probably a Unix timestamp, in milliseconds when larger still.
            if seconds > 100_000_000_000:
                seconds /= 1000
            if seconds > 10_000_000:
                seconds -= time.time()
            return max(0.0, seconds)
        try:
            parsed = parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            parsed = None
        if parsed is None:
            lowered = value.lower()
            if re.fullmatch(rf"(?:{DURATION_PART}\s*)+", lowered):
                seconds = sum(
                    float(amount) * DURATION_UNITS[unit]
                    for amount, unit in re.findall(DURATION_PART, lowered)
                )
                return seconds if math.isfinite(seconds) else None
            try:
                parsed = dt.datetime.fromisoformat(value)
            except (TypeError, ValueError, OverflowError):
                return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.UTC)
        return max(0.0, parsed.timestamp() - time.time())

    @classmethod
    def _retry_after_seconds(cls, headers) -> float | None:
        if not headers:
            return None
        lowered = {str(key).lower(): str(value) for key, value in headers.items()}
        try:
            seconds = float(lowered["retry-after-ms"]) / 1000
        except (KeyError, ValueError):
            pass
        else:
            if math.isfinite(seconds):
                return max(0.0, seconds)
        for keys in (
            ("retry-after",),
            ("x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"),
            ("x-ratelimit-reset",),
        ):
            resets = [
                seconds
                for key in keys
                if lowered.get(key) and (seconds := cls._reset_seconds(lowered[key])) is not None
            ]
            if resets:
                # Either the request or the token allowance can be the one used up, so the
                # later reset counts.
                return max(resets)
        return None

    def _end_wait_episodes(self) -> None:
        """Record the end of any quota or outage wait once a request succeeds."""
        ended = False
        for policy in WAIT_POLICIES.values():
            episode = self._wait_episodes.pop(policy.name, None)
            if episode is None:
                continue
            ended = True
            waited = max(0.0, self._monotonic() - episode[0])
            self._write_status(
                "running",
                **{
                    f"{policy.name}_cooldown_until": None,
                    f"{policy.name}_wait_started_unix": None,
                    f"{policy.name}_wait_seconds": waited,
                },
                retry_after_seconds=None,
                status_code=None,
                error_type=None,
                failure_stage=None,
            )
            self._event(f"{policy.name}_resumed", **{f"{policy.name}_wait_seconds": waited})
        if ended:
            self._resume_at = 0.0
            if self._resumed is not None:
                self._resumed.set()
                self._resumed = None

    async def _sleep_until_resumed(self, delay: float) -> bool:
        """Return true if another reply ended the episode before the timer expired."""
        if self._resumed is None:
            self._resumed = asyncio.Event()
        resumed = self._resumed
        timer = asyncio.create_task(asyncio.sleep(delay))
        wake = asyncio.create_task(resumed.wait())
        try:
            await asyncio.wait((timer, wake), return_when=asyncio.FIRST_COMPLETED)
            if timer.done():
                timer.result()
            return resumed.is_set()
        finally:
            timer.cancel()
            wake.cancel()
            await asyncio.gather(timer, wake, return_exceptions=True)

    def _record_refusal(self, refusal: ProviderRefusalError) -> None:
        """Log a refusal. It is a reply, so it counts in the call rate and ends any quota or
        outage wait before it."""
        self._completion_times.append(time.time())
        self._end_wait_episodes()
        self._event("provider_refused", status_code=refusal.status_code, category=refusal.category)

    async def _wait(
        self,
        policy: WaitPolicy,
        error: Exception,
        status: int,
        headers,
        attempt: int,
    ) -> float:
        """Sleep through one quota or outage reply, or raise once the wait would exceed its limit.

        Returns the monotonic time the sleep ran to.
        """
        name = policy.name
        now = self._monotonic()
        started, started_unix = self._wait_episodes.setdefault(name, (now, time.time()))
        waited = max(0.0, now - started)
        budget = MAX_WAIT_SECONDS + policy.extra_budget
        remaining = budget - waited
        advertised = self._retry_after_seconds(headers)
        reset_too_late = advertised is not None and advertised > remaining
        if remaining <= 0 or reset_too_late:
            reason = policy.limit_reason if remaining <= 0 else policy.reset_reason
            fields = {
                "status_code": status,
                "error_type": policy.error.__name__,
                "failure_stage": f"{name}_wait_limit",
                f"{name}_cooldown_until": None,
                f"{name}_wait_started_unix": started_unix,
                f"{name}_wait_seconds": waited,
                f"{name}_wait_limit_seconds": budget,
                "retry_after_seconds": advertised,
                "reason": reason,
            }
            self._write_status(f"{name}_wait_exceeded", **fields)
            self._event(f"{name}_wait_exceeded", **fields)
            raise policy.error(
                f"{reason}: waited {waited:.1f}s; "
                f"limit {budget:.1f}s; "
                f"provider retry-after {advertised!r}s"
            ) from error
        # An advertised reset can lengthen a wait but never shortens the backoff, so a reset of
        # zero, or one already past, cannot turn the wait into a tight loop.
        delay = min(FAST_RETRY_WINDOW_SECONDS, 2 ** min(attempt, policy.max_exponent))
        if advertised is not None:
            delay = max(delay, advertised)
        if waited >= FAST_RETRY_WINDOW_SECONDS:
            delay = max(delay, SLOW_RETRY_SECONDS)
        delay = min(_add_jitter(delay), remaining)
        self._resume_at = max(self._resume_at, now + delay)
        shared_delay = self._resume_at - now
        wait_fields = {
            f"{name}_wait_seconds": waited,
            f"{name}_wait_limit_seconds": budget,
        }
        self._write_status(
            f"{name}_cooldown",
            **{
                f"{name}_cooldown_until": time.time() + shared_delay,
                f"{name}_wait_started_unix": started_unix,
            },
            **wait_fields,
            retry_after_seconds=shared_delay,
            status_code=status,
            error_type=type(error).__name__,
            failure_stage=policy.cooldown_stage,
        )
        self._event(
            f"{name}_cooldown",
            **wait_fields,
            retry_after_seconds=delay,
            status_code=status,
        )
        if await self._sleep_until_resumed(delay):
            return 0.0
        return now + delay

    async def _hold_for_waits(self, slept_until: float) -> None:
        """Sleep until another request's quota or outage wait ends.

        slept_until: the end of the wait this request already slept through, which it does not
        sleep through again.
        """
        target = self._resume_at
        while target > slept_until and target > (now := self._monotonic()):
            resumed = await self._sleep_until_resumed(target - now)
            if not resumed and self._resume_at == target:
                break
            target = self._resume_at

    async def _reply(self, operation, parse, slept_until: float = 0.0):
        """Await operation once and return its reply, parsed when parse is given.

        An HTTP 200 reply that cannot be read raises UnreadableResponseError. Both SDKs and the
        Gemini adapter decode a body only after a 2xx status, so a decoding error from the
        request is such a reply. The error names the cause's class only, because its text can
        quote the reply.
        """
        try:
            async with self._semaphore:
                await self._hold_for_waits(slept_until)
                if self._stopped:
                    raise RuntimeError("A previous request stopped this job")
                result = await operation()
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise self._unreadable(error) from None
        if parse is None:
            return result
        try:
            return parse(result)
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise self._unreadable(error) from None

    def _unreadable(self, cause: Exception) -> UnreadableResponseError:
        return UnreadableResponseError(
            f"{self.api_provider} returned a reply that could not be read "
            f"({type(cause).__name__}); no result was saved"
        )

    async def _request_with_retry(self, operation, *, parse=None):
        # The worker owns one connector per job. Close admission synchronously before
        # a queued operation can run, even while the evaluator is still saving replies.
        try:
            return await self._retry(operation, parse=parse)
        except ProviderRefusalError:
            raise
        except Exception:
            self._stopped = True
            raise

    async def _retry(self, operation, *, parse):
        """Await operation until it succeeds, and return parse(result) when parse is given.

        parse raises EmptyResponseError for a reply with no text, which is retried, as is a
        reply that cannot be read.
        """
        transient_attempt = 0
        # Quota and outage waits back off on their own counts, so they never use up max_retries.
        wait_attempts = dict.fromkeys(WAIT_POLICIES, 0)
        empty_response_attempt = 0
        max_retries = int(self.model_config.get("max_retries", 5))
        max_empty_response_retries = int(
            self.model_config.get(
                "empty_response_retries",
                DEFAULT_EMPTY_RESPONSE_RETRIES,
            )
        )
        if max_empty_response_retries < 0:
            raise ValueError("empty_response_retries must be non-negative")
        slept_until = 0.0
        while True:
            try:
                result = await self._reply(operation, parse, slept_until)
            except EmptyResponseError as error:
                attempts = empty_response_attempt + 1
                if empty_response_attempt >= max_empty_response_retries:
                    self._write_status(
                        "failed",
                        error_type=type(error).__name__,
                        status_code=None,
                        failure_stage="empty_response",
                        empty_response_attempts=attempts,
                        empty_response_retry_limit=max_empty_response_retries,
                    )
                    self._event(
                        "empty_response_exhausted",
                        error_type=type(error).__name__,
                        attempts=attempts,
                        retry_limit=max_empty_response_retries,
                    )
                    raise
                delay = _jittered_backoff(empty_response_attempt)
                self._write_status(
                    "transient_backoff",
                    status_code=None,
                    error_type=type(error).__name__,
                    failure_stage="empty_response",
                    retry_after_seconds=delay,
                    empty_response_attempt=attempts,
                    empty_response_retry_limit=max_empty_response_retries,
                )
                self._event(
                    "empty_response_retry",
                    error_type=type(error).__name__,
                    attempt=attempts,
                    retry_limit=max_empty_response_retries,
                    retry_after_seconds=delay,
                )
                empty_response_attempt += 1
                await asyncio.sleep(delay)
                continue
            except ProviderRefusalError as refusal:
                self._record_refusal(refusal)
                raise
            except Exception as error:
                if self._stopped:
                    # A queued operation was denied admission after the terminal failure.
                    raise
                status, headers = self._status_and_headers(error)
                if status in WAIT_POLICIES:
                    # A wait another request set meanwhile still holds this one.
                    slept_until = max(slept_until, await self._wait(
                        WAIT_POLICIES[status], error, status, headers, wait_attempts[status]
                    ))
                    wait_attempts[status] += 1
                    continue
                refusal = proxy_refusal(error, status)
                if refusal is not None:
                    self._record_refusal(refusal)
                    raise refusal from error
                transient = status in {408, 500, 502, 504, 529} or isinstance(
                    error, TRANSIENT_ERRORS
                )
                if not transient or transient_attempt >= max_retries:
                    self._write_status(
                        "failed",
                        error_type=type(error).__name__,
                        status_code=status,
                        failure_stage="provider_request",
                    )
                    # A provider's error can quote the request, so the log keeps its class and status.
                    self._event(
                        "provider_failed",
                        **{**failure_fields(error), "status_code": status, "failure_stage": "provider_request"},
                    )
                    raise
                delay = _jittered_backoff(transient_attempt)
                self._write_status(
                    "transient_backoff",
                    status_code=status,
                    retry_after_seconds=delay,
                )
                self._event(
                    "transient_backoff",
                    error_type=type(error).__name__,
                    retry_after_seconds=delay,
                    status_code=status,
                )
                transient_attempt += 1
                await asyncio.sleep(delay)
            else:
                # The reply is in hand, so an error from recording it is not a provider failure.
                self._completion_times.append(time.time())
                self._end_wait_episodes()
                return result

    def _parse_completion(self, completion) -> dict:
        """Return the scored fields of one proxy reply, reading its text once.

        Raises EmptyResponseError, which is retried, when the reply has no answer text, and
        ProviderRefusalError, which is not, when the provider refused to answer.
        """
        if self.api_provider == "cliproxy-openai-responses":
            refusal = responses_refusal(completion)
            if refusal is not None:
                # Any text beside a refusal is cut short, so it is not an answer.
                raise ProviderRefusalError(refusal)
            usage = completion.usage
            input_details = getattr(usage, "input_tokens_details", None)
            output_details = getattr(usage, "output_tokens_details", None)
            response_text, reason = completion.output_text, responses_finish_reason(completion)
            return {
                "response": require_nonempty_response(response_text, self.api_provider),
                "prompt_tokens": usage.input_tokens,
                "completion_tokens": usage.output_tokens,
                "total_tokens": usage.total_tokens,
                "finish_reason": reason,
                "cached_tokens": getattr(input_details, "cached_tokens", None),
                "reasoning_tokens": getattr(output_details, "reasoning_tokens", None),
                "resolved_model": getattr(completion, "model", self.model),
            }

        if self.api_provider == "cliproxy-anthropic":
            if (
                self.model_config.get("client_authentication") == "api_key"
                and getattr(completion, "model", None) != self.model_config.get("provider_route")
            ):
                raise RuntimeError("API-key response model differs from the attested upstream model")
            if completion.stop_reason == "refusal":
                # The safety layer stopped the reply, so any text it has is not an answer.
                details = getattr(completion, "stop_details", None)
                category = (
                    details.get("category") if isinstance(details, dict) else getattr(details, "category", None)
                )
                raise ProviderRefusalError(category)
            response_text = "".join(
                block.text
                for block in completion.content
                if getattr(block, "type", None) == "text" and getattr(block, "text", None)
            )
            response_text = require_nonempty_response(response_text, self.api_provider)
            cache_creation_tokens = getattr(completion.usage, "cache_creation_input_tokens", 0) or 0
            cache_read_tokens = getattr(completion.usage, "cache_read_input_tokens", 0) or 0
            prompt_tokens = completion.usage.input_tokens + cache_creation_tokens + cache_read_tokens
            return {
                "response": response_text,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion.usage.output_tokens,
                "total_tokens": prompt_tokens + completion.usage.output_tokens,
                "finish_reason": completion.stop_reason,
                "cached_tokens": cache_read_tokens,
                "cache_creation_tokens": cache_creation_tokens,
                "resolved_model": getattr(completion, "model", self.model),
            }

        candidates = completion.get("candidates") or []
        block_reason = (completion.get("promptFeedback") or {}).get("blockReason")
        if not candidates:
            if isinstance(block_reason, str) and block_reason in GEMINI_PROMPT_BLOCK_REASONS:
                raise ProviderRefusalError(block_reason.lower())
            raise EmptyResponseError(
                f"{self.api_provider} returned no candidates; no result was saved"
            )
        candidate = candidates[0]
        reason = str(candidate.get("finishReason", ""))
        if reason in GEMINI_REFUSAL_REASONS:
            # A blocked candidate's text is cut short, so it is not an answer.
            raise ProviderRefusalError(reason.lower())
        parts = ((candidate.get("content") or {}).get("parts") or [])
        response_text = "".join(
            part["text"]
            for part in parts
            if isinstance(part, dict) and part.get("text") and not part.get("thought", False)
        )
        usage = completion.get("usageMetadata")
        if not isinstance(usage, dict) or not {"promptTokenCount", "candidatesTokenCount"} <= usage.keys():
            raise ValueError("Missing Gemini prompt or candidate usage")

        def count(field, default=0):
            value = usage.get(field, default)
            if type(value) is not int or value < 0:
                raise ValueError(f"Invalid Gemini counter {field}")
            return value

        prompt_tokens = count("promptTokenCount")
        answer_tokens = count("candidatesTokenCount")
        reasoning_tokens = count("thoughtsTokenCount")
        completion_tokens = answer_tokens + reasoning_tokens
        return {
            "response": require_nonempty_response(response_text, self.api_provider),
            "prompt_tokens": prompt_tokens,
            "answer_tokens": answer_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": count("totalTokenCount", prompt_tokens + completion_tokens),
            "finish_reason": reason.lower(),
            "cached_tokens": count("cachedContentTokenCount") if usage.get("cachedContentTokenCount") is not None else None,
            "reasoning_tokens": reasoning_tokens,
            "resolved_model": completion.get("modelVersion", self.model),
        }

    async def generate_response(
        self,
        system_prompt: str,
        user_prompt: str | list[str],
        max_tokens: int = 100,
        temperature: float = 0.0,
        top_p: float = 1.0,
        add_default_system_prompt: bool = True
    ) -> dict:
        """
        Generates a response through the proxy's native endpoint for the provider

        Parameters:
            system_prompt (`str`): System prompt
            user_prompt (`str`): User prompt
            max_tokens (`int`, optional): Maximum tokens to generate. Defaults to 100.
            temperature (`float`, optional): Temperature. Defaults to 0.0 (Greedy Sampling).
            top_p (`float`, optional): Top-p. Defaults to 1.0.

        Returns:
            `dict`: Response from the API that includes the response, prompt tokens count, completion tokens count, total tokens count, and stopping reason
        """
        # The system and user texts of upstream's message list.
        if add_default_system_prompt and self.SYSTEM_PROMPT != "":
            system_text = self.SYSTEM_PROMPT
        else:
            system_text = system_prompt
        user_text = "\n\n".join(user_prompt) if isinstance(user_prompt, list) else user_prompt

        if self.api_provider == "cliproxy-openai-responses":
            params = {
                "model": self.model,
                "instructions": system_text,
                "input": user_text,
                "store": False,
            }
            if max_tokens is not None:
                params["max_output_tokens"] = max_tokens
            effort = self.model_config.get("effort")
            if effort:
                params["reasoning"] = {"effort": effort}
            if effort and self.model_config.get("cliproxy_payload_override"):
                params["extra_headers"] = reasoning_marker_headers(effort)

            async def send():
                return await self.api.responses.create(**params)

        elif self.api_provider == "cliproxy-anthropic":
            params = {
                "model": self.model_config.get("client_request_model", self.model),
                "system": system_text,
                "messages": [{"role": "user", "content": user_text}],
                "max_tokens": max_tokens,
            }
            thinking_mode = self.model_config.get("thinking_mode")
            if thinking_mode in ("adaptive", "disabled"):
                params["thinking"] = {"type": thinking_mode}
            elif thinking_mode == "manual":
                params["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": self.model_config["thinking_budget"],
                }
            # A thinking mode of "always" is always on, and the provider rejects a thinking field.
            effort = self.model_config.get("effort")
            if effort:
                params["output_config"] = {"effort": effort}
            if (
                self.model_config.get("sampling_controls", thinking_mode is None)
                and self.model_config.get("reasoning_class") != "reasoning"
            ):
                params["temperature"] = temperature
                params["top_p"] = top_p

            async def send():
                return await self.api.messages.create(**params)

        else:
            thinking_config = {}
            if self.model_config.get("thinking_level"):
                thinking_config["thinkingLevel"] = self.model_config["thinking_level"]
            generation_config = {
                "seed": 43,
                **({"thinkingConfig": thinking_config} if thinking_config else {}),
            }
            if max_tokens is not None:
                generation_config["maxOutputTokens"] = max_tokens
            if self.model_config.get("sampling_controls", True):
                generation_config.update(
                    {
                        "temperature": temperature,
                        "topP": top_p,
                    }
                )
            payload = {
                "systemInstruction": {"parts": [{"text": system_text}]},
                "contents": [{"role": "user", "parts": [{"text": user_text}]}],
                "generationConfig": generation_config,
            }

            async def send():
                response = await self.api.post(
                    f"/v1beta/models/{quote(self.model, safe='')}:generateContent",
                    json=payload,
                )
                response.raise_for_status()
                return response.json()

        return await self._request_with_retry(send, parse=self._parse_completion)
