"""Offline tests for the CLIProxy connector: payloads, retries, quota and outage waits."""

from __future__ import annotations

import asyncio
from collections import deque
import datetime as dt
from email.utils import format_datetime
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock
import warnings

import anthropic
import httpx
import openai
from openai import APIStatusError, APITimeoutError

import async_api_connector
from async_api_connector import APIConnector
from cliproxyapi import cliproxy_api_connector as connector_module
from cliproxyapi import cliproxy_doctor as doctor_module
from cliproxyapi import run_benchmark as runner
from cliproxyapi.cliproxy_api_connector import (
    CLIProxyConnector,
    EmptyResponseError,
    ProviderRefusalError,
    QuotaWaitExceededError,
    ServiceUnavailableWaitExceededError,
    require_nonempty_response,
    validate_proxy_url,
)
from cliproxyapi.cliproxy_evaluate import ResumableTester
from cliproxyapi.run_telemetry import RunTelemetry


class FakeHTTPResponse:
    def __init__(self, payload, status_code=200, headers=None):
        self._payload = payload
        self.status_code = status_code
        self.headers = headers or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            error = RuntimeError(f"HTTP {self.status_code}")
            error.status_code = self.status_code
            error.response = self
            raise error


def bare_connector(provider: str, model_config: dict, api) -> CLIProxyConnector:
    connector = CLIProxyConnector.__new__(CLIProxyConnector)
    connector.api_provider = provider
    connector.model = "proxy-alias"
    connector.model_config = model_config
    connector.SYSTEM_PROMPT = "You are a helpful assistant"
    connector.api = api
    connector._semaphore = asyncio.Semaphore(connector_module._provider_concurrency())
    connector._completion_times = deque(maxlen=100)
    connector._wait_episodes = {}
    connector._closed = False
    connector.telemetry = None
    return connector


class CLIProxyConnectorTests(unittest.TestCase):
    maxDiff = None

    def test_openai_responses_payload_has_native_role_separation(self):
        captured = {}

        async def create(**kwargs):
            captured.update(kwargs)
            usage = SimpleNamespace(
                input_tokens=10,
                output_tokens=4,
                total_tokens=14,
                input_tokens_details=SimpleNamespace(cached_tokens=0),
                output_tokens_details=SimpleNamespace(reasoning_tokens=2),
            )
            return SimpleNamespace(
                output_text="Yuki",
                usage=usage,
                status="completed",
                incomplete_details=None,
                model="gpt-5.6-sol",
                _request_id="req-1",
            )

        api = SimpleNamespace(responses=SimpleNamespace(create=create))
        connector = bare_connector(
            "cliproxy-openai-responses",
            {
                "effort": "max",
                "max_retries": 0,
                "cliproxy_payload_override": True,
            },
            api,
        )
        result = asyncio.run(
            connector.generate_response(
                system_prompt="",
                user_prompt="benchmark prompt",
                max_tokens=1536,
                add_default_system_prompt=True,
            )
        )
        self.assertEqual(
            captured,
            {
                "model": "proxy-alias",
                "instructions": "You are a helpful assistant",
                "input": "benchmark prompt",
                "max_output_tokens": 1536,
                "store": False,
                "reasoning": {"effort": "max"},
                "extra_headers": {
                    "X-NoLiMa-Transport": "benchmark-v1",
                    "X-NoLiMa-Reasoning-Effort": "max",
                },
            },
        )
        self.assertEqual(result["reasoning_tokens"], 2)
        captured.clear()
        connector.model_config = {
            "effort": "none",
            "max_retries": 0,
            "cliproxy_payload_override": True,
        }
        asyncio.run(
            connector.generate_response(
                system_prompt="",
                user_prompt="benchmark prompt",
                max_tokens=192,
                add_default_system_prompt=True,
            )
        )
        self.assertEqual(captured["reasoning"], {"effort": "none"})
        self.assertEqual(captured["max_output_tokens"], 192)
        self.assertEqual(
            captured["extra_headers"],
            {
                "X-NoLiMa-Transport": "benchmark-v1",
                "X-NoLiMa-Reasoning-Effort": "none",
            },
        )
        captured.clear()
        connector.model_config = {
            "effort": "low",
            "max_retries": 0,
            "cliproxy_payload_override": True,
        }
        asyncio.run(
            connector.generate_response(
                system_prompt="",
                user_prompt="benchmark prompt",
                max_tokens=192,
                add_default_system_prompt=True,
            )
        )
        self.assertEqual(captured["reasoning"], {"effort": "low"})
        self.assertEqual(
            captured["extra_headers"],
            {
                "X-NoLiMa-Transport": "benchmark-v1",
                "X-NoLiMa-Reasoning-Effort": "low",
            },
        )
        capped = SimpleNamespace(status="incomplete")
        capped.incomplete_details = SimpleNamespace(reason="max_output_tokens")
        filtered = SimpleNamespace(status="incomplete")
        filtered.incomplete_details = SimpleNamespace(reason="content_filter")
        self.assertEqual(
            connector_module.responses_finish_reason(capped),
            "max_output_tokens",
        )
        self.assertEqual(
            connector_module.responses_finish_reason(filtered),
            "content_filter",
        )

    def test_upstream_connector_signature_and_client_are_unchanged(self):
        self.assertEqual(
            list(inspect.signature(APIConnector.__init__).parameters),
            ["self", "api_key", "api_url", "api_provider", "model", "kwargs"],
        )
        with (
            mock.patch.object(async_api_connector.tiktoken, "encoding_for_model", create=True),
            mock.patch.object(async_api_connector.tiktoken, "get_encoding", create=True),
            mock.patch.object(async_api_connector, "AsyncOpenAI") as client,
        ):
            APIConnector("key", "http://example.test", "openai", "fixture", tokenizer_type="tiktoken")
        client.assert_called_once_with(api_key="key", base_url="http://example.test")

    def test_proxy_openai_client_targets_v1_and_remote_proxy_is_rejected(self):
        with (
            mock.patch.dict(
                connector_module.os.environ,
                {
                    "CLIPROXY_API_KEY": "local-key",
                    "CLIPROXY_BASE_URL": "http://127.0.0.1:8317",
                },
                clear=False,
            ),
            mock.patch.object(async_api_connector.tiktoken, "get_encoding"),
            mock.patch.object(connector_module, "AsyncOpenAI") as client,
        ):
            CLIProxyConnector(
                api_key="",
                api_url="",
                api_provider="cliproxy-openai-responses",
                model="proxy-alias",
                api_key_env="CLIPROXY_API_KEY",
                api_url_env="CLIPROXY_BASE_URL",
                tokenizer_type="tiktoken",
                tokenizer_model="o200k_base",
                timeout=5,
            )
        self.assertEqual(client.call_args.kwargs["base_url"], "http://127.0.0.1:8317/v1")
        with mock.patch.dict(
            runner.os.environ,
            {
                "CLIPROXY_API_KEY": "local-key",
                "CLIPROXY_BASE_URL": "https://proxy.example.com",
            },
            clear=False,
        ):
            with self.assertRaisesRegex(ValueError, "loopback-only"):
                doctor_module.proxy_settings()

    def test_anthropic_messages_payload_uses_system_adaptive_thinking_and_effort(self):
        captured = {}

        async def create(**kwargs):
            captured.update(kwargs)
            usage = SimpleNamespace(
                input_tokens=10,
                output_tokens=5,
                cache_creation_input_tokens=0,
                cache_read_input_tokens=0,
            )
            return SimpleNamespace(
                content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text="Yuki")],
                usage=usage,
                stop_reason="end_turn",
                model="claude-opus-5",
                _request_id="req-2",
            )

        api = SimpleNamespace(messages=SimpleNamespace(create=create))
        connector = bare_connector(
            "cliproxy-anthropic",
            {"thinking_mode": "adaptive", "effort": "max", "reasoning_class": "reasoning", "max_retries": 0},
            api,
        )
        asyncio.run(
            connector.generate_response(
                system_prompt="",
                user_prompt="benchmark prompt",
                max_tokens=1536,
                add_default_system_prompt=True,
            )
        )
        self.assertEqual(
            captured,
            {
                "model": "proxy-alias",
                "system": "You are a helpful assistant",
                "messages": [{"role": "user", "content": "benchmark prompt"}],
                "max_tokens": 1536,
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "max"},
            },
        )
        captured.clear()
        connector.model_config = {
            "thinking_mode": "disabled",
            "effort": "low",
            "max_retries": 0,
        }
        asyncio.run(
            connector.generate_response(
                system_prompt="",
                user_prompt="benchmark prompt",
                max_tokens=192,
                add_default_system_prompt=True,
            )
        )
        self.assertEqual(captured["thinking"], {"type": "disabled"})
        self.assertEqual(captured["output_config"], {"effort": "low"})
        self.assertNotIn("temperature", captured)
        self.assertNotIn("top_p", captured)

        captured.clear()
        connector.model_config = {
            "thinking_mode": "always",
            "effort": "low",
            "max_retries": 0,
        }
        asyncio.run(
            connector.generate_response(
                system_prompt="",
                user_prompt="benchmark prompt",
                max_tokens=1536,
                add_default_system_prompt=True,
            )
        )
        self.assertNotIn("thinking", captured)
        self.assertEqual(captured["output_config"], {"effort": "low"})

        captured.clear()
        connector.model_config = {
            "thinking_mode": "manual",
            "thinking_budget": 1344,
            "max_retries": 0,
        }
        asyncio.run(
            connector.generate_response(
                system_prompt="",
                user_prompt="benchmark prompt",
                max_tokens=1536,
                add_default_system_prompt=True,
            )
        )
        self.assertEqual(
            captured["thinking"],
            {"type": "enabled", "budget_tokens": 1344},
        )

    def test_gemini_generate_content_payload_is_native_and_counts_thinking(self):
        captured = {}

        async def post(path, json):
            captured["path"] = path
            captured["json"] = json
            return FakeHTTPResponse(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"thought": True, "text": "hidden"},
                                    {"text": "Yuki"},
                                ]
                            },
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 10,
                        "candidatesTokenCount": 2,
                        "thoughtsTokenCount": 3,
                        "totalTokenCount": 15,
                    },
                    "modelVersion": "gemini-3.6-flash",
                }
            )

        connector = bare_connector(
            "cliproxy-gemini",
            {"thinking_level": "high", "max_retries": 0},
            SimpleNamespace(post=post),
        )
        result = asyncio.run(
            connector.generate_response(
                system_prompt="",
                user_prompt="benchmark prompt",
                max_tokens=1536,
                add_default_system_prompt=True,
            )
        )
        self.assertEqual(
            captured["path"],
            "/v1beta/models/proxy-alias:generateContent",
        )
        self.assertEqual(
            captured["json"]["systemInstruction"],
            {"parts": [{"text": "You are a helpful assistant"}]},
        )
        self.assertEqual(
            captured["json"]["contents"],
            [{"role": "user", "parts": [{"text": "benchmark prompt"}]}],
        )
        self.assertEqual(
            captured["json"]["generationConfig"]["thinkingConfig"],
            {"thinkingLevel": "high"},
        )
        self.assertEqual(result["response"], "Yuki")
        self.assertEqual(result["answer_tokens"], 2)
        self.assertEqual(result["reasoning_tokens"], 3)
        self.assertEqual(result["completion_tokens"], 5)
        captured.clear()
        connector.model_config = {
            "thinking_level": "low",
            "sampling_controls": False,
            "max_retries": 0,
        }
        asyncio.run(
            connector.generate_response(
                system_prompt="",
                user_prompt="benchmark prompt",
                max_tokens=1536,
                add_default_system_prompt=True,
            )
        )
        generation = captured["json"]["generationConfig"]
        self.assertEqual(
            generation["thinkingConfig"],
            {"thinkingLevel": "low"},
        )
        self.assertNotIn("temperature", generation)
        self.assertNotIn("topP", generation)

    def test_terminal_failure_stops_queued_calls(self):
        connector = bare_connector("cliproxy-gemini", {"max_retries": 0}, None)
        connector._semaphore = asyncio.Semaphore(1)
        calls = []

        async def send():
            calls.append(1)
            await asyncio.sleep(0)
            raise RuntimeError("terminal")

        async def run():
            return await asyncio.gather(
                *(connector._request_with_retry(send) for _ in range(3)), return_exceptions=True
            )

        with mock.patch.object(connector, "_event") as events:
            errors = asyncio.run(run())
        self.assertEqual([call.args[0] for call in events.call_args_list].count("provider_failed"), 1)
        self.assertEqual(calls, [1])
        self.assertTrue(all(isinstance(error, RuntimeError) for error in errors))

    def test_later_reply_wakes_waiters(self):
        connector = bare_connector("cliproxy-gemini", {}, None)

        async def run():
            connector._wait_episodes["quota"] = (connector._monotonic(), time.time())
            connector._resume_at = connector._monotonic() + 3600
            sleeper = asyncio.create_task(connector._hold_for_waits(0))
            await asyncio.sleep(0)
            connector._end_wait_episodes()
            await asyncio.wait_for(sleeper, timeout=2)

        asyncio.run(run())

    def test_shorter_retry_keeps_the_shared_deadline_in_status(self):
        connector = bare_connector("cliproxy-gemini", {}, None)
        connector._resume_at = 14400
        with (
            mock.patch.object(connector, "_monotonic", return_value=0),
            mock.patch.object(connector_module.time, "time", return_value=100),
            mock.patch.object(connector, "_sleep_until_resumed", return_value=True),
            mock.patch.object(connector, "_write_status") as status,
        ):
            asyncio.run(connector._wait(
                connector_module.WAIT_POLICIES[429], RuntimeError(), 429, {"retry-after": "60"}, 0
            ))
        self.assertEqual(status.call_args.kwargs["quota_cooldown_until"], 14500)

    def test_429_waits_for_reset_then_resumes(self):
        class QuotaError(Exception):
            status_code = 429
            response = SimpleNamespace(
                status_code=429,
                headers={"retry-after": str(4 * 60 * 60)},
            )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            connector = bare_connector("cliproxy-gemini", {"max_retries": 0}, None)
            connector.telemetry = RunTelemetry(
                status_file=root / "status.json",
                event_log_file=root / "events.jsonl",
                run_id="quota-test",
                model="proxy-alias",
                provider="cliproxy-gemini",
            )
            calls = 0

            async def operation():
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise QuotaError()
                return "ok"

            with (
                mock.patch.object(asyncio, "sleep", new=mock.AsyncMock()) as sleep,
                mock.patch.object(connector_module.random, "uniform", return_value=0),
            ):
                self.assertEqual(
                    asyncio.run(connector._request_with_retry(operation)),
                    "ok",
                )
            self.assertEqual(calls, 2)
            sleep.assert_awaited_once_with(4 * 60 * 60)
            events = [
                json.loads(line)
                for line in (root / "events.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [event["event"] for event in events],
                ["quota_cooldown", "quota_resumed"],
            )
            status = json.loads((root / "status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["state"], "running")
            self.assertIsNone(status["quota_cooldown_until"])
            self.assertIsNone(status["status_code"])
            self.assertNotIn("quota", connector._wait_episodes)

    def test_429_with_week_long_reset_stops_without_sleeping(self):
        class QuotaError(Exception):
            status_code = 429
            response = SimpleNamespace(
                status_code=429,
                headers={"retry-after": str(7 * 24 * 60 * 60)},
            )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            connector = bare_connector("cliproxy-anthropic", {}, None)
            connector.telemetry = RunTelemetry(
                status_file=root / "status.json",
                event_log_file=root / "events.jsonl",
                run_id="weekly-quota-test",
                model="proxy-alias",
                provider="cliproxy-anthropic",
            )

            async def operation():
                raise QuotaError()

            with mock.patch.object(
                asyncio,
                "sleep",
                new=mock.AsyncMock(),
            ) as sleep:
                with self.assertRaises(QuotaWaitExceededError) as stopped:
                    asyncio.run(connector._request_with_retry(operation))
            sleep.assert_not_awaited()
            status = json.loads((root / "status.json").read_text(encoding="utf-8"))
            # The message names the limit the status records, not the shorter base limit.
            self.assertIn(f"limit {status['quota_wait_limit_seconds']:.1f}s", str(stopped.exception))
            self.assertEqual(status["state"], "quota_wait_exceeded")
            self.assertEqual(status["status_code"], 429)
            self.assertEqual(status["failure_stage"], "quota_wait_limit")
            self.assertEqual(
                status["quota_wait_limit_seconds"],
                5 * 60 * 60 + connector_module.FAST_RETRY_WINDOW_SECONDS,
            )
            events = [
                json.loads(line)
                for line in (root / "events.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [event["event"] for event in events],
                ["quota_wait_exceeded"],
            )

    def test_repeated_short_429s_stop_after_five_continuous_hours(self):
        class QuotaError(Exception):
            status_code = 429
            response = SimpleNamespace(
                status_code=429,
                headers={"retry-after": "60"},
            )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            connector = bare_connector("cliproxy-anthropic", {}, None)
            connector.telemetry = RunTelemetry(
                status_file=root / "status.json",
                event_log_file=root / "events.jsonl",
                run_id="continuous-quota-test",
                model="proxy-alias",
                provider="cliproxy-anthropic",
            )
            calls = 0

            async def operation():
                nonlocal calls
                calls += 1
                raise QuotaError()

            with (
                mock.patch.object(
                    connector,
                    "_monotonic",
                    side_effect=[
                        100.0,
                        100.0
                        + 5 * 60 * 60
                        + connector_module.FAST_RETRY_WINDOW_SECONDS
                        + 1,
                    ],
                ),
                mock.patch.object(
                    asyncio,
                    "sleep",
                    new=mock.AsyncMock(),
                ) as sleep,
                mock.patch.object(connector_module.random, "uniform", return_value=0),
            ):
                with self.assertRaises(QuotaWaitExceededError):
                    asyncio.run(connector._request_with_retry(operation))
            self.assertEqual(calls, 2)
            sleep.assert_awaited_once_with(60.0)
            status = json.loads((root / "status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["state"], "quota_wait_exceeded")
            # The 60 second reset was not too late: the continuous wait ran out.
            self.assertEqual(status["reason"], "continuous quota wait reached the configured limit")
            self.assertGreaterEqual(
                status["quota_wait_seconds"],
                status["quota_wait_limit_seconds"],
            )
            events = [
                json.loads(line)
                for line in (root / "events.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [event["event"] for event in events],
                ["quota_cooldown", "quota_wait_exceeded"],
            )

    def test_429_switches_to_hourly_probes_after_five_minutes(self):
        class QuotaError(Exception):
            status_code = 429
            response = SimpleNamespace(
                status_code=429,
                headers={"retry-after": "60"},
            )

        connector = bare_connector("cliproxy-gemini", {}, None)
        calls = 0

        async def operation():
            nonlocal calls
            calls += 1
            if calls <= 2:
                raise QuotaError()
            return "ok"

        with (
            mock.patch.object(
                connector,
                "_monotonic",
                side_effect=[100.0, 400.0, 401.0],
            ),
            mock.patch.object(asyncio, "sleep", new=mock.AsyncMock()) as sleep,
            mock.patch.object(connector_module.random, "uniform", return_value=0),
        ):
            self.assertEqual(
                asyncio.run(connector._request_with_retry(operation)),
                "ok",
            )
        self.assertEqual(calls, 3)
        self.assertEqual(
            [call.args[0] for call in sleep.await_args_list],
            [60.0, 60 * 60],
        )

    def test_429_uses_exponential_backoff_during_first_five_minutes(self):
        class QuotaError(Exception):
            status_code = 429
            response = SimpleNamespace(status_code=429, headers={})

        connector = bare_connector("cliproxy-gemini", {}, None)
        calls = 0

        async def operation():
            nonlocal calls
            calls += 1
            if calls <= 4:
                raise QuotaError()
            return "ok"

        with (
            mock.patch.object(
                connector,
                "_monotonic",
                side_effect=[100.0, 101.0, 103.0, 107.0, 115.0],
            ),
            mock.patch.object(asyncio, "sleep", new=mock.AsyncMock()) as sleep,
            mock.patch.object(connector_module.random, "uniform", return_value=0),
        ):
            self.assertEqual(
                asyncio.run(connector._request_with_retry(operation)),
                "ok",
            )
        self.assertEqual(calls, 5)
        self.assertEqual(
            [call.args[0] for call in sleep.await_args_list],
            [1, 2, 4, 8],
        )

    def test_refusals_count_in_the_recent_call_rate(self):
        # A refusal settles its call, so a run of refusals still gives the ETA a rate.
        connector = bare_connector("cliproxy-anthropic", {}, None)
        replies = iter([ProviderRefusalError("cyber", 400), ProviderRefusalError("cyber", 400), "ok"])

        async def operation():
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return reply

        for _ in range(2):
            with self.assertRaises(ProviderRefusalError):
                asyncio.run(connector._request_with_retry(operation))
        self.assertIsNotNone(connector.recent_calls_per_second())
        self.assertEqual(asyncio.run(connector._request_with_retry(operation)), "ok")
        self.assertEqual(len(connector._completion_times), 3)

    def test_recent_call_rate_becomes_zero_after_five_idle_minutes(self):
        connector = bare_connector("cliproxy-anthropic", {}, None)
        connector._completion_times.extend([100.0, 101.0])
        with mock.patch.object(connector_module.time, "time", return_value=401.0):
            self.assertEqual(connector.recent_calls_per_second(), 0.0)

    def test_transient_retries_are_bounded(self):
        class ServerError(Exception):
            status_code = 500
            response = SimpleNamespace(status_code=500, headers={})

        connector = bare_connector("cliproxy-gemini", {"max_retries": 2}, None)
        calls = 0

        async def operation():
            nonlocal calls
            calls += 1
            raise ServerError()

        with (
            mock.patch.object(asyncio, "sleep", new=mock.AsyncMock()),
            mock.patch.object(connector_module.random, "uniform", return_value=0),
        ):
            with self.assertRaises(ServerError):
                asyncio.run(connector._request_with_retry(operation))
        self.assertEqual(calls, 3)

    def test_cliproxy_503_waits_through_outage_and_uses_slow_probe_interval(self):
        class ServerError(Exception):
            status_code = 503
            response = SimpleNamespace(status_code=503, headers={})

        connector = bare_connector(
            "cliproxy-gemini",
            {
                "max_retries": 0,
            },
            None,
        )
        calls = 0

        async def operation():
            nonlocal calls
            calls += 1
            if calls <= 3:
                raise ServerError()
            return "ok"

        with (
            mock.patch.object(
                connector,
                "_monotonic",
                side_effect=[100.0, 200.0, 401.0, 402.0],
            ),
            mock.patch.object(asyncio, "sleep", new=mock.AsyncMock()) as sleep,
            mock.patch.object(connector_module.random, "uniform", return_value=0),
        ):
            self.assertEqual(
                asyncio.run(connector._request_with_retry(operation)),
                "ok",
            )
        self.assertEqual(calls, 4)
        self.assertEqual(
            [call.args[0] for call in sleep.await_args_list],
            [1, 2, 60 * 60],
        )

    def test_cliproxy_503_stops_after_service_wait_limit(self):
        class ServerError(Exception):
            status_code = 503
            response = SimpleNamespace(status_code=503, headers={})

        connector = bare_connector(
            "cliproxy-gemini",
            {"max_retries": 0},
            None,
        )
        calls = 0

        async def operation():
            nonlocal calls
            calls += 1
            raise ServerError()

        with (
            mock.patch.object(connector_module, "MAX_WAIT_SECONDS", 10),
            mock.patch.object(
                connector,
                "_monotonic",
                side_effect=[100.0, 111.0],
            ),
            mock.patch.object(asyncio, "sleep", new=mock.AsyncMock()) as sleep,
            mock.patch.object(connector_module.random, "uniform", return_value=0),
        ):
            with self.assertRaises(ServiceUnavailableWaitExceededError):
                asyncio.run(connector._request_with_retry(operation))
        self.assertEqual(calls, 2)
        sleep.assert_awaited_once_with(1)

    def test_http_408_is_retried(self):
        connector = bare_connector(
            "cliproxy-openai-responses",
            {"max_retries": 1},
            None,
        )
        calls = 0

        async def operation():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise APIStatusError(
                    "stream disconnected before response.completed",
                    response=httpx.Response(
                        408,
                        request=httpx.Request(
                            "POST",
                            "http://127.0.0.1:8317/v1/responses",
                        ),
                    ),
                    body={
                        "error": {
                            "message": "stream disconnected before response.completed",
                        }
                    },
                )
            return "ok"

        with (
            mock.patch.object(asyncio, "sleep", new=mock.AsyncMock()) as sleep,
            mock.patch.object(connector_module.random, "uniform", return_value=0),
        ):
            self.assertEqual(
                asyncio.run(connector._request_with_retry(operation)),
                "ok",
            )
        self.assertEqual(calls, 2)
        sleep.assert_awaited_once_with(1)

    def test_proxy_auth_unavailable_uses_the_service_wait(self):
        class ProxyAuthUnavailable(Exception):
            status_code = 503
            response = SimpleNamespace(status_code=503, headers={})

        connector = bare_connector(
            "cliproxy-openai-responses",
            {"max_retries": 1},
            None,
        )
        calls = 0

        async def operation():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise ProxyAuthUnavailable(
                    "auth_unavailable: no auth available "
                    "(providers=codex, model=nolima-codex-gpt-5.6-terra)"
                )
            return "ok"

        with (
            mock.patch.object(asyncio, "sleep", new=mock.AsyncMock()) as sleep,
            mock.patch.object(connector_module.random, "uniform", return_value=0),
        ):
            self.assertEqual(
                asyncio.run(connector._request_with_retry(operation)),
                "ok",
            )
        self.assertEqual(calls, 2)
        sleep.assert_awaited_once_with(1)

    def test_httpx_503_is_retried_through_the_service_wait(self):
        connector = bare_connector(
            "cliproxy-gemini",
            {"max_retries": 0},
            None,
        )
        calls = 0

        async def operation():
            nonlocal calls
            calls += 1
            if calls == 1:
                request = httpx.Request(
                    "POST",
                    "http://127.0.0.1:8317/v1beta/models/proxy-alias:generateContent",
                )
                response = httpx.Response(
                    503,
                    request=request,
                    json={
                        "error": {
                            "message": (
                                "auth_unavailable: no auth available "
                                "(providers=antigravity, model=proxy-alias)"
                            )
                        }
                    },
                )
                raise httpx.HTTPStatusError(
                    "Server error '503 Service Unavailable'",
                    request=request,
                    response=response,
                )
            return "ok"

        with (
            mock.patch.object(asyncio, "sleep", new=mock.AsyncMock()) as sleep,
            mock.patch.object(connector_module.random, "uniform", return_value=0),
        ):
            self.assertEqual(
                asyncio.run(connector._request_with_retry(operation)),
                "ok",
            )
        self.assertEqual(calls, 2)
        sleep.assert_awaited_once_with(1)

    def test_openai_sdk_timeout_is_retried(self):
        connector = bare_connector(
            "cliproxy-openai-responses",
            {"max_retries": 1},
            None,
        )
        calls = 0

        async def operation():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise APITimeoutError(
                    request=httpx.Request("POST", "http://127.0.0.1:8317/v1/responses")
                )
            return "ok"

        with (
            mock.patch.object(asyncio, "sleep", new=mock.AsyncMock()) as sleep,
            mock.patch.object(connector_module.random, "uniform", return_value=0),
        ):
            self.assertEqual(
                asyncio.run(connector._request_with_retry(operation)),
                "ok",
            )
        self.assertEqual(calls, 2)
        sleep.assert_awaited_once()

    def test_anthropic_and_httpx_transport_errors_are_retried(self):
        request = httpx.Request("POST", "http://127.0.0.1:8317/v1/messages")
        errors = (
            anthropic.APITimeoutError(request=request),
            anthropic.APIConnectionError(request=request),
            httpx.ReadError("connection reset", request=request),
            httpx.WriteError("broken pipe", request=request),
            httpx.RemoteProtocolError("peer closed connection", request=request),
        )
        for error in errors:
            with self.subTest(type(error).__name__):
                connector = bare_connector("cliproxy-anthropic", {"max_retries": 1}, None)
                operation = mock.AsyncMock(side_effect=[error, "ok"])
                with (
                    mock.patch.object(asyncio, "sleep", new=mock.AsyncMock()) as sleep,
                    mock.patch.object(connector_module.random, "uniform", return_value=0),
                ):
                    self.assertEqual(
                        asyncio.run(connector._request_with_retry(operation)),
                        "ok",
                    )
                self.assertEqual(operation.await_count, 2)
                sleep.assert_awaited_once_with(1)

    def test_quota_and_outage_waits_leave_the_transient_retries_unused(self):
        def status_error(status):
            error = Exception(f"HTTP {status}")
            error.status_code = status
            error.response = SimpleNamespace(status_code=status, headers={"retry-after": "1"})
            return error

        failures = [status_error(429)] * 6 + [status_error(503)] * 2 + [status_error(500)]
        connector = bare_connector("cliproxy-gemini", {"max_retries": 1}, None)
        calls = 0

        async def operation():
            nonlocal calls
            calls += 1
            if calls <= len(failures):
                raise failures[calls - 1]
            return "ok"

        with (
            mock.patch.object(asyncio, "sleep", new=mock.AsyncMock()) as sleep,
            mock.patch.object(connector_module.random, "uniform", return_value=0),
        ):
            self.assertEqual(asyncio.run(connector._request_with_retry(operation)), "ok")
        self.assertEqual(calls, len(failures) + 1)
        # Each kind of wait backs off on its own count, which the advertised second never
        # shortens; the one 500 is the first transient retry.
        self.assertEqual(
            [call.args[0] for call in sleep.await_args_list], [1, 2, 4, 8, 16, 32, 1, 2, 1]
        )

    def test_an_advertised_wait_never_shortens_the_backoff(self):
        past = format_datetime(dt.datetime(2020, 1, 1, tzinfo=dt.UTC), usegmt=True)
        for headers in (
            {"retry-after": "0"},
            {"retry-after": "-1"},
            {"retry-after": "nan"},
            {"retry-after": "inf"},
            {"retry-after": "1e400"},
            {"retry-after": past},
            {"retry-after-ms": "0"},
            {"retry-after-ms": "inf"},
            {"x-ratelimit-reset-requests": "0s"},
        ):
            for status in (429, 503):
                with self.subTest(headers=headers, status=status):
                    error = Exception(f"HTTP {status}")
                    error.status_code = status
                    error.response = SimpleNamespace(status_code=status, headers=headers)
                    connector = bare_connector("cliproxy-gemini", {}, None)
                    operation = mock.AsyncMock(side_effect=[error, error, error, "ok"])
                    with (
                        mock.patch.object(asyncio, "sleep", new=mock.AsyncMock()) as sleep,
                        mock.patch.object(connector_module.random, "uniform", return_value=0),
                    ):
                        self.assertEqual(asyncio.run(connector._request_with_retry(operation)), "ok")
                    self.assertEqual([call.args[0] for call in sleep.await_args_list], [1, 2, 4])

    def test_the_later_of_the_request_and_token_resets_counts(self):
        resets = {"x-ratelimit-reset-requests": "1s", "x-ratelimit-reset-tokens": "30s"}
        self.assertEqual(CLIProxyConnector._retry_after_seconds(resets), 30)
        self.assertEqual(CLIProxyConnector._retry_after_seconds({**resets, "retry-after": "5"}), 5)

    def test_retry_after_ignores_a_value_that_is_not_finite(self):
        now = dt.datetime(2027, 1, 1, tzinfo=dt.UTC).timestamp()
        with mock.patch.object(connector_module.time, "time", return_value=now):
            for value in ("inf", "-inf", "Infinity", "nan", "1e400", "9" * 400, "9" * 400 + "s"):
                with self.subTest(value[:12]):
                    self.assertIsNone(CLIProxyConnector._retry_after_seconds({"retry-after": value}))
            for value in ("inf", "nan"):
                with self.subTest(milliseconds=value):
                    self.assertIsNone(CLIProxyConnector._retry_after_seconds({"retry-after-ms": value}))
            # A Unix time in milliseconds is read as one.
            self.assertEqual(
                CLIProxyConnector._retry_after_seconds({"retry-after": str(int((now + 60) * 1000))}),
                60,
            )

    def test_a_telemetry_error_after_a_reply_is_not_retried(self):
        # The reply is in hand, so an error from recording it is not a provider failure.
        connector = bare_connector("cliproxy-gemini", {"max_retries": 5}, None)
        operation = mock.AsyncMock(return_value="ok")
        with (
            mock.patch.object(connector, "_end_wait_episodes", side_effect=TimeoutError("status file")),
            mock.patch.object(asyncio, "sleep", new=mock.AsyncMock()) as sleep,
            self.assertRaises(TimeoutError),
        ):
            asyncio.run(connector._request_with_retry(operation))
        self.assertEqual(operation.await_count, 1)
        sleep.assert_not_awaited()

    def test_provider_concurrency_must_be_a_positive_integer(self):
        for value in ("0", "-1", "abc", "1.5", ""):
            with (
                self.subTest(value),
                mock.patch.dict(os.environ, {"NOLIMA_PROVIDER_CONCURRENCY": value}),
                self.assertRaisesRegex(ValueError, "NOLIMA_PROVIDER_CONCURRENCY must be a positive integer"),
            ):
                connector_module._provider_concurrency()
        with mock.patch.dict(os.environ, {"NOLIMA_PROVIDER_CONCURRENCY": "4"}):
            self.assertEqual(connector_module._provider_concurrency(), 4)
        with mock.patch.dict(os.environ):
            os.environ.pop("NOLIMA_PROVIDER_CONCURRENCY", None)
            self.assertEqual(connector_module._provider_concurrency(), 3)

    def test_retry_after_reads_numbers_dates_and_durations(self):
        now = dt.datetime(2027, 1, 1, tzinfo=dt.UTC).timestamp()
        cases = {
            "120": 120,
            str(int(now) + 90): 90,
            "1m30s": 90,
            "250ms": 0.25,
            "2h": 7200,
            "in 5m": None,
            "soon": None,
            dt.datetime.fromtimestamp(now + 600, dt.UTC).isoformat(): 600,
        }
        for month in range(1, 13):
            reset = dt.datetime(2027, month, 21, 7, 28, tzinfo=dt.UTC)
            # An HTTP-date in March, May or September holds "21 m" or "21 s".
            cases[format_datetime(reset, usegmt=True)] = reset.timestamp() - now
        with mock.patch.object(connector_module.time, "time", return_value=now):
            for value, expected in cases.items():
                with self.subTest(value):
                    self.assertEqual(
                        CLIProxyConnector._retry_after_seconds({"Retry-After": value}),
                        expected,
                    )

    def test_empty_success_is_fatal_without_retry(self):
        for value in (None, "", " \n"):
            with self.assertRaises(EmptyResponseError):
                require_nonempty_response(value, "provider")

    def test_empty_response_retries_are_bounded(self):
        connector = bare_connector(
            "cliproxy-anthropic",
            {"empty_response_retries": 2},
            None,
        )
        calls = 0

        async def operation():
            nonlocal calls
            calls += 1
            if calls < 3:
                raise EmptyResponseError("empty")
            return "ok"

        with (
            mock.patch.object(asyncio, "sleep", new=mock.AsyncMock()) as sleep,
            mock.patch.object(connector_module.random, "uniform", return_value=0),
        ):
            self.assertEqual(
                asyncio.run(connector._request_with_retry(operation)),
                "ok",
            )
        self.assertEqual(calls, 3)
        self.assertEqual(
            [call.args[0] for call in sleep.await_args_list],
            [1, 2],
        )

    def test_cliproxy_anthropic_empty_text_retries_before_returning(self):
        calls = 0

        async def create(**kwargs):
            nonlocal calls
            calls += 1
            usage = SimpleNamespace(
                input_tokens=10,
                output_tokens=5,
                cache_creation_input_tokens=0,
                cache_read_input_tokens=0,
            )
            return SimpleNamespace(
                content=(
                    []
                    if calls == 1
                    else [SimpleNamespace(type="text", text="Yuki")]
                ),
                usage=usage,
                stop_reason="end_turn",
                model="claude-opus-5",
            )

        connector = bare_connector(
            "cliproxy-anthropic",
            {"empty_response_retries": 1, "max_retries": 0},
            SimpleNamespace(messages=SimpleNamespace(create=create)),
        )
        with (
            mock.patch.object(asyncio, "sleep", new=mock.AsyncMock()) as sleep,
            mock.patch.object(connector_module.random, "uniform", return_value=0),
        ):
            result = asyncio.run(
                connector.generate_response(
                    system_prompt="",
                    user_prompt="benchmark prompt",
                    max_tokens=192,
                    add_default_system_prompt=True,
                )
            )
        self.assertEqual(result["response"], "Yuki")
        self.assertEqual(calls, 2)
        sleep.assert_awaited_once_with(1)

    def test_local_http_stress_closes_transport_and_bounds_file_descriptors(self):
        if not Path("/proc/self/fd").is_dir():
            self.skipTest("file descriptor probe requires /proc")

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                size = int(self.headers.get("content-length", "0"))
                self.rfile.read(size)
                payload = json.dumps(
                    {
                        "candidates": [
                            {
                                "content": {"parts": [{"text": "Yuki"}]},
                                "finishReason": "STOP",
                            }
                        ],
                        "usageMetadata": {
                            "promptTokenCount": 10,
                            "candidatesTokenCount": 1,
                            "totalTokenCount": 11,
                        },
                        "modelVersion": "fake-gemini",
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format, *args):
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        baseline = len(list(Path("/proc/self/fd").iterdir()))

        async def exercise():
            client = httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{server.server_port}",
                trust_env=False,
                limits=httpx.Limits(max_connections=12, max_keepalive_connections=12),
            )
            connector = bare_connector(
                "cliproxy-gemini",
                {"max_retries": 0},
                client,
            )
            responses = await asyncio.gather(
                *[
                    connector.generate_response(
                        system_prompt="",
                        user_prompt=f"prompt-{index}",
                        max_tokens=192,
                        add_default_system_prompt=True,
                    )
                    for index in range(200)
                ]
            )
            await connector.aclose()
            return responses

        try:
            with (
                mock.patch.dict(os.environ, {"NOLIMA_PROVIDER_CONCURRENCY": "12"}),
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always")
                responses = asyncio.run(exercise())
                gc.collect()
            self.assertTrue(all(item["response"] == "Yuki" for item in responses))
            # The stub server's threads close their sockets just after the client does.
            deadline = time.monotonic() + 5
            after = len(list(Path("/proc/self/fd").iterdir()))
            while after > baseline + 4 and time.monotonic() < deadline:
                time.sleep(0.05)
                after = len(list(Path("/proc/self/fd").iterdir()))
            self.assertLessEqual(after, baseline + 4)
            warning_text = "\n".join(str(item.message) for item in caught)
            self.assertNotIn("Event loop is closed", warning_text)
            self.assertNotIn("unclosed", warning_text.lower())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


RESPONSES_REPLY = {
    "id": "resp_1",
    "object": "response",
    "created_at": 0,
    "model": "resolved-model",
    "status": "completed",
    "output": [
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": " Yuki ", "annotations": []}],
        }
    ],
    "parallel_tool_calls": False,
    "tool_choice": "auto",
    "tools": [],
    "usage": {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
        "input_tokens_details": {"cached_tokens": 2},
        "output_tokens_details": {"reasoning_tokens": 1},
    },
}
MESSAGES_REPLY = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "resolved-model",
    "content": [
        {"type": "thinking", "thinking": "hidden", "signature": "signature"},
        {"type": "text", "text": "Yuki"},
    ],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_creation_input_tokens": 3,
        "cache_read_input_tokens": 2,
    },
}
GENERATE_REPLY = {
    "modelVersion": "resolved-model",
    "candidates": [
        {
            "finishReason": "STOP",
            "content": {"parts": [{"text": "hidden", "thought": True}, {"text": "Yuki"}]},
        }
    ],
    "usageMetadata": {
        "promptTokenCount": 10,
        "candidatesTokenCount": 5,
        "thoughtsTokenCount": 2,
        "totalTokenCount": 17,
        "cachedContentTokenCount": 1,
    },
}
REPLIES = {
    "cliproxy-openai-responses": RESPONSES_REPLY,
    "cliproxy-anthropic": MESSAGES_REPLY,
    "cliproxy-gemini": GENERATE_REPLY,
}


class CharacterEncoding:
    def encode(self, text):
        return [ord(character) for character in text]

    def decode(self, tokens):
        return "".join(chr(token) for token in tokens)


class StubProxy:
    """Answer from a list of (status, body[, headers]) replies, repeating the last, and record requests."""

    def __init__(self):
        self.replies = []
        self.requests = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.answer(None)

            def do_POST(self):
                self.answer(json.loads(self.rfile.read(int(self.headers["content-length"]))))

            def answer(self, body):
                stub.requests.append(
                    SimpleNamespace(path=self.path, headers=self.headers, body=body)
                )
                status, reply, *headers = stub.replies.pop(0) if len(stub.replies) > 1 else stub.replies[0]
                # Bytes are sent as they are, for a body that is not JSON.
                raw = reply if isinstance(reply, bytes) else json.dumps(reply).encode("utf-8")
                self.send_response(status)
                for name, value in (headers[0] if headers else {}).items():
                    self.send_header(name, value)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class CLIProxyAdapterTests(unittest.TestCase):
    def setUp(self):
        self.proxy = StubProxy()
        self.addCleanup(self.proxy.close)
        for patcher in (
            mock.patch("asyncio.sleep", mock.AsyncMock()),
            mock.patch.object(
                async_api_connector.tiktoken, "get_encoding", return_value=CharacterEncoding()
            ),
            mock.patch.object(async_api_connector.AutoTokenizer, "from_pretrained"),
            mock.patch.dict(os.environ, {"NO_PROXY": "127.0.0.1"}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def connector(self, provider, **config):
        return CLIProxyConnector(
            api_provider=provider,
            model="proxy/alias",
            api_key="local-key",
            api_url=self.proxy.url,
            system_prompt="System text",
            tokenizer_type="tiktoken",
            tokenizer_model="fixture",
            timeout=5,
            **config,
        )

    def generate(self, provider, *replies, max_tokens=192, **config):
        self.proxy.replies = list(replies)
        async def send():
            connector = self.connector(provider, **config)
            try:
                return await connector.generate_response(
                    system_prompt="", user_prompt="Who?", max_tokens=max_tokens,
                    temperature=0.0, top_p=1.0,
                )
            finally:
                await connector.aclose()

        return asyncio.run(send())

    def test_responses_adapter_sends_a_native_request(self):
        result = self.generate(
            "cliproxy-openai-responses", (200, RESPONSES_REPLY), effort="low"
        )
        request = self.proxy.requests[0]
        self.assertEqual(request.path, "/v1/responses")
        self.assertEqual(request.headers["authorization"], "Bearer local-key")
        self.assertEqual(
            request.body,
            {
                "model": "proxy/alias",
                "instructions": "System text",
                "input": "Who?",
                "max_output_tokens": 192,
                "store": False,
                "reasoning": {"effort": "low"},
            },
        )
        self.assertEqual(
            result,
            {
                "response": "Yuki",
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "finish_reason": "completed",
                "cached_tokens": 2,
                "reasoning_tokens": 1,
                "resolved_model": "resolved-model",
            },
        )

    def test_responses_adapter_reports_why_a_response_stopped_early(self):
        incomplete = {
            **RESPONSES_REPLY,
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
        }
        result = self.generate("cliproxy-openai-responses", (200, incomplete))
        self.assertEqual(result["finish_reason"], "max_output_tokens")

    def test_anthropic_adapter_sends_a_native_request(self):
        result = self.generate("cliproxy-anthropic", (200, MESSAGES_REPLY))
        request = self.proxy.requests[0]
        self.assertEqual(request.path, "/v1/messages")
        self.assertEqual(request.headers["x-api-key"], "local-key")
        self.assertEqual(
            request.body,
            {
                "model": "proxy/alias",
                "system": "System text",
                "messages": [{"role": "user", "content": "Who?"}],
                "max_tokens": 192,
                "temperature": 0.0,
                "top_p": 1.0,
            },
        )
        self.assertEqual(
            result,
            {
                "response": "Yuki",
                "prompt_tokens": 15,
                "completion_tokens": 5,
                "total_tokens": 20,
                "finish_reason": "end_turn",
                "cached_tokens": 2,
                "cache_creation_tokens": 3,
                "resolved_model": "resolved-model",
            },
        )

    def test_anthropic_thinking_modes_map_to_native_fields(self):
        cases = {
            "adaptive": {"type": "adaptive"},
            "disabled": {"type": "disabled"},
            "manual": {"type": "enabled", "budget_tokens": 1024},
            "always": None,
        }
        for mode, thinking in cases.items():
            with self.subTest(mode):
                self.proxy.requests.clear()
                self.generate(
                    "cliproxy-anthropic",
                    (200, MESSAGES_REPLY),
                    max_tokens=2048,
                    thinking_mode=mode,
                    thinking_budget=1024,
                    effort="max",
                )
                body = self.proxy.requests[0].body
                self.assertEqual(body.get("thinking"), thinking)
                self.assertEqual(body["output_config"], {"effort": "max"})
                self.assertNotIn("temperature", body)
                self.assertNotIn("top_p", body)

    def test_anthropic_refusal_is_a_provider_refusal_not_an_answer(self):
        cases = {
            "no text": ({"content": []}, "cyber"),
            # A refusal can cut an answer short; the partial text is still not an answer.
            "partial text": ({"content": [{"type": "text", "text": "Yuki"}]}, "cyber"),
            "no category": ({"content": [], "stop_details": None}, "unspecified"),
            "malformed category": ({"content": [], "stop_details": {"category": "Cyber Stuff"}}, "unspecified"),
        }
        for label, (fields, category) in cases.items():
            with self.subTest(label):
                self.proxy.requests.clear()
                refusal = {
                    **MESSAGES_REPLY,
                    "stop_reason": "refusal",
                    "stop_details": {"type": "refusal", "category": "cyber"},
                    **fields,
                }
                with self.assertRaises(ProviderRefusalError) as caught:
                    self.generate("cliproxy-anthropic", (200, refusal), (200, MESSAGES_REPLY))
                self.assertEqual((caught.exception.status_code, caught.exception.category), (200, category))
                self.assertEqual(len(self.proxy.requests), 1)

    def test_cliproxy_refusal_error_is_a_provider_refusal_and_is_not_retried(self):
        # CLIProxyAPI 8.0.56 and later answer a refused non-streaming Claude request with HTTP 400.
        messages = {
            "claude refusal (cyber): This request triggered restrictions on violative cyber content.": "cyber",
            "claude refusal (cyber)": "cyber",
            "claude refusal: blocked under the usage policy": "unspecified",
            "claude refusal": "unspecified",
            "claude refusal (cyber): see section (a): it applies": "cyber",
            # The proxy lowercases and trims a category but keeps its characters, so any
            # category is a refusal; one outside the recorded form is recorded as unspecified.
            "claude refusal (violent extremism): blocked": "unspecified",
            "claude refusal (cbrn.bio)": "unspecified",
            "claude refusal (2fa): blocked": "unspecified",
            "claude refusal (a (b)): blocked": "unspecified",
        }
        for message, category in messages.items():
            with self.subTest(message):
                self.proxy.requests.clear()
                body = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
                with self.assertRaises(ProviderRefusalError) as caught:
                    self.generate("cliproxy-anthropic", (400, body), (200, MESSAGES_REPLY))
                self.assertEqual((caught.exception.status_code, caught.exception.category), (400, category))
                self.assertEqual(len(self.proxy.requests), 1)

    def test_other_bad_requests_still_stop_the_run(self):
        for message in (
            "max_tokens: too large",
            "prompt mentions a claude refusalist",
            "claude refusal (cyber) was quoted in the prompt",
        ):
            with self.subTest(message):
                self.proxy.requests.clear()
                body = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
                with self.assertRaises(anthropic.BadRequestError) as caught:
                    self.generate("cliproxy-anthropic", (400, body), (200, MESSAGES_REPLY))
                self.assertNotIsInstance(caught.exception, ProviderRefusalError)
                self.assertEqual(len(self.proxy.requests), 1)

    def test_a_failed_request_logs_no_provider_text(self):
        # A provider error can quote the request, so the status and events keep only its class,
        # HTTP status and stage.
        marker = "PROMPT-MARKER-7F3A"
        body = {"type": "error", "error": {"type": "invalid_request_error", "message": f"bad input near {marker}"}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(anthropic.BadRequestError):
                self.generate(
                    "cliproxy-anthropic", (400, body),
                    status_file=str(root / "status.json"), event_log_file=str(root / "events.jsonl"),
                    run_id="failure-test",
                )
            status = (root / "status.json").read_text(encoding="utf-8")
            events = (root / "events.jsonl").read_text(encoding="utf-8")
            self.assertNotIn(marker, status + events)
            failed = [json.loads(line) for line in events.splitlines() if '"provider_failed"' in line]
            self.assertEqual(len(failed), 1)
            self.assertEqual(
                {key: failed[0].get(key) for key in ("error_type", "status_code", "failure_stage")},
                {"error_type": "BadRequestError", "status_code": 400, "failure_stage": "provider_request"},
            )
        # A value read from a malformed reply is kept out too, in the error as in the logs.
        malformed = {**GENERATE_REPLY, "usageMetadata": {**GENERATE_REPLY["usageMetadata"], "promptTokenCount": marker}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.proxy.requests.clear()
            with self.assertRaises(connector_module.UnreadableResponseError) as caught:
                self.generate(
                    "cliproxy-gemini", (200, malformed),
                    status_file=str(root / "status.json"), event_log_file=str(root / "events.jsonl"),
                    run_id="failure-test",
                )
            self.assertEqual(len(self.proxy.requests), 3)
            logs = (root / "status.json").read_text(encoding="utf-8") + (root / "events.jsonl").read_text(encoding="utf-8")
            self.assertNotIn(marker, logs + str(caught.exception))
            self.assertIn('"error_type":"UnreadableResponseError"', logs)

    def test_a_queued_request_waits_out_another_requests_retry_after(self):
        # The proxy's Retry-After covers the connector, not only the request it answered, so a
        # queued request may not go out inside it, and its answer cannot end that wait early.
        class QuotaError(Exception):
            status_code = 429
            response = SimpleNamespace(status_code=429, headers={"retry-after": "60"})

        connector = bare_connector("cliproxy-gemini", {"max_retries": 0}, None)
        clock = [0.0]
        sent = []
        replies = {"first": [QuotaError(), "first"], "second": ["second"]}
        answers, started = [], []

        def operation(name):
            async def send():
                sent.append((name, clock[0]))
                reply = replies[name].pop(0)
                if isinstance(reply, Exception):
                    raise reply
                return reply
            return send

        async def sleep(delay):
            # The second request is sent while the first sleeps through its Retry-After.
            wake = clock[0] + delay
            if not started:
                started.append(True)
                answers.append(await connector._request_with_retry(operation("second")))
            clock[0] = max(clock[0], wake)

        with (
            mock.patch.object(connector, "_monotonic", side_effect=lambda: clock[0]),
            mock.patch.object(connector_module.asyncio, "sleep", side_effect=sleep),
            mock.patch.object(connector_module.random, "uniform", return_value=0),
        ):
            self.assertEqual(asyncio.run(connector._request_with_retry(operation("first"))), "first")
        self.assertEqual(answers, ["second"])
        self.assertEqual(sent[0], ("first", 0.0))
        self.assertGreaterEqual(min(time for name, time in sent[1:]), 60.0)
        self.assertEqual(connector._wait_episodes, {})

    def test_a_wait_another_request_extends_holds_the_sleeper_too(self):
        class QuotaError(Exception):
            status_code = 429
            response = SimpleNamespace(status_code=429, headers={"retry-after": "60"})

        connector = bare_connector("cliproxy-gemini", {"max_retries": 0}, None)
        clock = [0.0]
        sent = []
        replies = [QuotaError(), "answer"]

        async def operation():
            sent.append(clock[0])
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        async def wait(*args):
            # While this request sleeps to 60, another one's reply moves the end to 120.
            connector._resume_at = 120.0
            clock[0] = 60.0
            return 60.0

        async def sleep(delay):
            clock[0] += delay

        with (
            mock.patch.object(connector, "_monotonic", side_effect=lambda: clock[0]),
            mock.patch.object(connector, "_wait", side_effect=wait),
            mock.patch.object(connector_module.asyncio, "sleep", side_effect=sleep),
        ):
            self.assertEqual(asyncio.run(connector._request_with_retry(operation)), "answer")
        self.assertEqual(sent, [0.0, 120.0])

    def test_ending_a_wait_episode_clears_resume_deadline_for_new_requests(self):
        connector = bare_connector("cliproxy-gemini", {"max_retries": 0}, None)
        clock = [10.0]
        connector._wait_episodes["quota"] = (0.0, 0.0)
        connector._resume_at = 300.0
        slept = []

        async def sleep(delay):
            slept.append(delay)
            clock[0] += delay

        async def ok():
            return "ok"

        with (
            mock.patch.object(connector, "_monotonic", side_effect=lambda: clock[0]),
            mock.patch.object(connector_module.asyncio, "sleep", side_effect=sleep),
        ):
            connector._end_wait_episodes()
            self.assertEqual(connector._resume_at, 0.0)
            self.assertEqual(asyncio.run(connector._request_with_retry(ok)), "ok")
        self.assertEqual(slept, [])

    def test_a_refusal_ends_the_wait_it_follows(self):
        # A refusal is a reply, so a later 429 or 503 starts a new wait instead of
        # inheriting the time already spent.
        refusal_200 = {**MESSAGES_REPLY, "content": [], "stop_reason": "refusal"}
        refusal_400 = {"type": "error", "error": {"type": "invalid_request_error", "message": "claude refusal (cyber)"}}
        for wait_status in (429, 503):
            for refusal in ((200, refusal_200), (400, refusal_400)):
                with self.subTest(wait=wait_status, refusal=refusal[0]):
                    connector = self.connector("cliproxy-anthropic")
                    self.proxy.replies = [(wait_status, {"error": {"message": "wait"}}), refusal]

                    async def call(connector):
                        try:
                            await connector.generate_response(
                                system_prompt="", user_prompt="Who?", max_tokens=192,
                                temperature=0.0, top_p=1.0,
                            )
                        finally:
                            await connector.aclose()

                    with self.assertRaises(ProviderRefusalError):
                        asyncio.run(call(connector))
                    self.assertEqual(connector._wait_episodes, {})

    def test_a_refusal_with_partial_text_is_still_a_refusal(self):
        message = RESPONSES_REPLY["output"][0]
        partial = {"type": "output_text", "text": "Yuki", "annotations": []}
        refused = {"type": "refusal", "refusal": "I can't help with that."}
        cases = {
            "responses text and refusal": (
                "cliproxy-openai-responses",
                {**RESPONSES_REPLY, "output": [{**message, "content": [partial, refused]}]},
                "refusal",
            ),
            "responses partial content filter": (
                "cliproxy-openai-responses",
                {
                    **RESPONSES_REPLY,
                    "status": "incomplete",
                    "incomplete_details": {"reason": "content_filter"},
                    "output": [{**message, "content": [partial]}],
                },
                "content_filter",
            ),
            "gemini partial safety stop": (
                "cliproxy-gemini",
                {**GENERATE_REPLY, "candidates": [{"finishReason": "SAFETY", "content": {"parts": [{"text": "Yuki"}]}}]},
                "safety",
            ),
            "gemini partial recitation stop": (
                "cliproxy-gemini",
                {**GENERATE_REPLY, "candidates": [{"finishReason": "RECITATION", "content": {"parts": [{"text": "Yuki"}]}}]},
                "recitation",
            ),
            "gemini partial escalation filter": (
                "cliproxy-gemini",
                {**GENERATE_REPLY, "candidates": [{"finishReason": "ESCALATION", "content": {"parts": [{"text": "Yuki"}]}}]},
                "escalation",
            ),
        }
        for label, (provider, reply, category) in cases.items():
            with self.subTest(label):
                self.proxy.requests.clear()
                with self.assertRaises(ProviderRefusalError) as caught:
                    self.generate(provider, (200, reply))
                self.assertEqual(caught.exception.category, category)
                self.assertEqual(len(self.proxy.requests), 1)

    def test_only_a_message_that_starts_with_the_refusal_marker_is_a_refusal(self):
        quoted = "invalid model 'claude refusal (cyber)': model not found"
        for provider in ("cliproxy-anthropic", "cliproxy-openai-responses"):
            with self.subTest(provider=provider, message=quoted):
                body = {"type": "error", "error": {"type": "invalid_request_error", "message": quoted}}
                with self.assertRaises((anthropic.BadRequestError, openai.BadRequestError)) as caught:
                    self.generate(provider, (400, body))
                self.assertNotIsInstance(caught.exception, ProviderRefusalError)
            # The OpenAI client keeps only the inner error object; a real refusal is still found.
            with self.subTest(provider=provider, message="refusal"):
                body = {"type": "error", "error": {"type": "invalid_request_error", "message": "claude refusal (cyber): blocked"}}
                with self.assertRaises(ProviderRefusalError) as caught:
                    self.generate(provider, (400, body))
                self.assertEqual(caught.exception.category, "cyber")

    def test_openai_and_gemini_refusals_are_provider_refusals(self):
        message = RESPONSES_REPLY["output"][0]
        refused = {"type": "refusal", "refusal": "I can't help with that."}
        cases = {
            "responses refusal block": (
                "cliproxy-openai-responses",
                {**RESPONSES_REPLY, "output": [{**message, "content": [refused]}]},
                "refusal",
            ),
            "responses content filter": (
                "cliproxy-openai-responses",
                {
                    **RESPONSES_REPLY,
                    "status": "incomplete",
                    "incomplete_details": {"reason": "content_filter"},
                    "output": [],
                },
                "content_filter",
            ),
            "gemini safety stop": (
                "cliproxy-gemini",
                {**GENERATE_REPLY, "candidates": [{"finishReason": "SAFETY"}]},
                "safety",
            ),
            "gemini recitation stop": (
                "cliproxy-gemini",
                {**GENERATE_REPLY, "candidates": [{"finishReason": "RECITATION"}]},
                "recitation",
            ),
            "gemini escalation filter": (
                "cliproxy-gemini",
                {**GENERATE_REPLY, "candidates": [{"finishReason": "ESCALATION"}]},
                "escalation",
            ),
            "gemini prompt blocked for another reason": (
                "cliproxy-gemini",
                {**GENERATE_REPLY, "candidates": [], "promptFeedback": {"blockReason": "OTHER"}},
                "other",
            ),
            "gemini blocked prompt": (
                "cliproxy-gemini",
                {**GENERATE_REPLY, "candidates": [], "promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}},
                "prohibited_content",
            ),
        }
        for label, (provider, reply, category) in cases.items():
            with self.subTest(label):
                self.proxy.requests.clear()
                with self.assertRaises(ProviderRefusalError) as caught:
                    self.generate(provider, (200, reply))
                self.assertEqual((caught.exception.status_code, caught.exception.category), (200, category))
                self.assertEqual(len(self.proxy.requests), 1)
        # A reply that is empty for no stated reason is still retried, then fails; so is one
        # whose block reason is the unused default or not a known reason.
        for feedback in ({}, {"blockReason": "BLOCK_REASON_UNSPECIFIED"}, {"blockReason": True}, {"blockReason": []}):
            with self.subTest(feedback=feedback):
                self.proxy.requests.clear()
                empty = {**GENERATE_REPLY, "candidates": [], "promptFeedback": feedback}
                with self.assertRaises(EmptyResponseError):
                    self.generate("cliproxy-gemini", (200, empty))
                self.assertEqual(len(self.proxy.requests), 3)

    def test_gemini_rejects_malformed_token_counts_before_checkpointing(self):
        for count in (-1, True, 1.9):
            reply = {**GENERATE_REPLY, "usageMetadata": {"candidatesTokenCount": count}}
            with self.subTest(count=count), self.assertRaises(connector_module.UnreadableResponseError):
                self.generate("cliproxy-gemini", (200, reply), empty_response_retries=0)

    def test_gemini_adapter_sends_a_native_request(self):
        result = self.generate(
            "cliproxy-gemini", (200, GENERATE_REPLY), thinking_level="low", sampling_controls=False
        )
        request = self.proxy.requests[0]
        self.assertEqual(request.path, "/v1beta/models/proxy%2Falias:generateContent")
        self.assertEqual(request.headers["x-goog-api-key"], "local-key")
        self.assertEqual(
            request.body,
            {
                "systemInstruction": {"parts": [{"text": "System text"}]},
                "contents": [{"role": "user", "parts": [{"text": "Who?"}]}],
                "generationConfig": {
                    "maxOutputTokens": 192,
                    "seed": 43,
                    "thinkingConfig": {"thinkingLevel": "low"},
                },
            },
        )
        self.assertEqual(
            result,
            {
                "response": "Yuki",
                "prompt_tokens": 10,
                "answer_tokens": 5,
                "completion_tokens": 7,
                "total_tokens": 17,
                "finish_reason": "stop",
                "cached_tokens": 1,
                "reasoning_tokens": 2,
                "resolved_model": "resolved-model",
            },
        )

    def test_gemini_sends_sampling_controls_unless_they_are_off(self):
        self.generate("cliproxy-gemini", (200, GENERATE_REPLY))
        config = self.proxy.requests[0].body["generationConfig"]
        self.assertEqual((config["temperature"], config["topP"]), (0.0, 1.0))

    def test_output_limit_is_left_out_unless_one_is_set(self):
        self.generate(
            "cliproxy-openai-responses", (200, RESPONSES_REPLY), max_tokens=None, effort="low"
        )
        self.assertNotIn("max_output_tokens", self.proxy.requests[-1].body)
        self.generate(
            "cliproxy-gemini",
            (200, GENERATE_REPLY),
            max_tokens=None,
            thinking_level="low",
            sampling_controls=False,
        )
        self.assertNotIn("maxOutputTokens", self.proxy.requests[-1].body["generationConfig"])

    def test_temporary_failures_are_retried(self):
        for provider, reply in REPLIES.items():
            for status in (429, 500, 503):
                with self.subTest(provider=provider, status=status):
                    self.proxy.requests.clear()
                    result = self.generate(provider, (status, {"error": "try later"}), (200, reply))
                    self.assertEqual(result["response"], "Yuki")
                    self.assertEqual(len(self.proxy.requests), 2)

    def test_permanent_failures_stop_at_the_first_request(self):
        errors = {
            "cliproxy-openai-responses": openai.BadRequestError,
            "cliproxy-anthropic": anthropic.BadRequestError,
            "cliproxy-gemini": httpx.HTTPStatusError,
        }
        for provider, error in errors.items():
            with self.subTest(provider):
                self.proxy.requests.clear()
                with self.assertRaises(error):
                    self.generate(provider, (400, {"error": "bad request"}))
                self.assertEqual(len(self.proxy.requests), 1)

    def test_empty_replies_are_retried_and_never_returned(self):
        empty = {
            "cliproxy-openai-responses": {**RESPONSES_REPLY, "output": []},
            "cliproxy-anthropic": {**MESSAGES_REPLY, "content": []},
            "cliproxy-gemini": {**GENERATE_REPLY, "candidates": []},
        }
        for provider, reply in empty.items():
            with self.subTest(provider):
                self.proxy.requests.clear()
                result = self.generate(provider, (200, reply), (200, REPLIES[provider]))
                self.assertEqual(result["response"], "Yuki")
                self.assertEqual(len(self.proxy.requests), 2)
                with self.assertRaises(EmptyResponseError):
                    self.generate(provider, (200, reply), empty_response_retries=0)

    def test_gemini_rejects_missing_usage(self):
        for usage in (None, {}, {"promptTokenCount": 4}):
            with self.subTest(usage=usage), self.assertRaises(connector_module.UnreadableResponseError):
                self.generate("cliproxy-gemini", (200, {**GENERATE_REPLY, "usageMetadata": usage}),
                              empty_response_retries=0)

    def test_an_unreadable_reply_is_retried_like_an_empty_one(self):
        # An HTTP 200 body that is not the reply it should be: a page, another JSON value, an
        # error object, or a reply without its usage.
        bodies = {
            "page": b"<html>Bad gateway</html>",
            "cut short": b'{"candidates": [',
            "not text": b'{"candidates": "\xff\xfe"}',
            "list": [],
            "text": "ok",
            "object": {},
            "error": {"error": {"message": "upstream failed", "code": 500}},
        }
        without_usage = {
            "cliproxy-openai-responses": {**RESPONSES_REPLY, "usage": None},
            "cliproxy-anthropic": {**MESSAGES_REPLY, "usage": {**MESSAGES_REPLY["usage"], "input_tokens": None}},
            "cliproxy-gemini": {**GENERATE_REPLY, "usageMetadata": {"promptTokenCount": "many"}},
        }
        for provider, good in REPLIES.items():
            for name, body in {**bodies, "usage": without_usage[provider]}.items():
                with self.subTest(provider=provider, body=name):
                    self.proxy.requests.clear()
                    result = self.generate(provider, (200, body), (200, good))
                    self.assertEqual(result["response"], "Yuki")
                    self.assertEqual(len(self.proxy.requests), 2)
                    self.proxy.requests.clear()
                    with self.assertRaises(EmptyResponseError):
                        self.generate(provider, (200, body), empty_response_retries=0)
                    self.assertEqual(len(self.proxy.requests), 1)

    def test_text_parts_are_joined_without_a_separator(self):
        # A provider may cut a reply anywhere, so a break between parts would split a name.
        split = {
            "cliproxy-anthropic": {
                **MESSAGES_REPLY,
                "content": [{"type": "text", "text": "The answer is Yu"}, {"type": "text", "text": "ki."}],
            },
            "cliproxy-gemini": {
                **GENERATE_REPLY,
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {"parts": [{"text": "The answer is Yu"}, {"text": "ki."}]},
                    }
                ],
            },
        }
        for provider, reply in split.items():
            with self.subTest(provider):
                self.assertEqual(self.generate(provider, (200, reply))["response"], "The answer is Yuki.")

    def test_blank_text_is_not_a_response(self):
        self.assertEqual(require_nonempty_response(" Yuki ", "provider"), "Yuki")
        for blank in ("", " \n\t", None, 7):
            with self.subTest(blank), self.assertRaises(EmptyResponseError):
                require_nonempty_response(blank, "provider")

    def test_every_adapter_refuses_a_remote_proxy(self):
        for provider in REPLIES:
            with self.subTest(provider), self.assertRaisesRegex(ValueError, "loopback"):
                CLIProxyConnector(
                    api_provider=provider,
                    model="alias",
                    api_key="local-key",
                    api_url="https://proxy.example.com",
                    tokenizer_type="tiktoken",
                    tokenizer_model="fixture",
                    timeout=5,
                )

    def test_clients_ignore_proxy_variables_in_the_environment(self):
        trap = StubProxy()
        self.addCleanup(trap.close)
        trap.replies = [(502, {"error": "sent through an environment proxy"})]
        variables = {
            name: trap.url
            for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
        }
        with mock.patch.dict(os.environ, {**variables, "NO_PROXY": "", "no_proxy": ""}):
            with self.subTest("doctor model listing"):
                self.proxy.replies = [(200, {"data": [{"id": "proxy/alias"}]})]
                self.assertEqual(
                    doctor_module.proxy_model_ids(self.proxy.url, "local-key"), {"proxy/alias"}
                )
            for provider, reply in REPLIES.items():
                with self.subTest(provider):
                    result = self.generate(provider, (200, reply), max_retries=0)
                    self.assertEqual(result["response"], "Yuki")
        self.assertEqual(trap.requests, [])

    def test_clients_do_not_follow_a_redirect_off_the_proxy(self):
        trap = StubProxy()
        self.addCleanup(trap.close)
        for provider, reply in REPLIES.items():
            with self.subTest(provider):
                trap.replies = [(200, reply)]
                redirect = (307, {}, {"location": f"{trap.url}/elsewhere"})
                with self.assertRaises(Exception) as caught:
                    self.generate(provider, redirect, max_retries=0)
                self.assertNotIsInstance(caught.exception, AssertionError)
                self.assertEqual(trap.requests, [])

    def test_sdk_clients_leave_retries_to_generate_response(self):
        for provider in ("cliproxy-openai-responses", "cliproxy-anthropic"):
            with self.subTest(provider):
                connector = self.connector(provider)
                self.addCleanup(asyncio.run, connector.aclose())
                self.assertEqual(connector.api.max_retries, 0)

    def test_proxy_url_must_be_a_bare_loopback_origin(self):
        for url in ("http://127.0.0.1:8317", "http://localhost:8317/", "https://[::1]:8317"):
            with self.subTest(url):
                validate_proxy_url(url)
        for url in (
            "http://192.168.1.2:8317",
            "http://example.com",
            "ftp://127.0.0.1:8317",
            "http://user:secret@127.0.0.1:8317",
            "http://127.0.0.1:8317/v1",
            "http://127.0.0.1:8317?key=secret",
            "http://127.0.0.1:8317#fragment",
            "127.0.0.1:8317",
            "",
            "http://127.0.0.1:abc",
            "http://127.0.0.1:8317:1",
            "http://127.0.0.1:99999",
            "http://127.0.0.1:8317\n",
            "http://\t127.0.0.1:8317",
            "http://127.0.0.1:8317;evil.example",
        ):
            with self.subTest(url), self.assertRaises(ValueError):
                validate_proxy_url(url)

    def test_proxy_key_that_cannot_be_a_header_is_refused_without_the_key(self):
        for key in ("client-secret\r", "client-secret\n", "\tclient-secret", "cl\u00e9-secret"):
            with self.subTest(key), self.assertRaises(ValueError) as caught:
                CLIProxyConnector(
                    api_provider="cliproxy-openai-responses",
                    model="proxy/alias",
                    api_key=key,
                    api_url="http://127.0.0.1:8317",
                    tokenizer_type="tiktoken",
                    tokenizer_model="fixture",
                    timeout=5,
                )
            self.assertNotIn("secret", str(caught.exception))

    def test_proxy_key_and_url_must_be_text(self):
        # A hand-written config can leave either out, or give a number.
        for key in ("", None, 8317):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "CLIProxy API key"):
                connector_module.validate_proxy_key(key)
        for url in (None, 8317):
            with self.subTest(url=url), self.assertRaisesRegex(ValueError, "CLIProxy base URL"):
                validate_proxy_url(url)
        for field in ("api_key", "api_url"):
            settings = {"api_key": "local-key", "api_url": "http://127.0.0.1:8317", field: None}
            with self.subTest(field), self.assertRaises(ValueError):
                CLIProxyConnector(
                    api_provider="cliproxy-gemini",
                    model="proxy/alias",
                    tokenizer_type="tiktoken",
                    tokenizer_model="fixture",
                    timeout=5,
                    **settings,
                )

    def test_key_and_url_can_come_from_the_environment(self):
        config = {
            "api_provider": "cliproxy-gemini",
            "model": "alias",
            "api_key_env": "FIXTURE_PROXY_KEY",
            "api_url_env": "FIXTURE_PROXY_URL",
            "tokenizer_type": "tiktoken",
            "tokenizer_model": "fixture",
            "timeout": 5,
            "api_key": "",
            "api_url": "",
        }
        with mock.patch.dict(
            os.environ,
            {"FIXTURE_PROXY_KEY": "local-key", "FIXTURE_PROXY_URL": f"{self.proxy.url}/"},
        ):
            connector = CLIProxyConnector(**config)
        self.assertEqual(connector.api.headers["x-goog-api-key"], "local-key")
        self.assertEqual(str(connector.api.base_url).rstrip("/"), self.proxy.url)
        for missing in ("FIXTURE_PROXY_KEY", "FIXTURE_PROXY_URL"):
            present = {"FIXTURE_PROXY_KEY": "key", "FIXTURE_PROXY_URL": self.proxy.url}
            del present[missing]
            with (
                self.subTest(missing),
                mock.patch.dict(os.environ, present),
                self.assertRaisesRegex(ValueError, missing),
            ):
                CLIProxyConnector(**config)

    def test_each_adapter_runs_through_the_evaluator(self):
        for provider, reply in REPLIES.items():
            with self.subTest(provider), tempfile.TemporaryDirectory() as directory:
                self.proxy.requests.clear()
                self.proxy.replies = [(200, reply)]
                root = Path(directory)
                config = {
                    "api_provider": provider,
                    "model": "alias",
                    "api_key": "local-key",
                    "api_url": self.proxy.url,
                    "timeout": 5,
                    "max_tokens": 64000 if provider == "cliproxy-anthropic" else None,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "tokenizer_type": "tiktoken",
                    "tokenizer_model": "fixture",
                }
                if provider == "cliproxy-anthropic":
                    config["client_cloak_default"] = "off"
                (root / "proxy.json").write_text(json.dumps(config), encoding="utf-8")
                book = root / "book.txt"
                book.write_text("A plain sentence sits here.\n" * 40, encoding="utf-8")
                tester = ResumableTester(
                    model_name="proxy",
                    model_configs_dir=directory,
                    needle="Yuki lives near Kyoto.",
                    haystack_path=str(book),
                    results_dir=str(root / "results"),
                    retrieval_question="Who lives near Kyoto?",
                    gold_answers='["Yuki"]',
                    system_prompt="",
                    use_default_system_prompt=True,
                    task_template="{haystack}\n{question}",
                    context_length=250,
                    document_depth_percent_intervals=2,
                    metric="contains",
                    test_name="case",
                )
                tester.evaluate()

                self.assertEqual(len(self.proxy.requests), 2)
                self.assertIn("Yuki lives near Kyoto.", json.dumps(self.proxy.requests[0].body))
                body = self.proxy.requests[0].body
                self.assertEqual(body.get("max_tokens"), config["max_tokens"])
                self.assertNotIn("max_output_tokens", body)
                self.assertNotIn("maxOutputTokens", body.get("generationConfig", {}))
                saved = json.loads(next((root / "results").glob("*.json")).read_text())
                self.assertEqual([result["metric"] for result in saved["results"]], [1, 1])
                self.assertEqual(saved["results"][0]["resolved_model"], "resolved-model")
                self.assertNotIn("local-key", json.dumps(saved))
                self.assertEqual(
                    saved["model_config"].get("client_cloak_default"),
                    "off" if provider == "cliproxy-anthropic" else None,
                )


    def test_alias_in_a_reply_is_saved_as_the_provider_model(self):
        with tempfile.TemporaryDirectory() as directory:
            self.proxy.replies = [(200, {**GENERATE_REPLY, "modelVersion": "alias"})]
            root = Path(directory)
            config = {
                "api_provider": "cliproxy-gemini",
                "model": "alias",
                "provider_route": "provider-model",
                "api_key": "local-key",
                "api_url": self.proxy.url,
                "timeout": 5,
                "max_tokens": None,
                "temperature": 0.0,
                "top_p": 1.0,
                "tokenizer_type": "tiktoken",
                "tokenizer_model": "fixture",
            }
            (root / "proxy.json").write_text(json.dumps(config), encoding="utf-8")
            book = root / "book.txt"
            book.write_text("A plain sentence sits here.\n" * 40, encoding="utf-8")
            tester = ResumableTester(
                model_name="proxy",
                model_configs_dir=directory,
                needle="Yuki lives near Kyoto.",
                haystack_path=str(book),
                results_dir=str(root / "results"),
                retrieval_question="Who lives near Kyoto?",
                gold_answers='["Yuki"]',
                system_prompt="",
                use_default_system_prompt=True,
                task_template="{haystack}\n{question}",
                context_length=250,
                document_depth_percent_intervals=2,
                metric="contains",
                test_name="case",
            )
            tester.evaluate()

            saved = json.loads(next((root / "results").glob("*.json")).read_text())
            self.assertEqual(saved["resolved_model"], "provider-model")
            self.assertEqual(saved["results"][0]["resolved_model"], "provider-model")


if __name__ == "__main__":
    unittest.main()
