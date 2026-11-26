"""Offline tests for upstream's evaluator path: async_evaluate.py and run_tests.py as upstream runs them."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import jsonargparse

import async_api_connector
import async_evaluate
from async_api_connector import APIConnector
from async_evaluate import NoLiMa_Tester

EVALUATION_DIR = Path(__file__).resolve().parent
# Git blob ids of upstream's files at RecapAnon/NoLiMa main. These files stay byte-identical.
UPSTREAM_BLOBS = {
    "async_api_connector.py": "798bb05b3c28d36de7260a0aff5d6e0d39cd2752",
    "gather_results.ipynb": "3a8e1b464657c6d3e0ff464b5e547cef816b0058",
}
UPSTREAM_RESULT_KEYS = [
    "eval_name",
    "test_name",
    "model_name",
    "model_config_path",
    "retrieval_question",
    "needle",
    "gold_answers",
    "system_prompt",
    "use_default_system_prompt",
    "task_template",
    "haystack_path",
    "haystack_hash",
    "context_length",
    "character_set",
    "document_depth_percent_min",
    "document_depth_percent_max",
    "document_depth_percent_intervals",
    "shift",
    "static_depth",
    "metric",
    "result_dir",
    "log_placements_dir",
    "seed",
    "results",
    "test_hash",
]


class CharacterEncoding:
    def encode(self, text):
        return [ord(character) for character in text]

    def decode(self, tokens):
        return "".join(chr(token) for token in tokens)


class FakeConnector:
    """Stands in for APIConnector and answers every placement with one reply."""

    SYSTEM_PROMPT = "You are a helpful assistant"

    def __init__(self, response="Yuki", finish_reason="stop"):
        self.reply = {
            "response": response,
            "prompt_tokens": 10,
            "completion_tokens": 1,
            "total_tokens": 11,
            "finish_reason": finish_reason,
        }
        self.calls = []

    def encode(self, text):
        return [ord(character) for character in text]

    def decode(self, tokens):
        return "".join(chr(token) for token in tokens)

    def token_count(self, text):
        return len(text)

    async def generate_response(self, **kwargs):
        self.calls.append(kwargs)
        return dict(self.reply)


class FakeHaystack:
    """Numbers each placement so a reply can depend on which one it answers."""

    def __init__(self, path):
        self.counter = 0

    def get_hash(self):
        return "haystack-hash"

    def generate_w_needle_placement(self, **kwargs):
        marker = self.counter
        self.counter += 1
        return {"text": f"PLACEMENT-{marker}", "depth": kwargs["depth"]}


def git_blob_id(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class UpstreamEvaluatorTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "models").mkdir()
        (self.root / "models" / "model.json").write_text(
            json.dumps(
                {
                    "model": "fixture-model",
                    "api_key": "key",
                    "api_url": "http://example.test",
                    "api_provider": "openai",
                    "max_tokens": 192,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "tokenizer_type": "tiktoken",
                    "tokenizer_model": "fixture",
                }
            ),
            encoding="utf-8",
        )
        self.book = self.root / "book.txt"
        self.book.write_text("A plain sentence sits here.\n" * 40, encoding="utf-8")
        self.results = self.root / "results"
        # Upstream's evaluate() asks for the current event loop.
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self.addCleanup(asyncio.set_event_loop, None)
        self.addCleanup(loop.close)
        output = mock.patch("sys.stdout", io.StringIO())
        output.start()
        self.addCleanup(output.stop)

    def make_tester(self, **overrides):
        kwargs = {
            "model_name": "model",
            "model_configs_dir": str(self.root / "models"),
            "needle": "Yuki lives near Kyoto.",
            "haystack_path": str(self.book),
            "results_dir": str(self.results),
            "retrieval_question": "Who lives near Kyoto?",
            "gold_answers": '["Yuki"]',
            "system_prompt": "",
            "use_default_system_prompt": True,
            "task_template": "{haystack}\n{question}",
            "context_length": 250,
            "document_depth_percent_intervals": 3,
            "metric": "EM",
            "test_name": "case",
        }
        kwargs.update(overrides)
        return NoLiMa_Tester(**kwargs)

    def saved_results(self):
        return sorted(self.results.glob("*.json"))

    def test_fake_connector_writes_upstream_result_name_and_format(self):
        connector = FakeConnector()
        with mock.patch.object(async_evaluate, "APIConnector", side_effect=AssertionError):
            tester = self.make_tester(api_connector=connector)
        self.assertIs(tester.api_connector, connector)
        tester.evaluate()

        [path] = self.saved_results()
        self.assertRegex(path.name, r"^model_book_case_\d+\.json$")
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(list(saved), UPSTREAM_RESULT_KEYS)
        self.assertEqual(saved["eval_name"], path.stem)
        self.assertEqual(saved["model_config_path"], str(self.root / "models" / "model.json"))
        self.assertEqual(saved["result_dir"], str(self.results))
        self.assertEqual(saved["system_prompt"], FakeConnector.SYSTEM_PROMPT)
        unhashed = {key: value for key, value in saved.items() if key != "test_hash"}
        self.assertEqual(saved["test_hash"], tester.get_hash(unhashed))
        self.assertEqual(len(saved["results"]), 3)
        for placement in saved["results"]:
            self.assertEqual(
                list(placement),
                ["placement_metadata", "metric", "response", "prompt_tokens",
                 "completion_tokens", "total_tokens", "finish_reason"],
            )
            self.assertEqual(placement["metric"], 1)
        self.assertEqual(
            [placement["placement_metadata"]["depth"] for placement in saved["results"]],
            [0.0, 0.5, 1.0],
        )
        # Upstream sends its own system prompt argument and leaves the default flag alone.
        self.assertEqual(len(connector.calls), 3)
        for call in connector.calls:
            self.assertEqual(
                set(call), {"system_prompt", "user_prompt", "max_tokens", "temperature", "top_p"}
            )
            self.assertEqual(call["system_prompt"], "")
            self.assertIn("Yuki lives near Kyoto.", call["user_prompt"])

    def test_blank_answer_and_unlisted_finish_reason_score_zero_on_an_upstream_provider(self):
        replies = {
            "PLACEMENT-0": ("", "stop"),
            "PLACEMENT-1": ("Mei", "content_filter"),
            "PLACEMENT-2": ("Yuki", "length"),
        }

        async def create(**params):
            prompt = params["messages"][-1]["content"]
            content, finish_reason = replies[prompt.split("\n", 1)[0]]
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=content), finish_reason=finish_reason
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=10,
                    completion_tokens=1,
                    total_tokens=11,
                    prompt_tokens_details=None,
                ),
            )

        with (
            mock.patch.object(
                async_api_connector.tiktoken, "get_encoding", return_value=CharacterEncoding()
            ),
            mock.patch.object(async_api_connector, "AsyncOpenAI") as client,
            mock.patch.object(async_evaluate, "BookHaystack", FakeHaystack),
        ):
            client.return_value.chat.completions.create = create
            tester = self.make_tester()
            self.assertIsInstance(tester.api_connector, APIConnector)
            tester.evaluate()

        [path] = self.saved_results()
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            [(item["response"], item["finish_reason"], item["metric"]) for item in saved["results"]],
            [("", "stop", 0), ("Mei", "content_filter", 0), ("Yuki", "length", 1)],
        )

    def test_prevent_duplicate_skips_an_existing_result(self):
        first = FakeConnector()
        self.make_tester(api_connector=first).evaluate()
        [original] = self.saved_results()
        before = original.read_bytes()

        later = int(original.stem.rsplit("_", 1)[1]) + 100
        repeat = FakeConnector()
        with mock.patch("time.time", return_value=later):
            tester = self.make_tester(api_connector=repeat)
        self.assertNotEqual(tester.eval_name, original.stem)
        tester.evaluate()
        self.assertEqual(repeat.calls, [])
        self.assertEqual(self.saved_results(), [original])
        self.assertEqual(original.read_bytes(), before)

        allowed = FakeConnector()
        with mock.patch("time.time", return_value=later + 100):
            tester = self.make_tester(api_connector=allowed, prevent_duplicate=False)
        tester.evaluate()
        self.assertEqual(len(allowed.calls), 3)
        self.assertEqual(len(self.saved_results()), 2)

    def test_gather_results_notebook_summarizes_an_upstream_result(self):
        self.make_tester(api_connector=FakeConnector()).evaluate()
        [path] = self.saved_results()
        notebook = json.loads((EVALUATION_DIR / "gather_results.ipynb").read_text(encoding="utf-8"))
        namespace = {"json": json, "os": os, "np": __import__("numpy")}
        exec("".join(notebook["cells"][1]["source"]), namespace)  # noqa: S102
        summary = namespace["get_summarized_result"](json.loads(path.read_text(encoding="utf-8")))
        self.assertEqual(summary["result"], 1.0)
        self.assertEqual(summary["total_output_tokens"], 3)


class Parsed(Exception):
    def __init__(self, namespace):
        self.namespace = namespace


class RunTestsParserTests(unittest.TestCase):
    """Run run_tests.py's own parser on a config, stopping right after it parses."""

    def parse(self, config: Path):
        original = jsonargparse.ArgumentParser.parse_args
        depth = 0

        def parse_only(parser, *args, **kwargs):
            nonlocal depth
            depth += 1
            try:
                namespace = original(parser, *args, **kwargs)
            finally:
                depth -= 1
            if depth == 0:
                raise Parsed(namespace)
            return namespace

        with (
            mock.patch.object(jsonargparse.ArgumentParser, "parse_args", parse_only),
            mock.patch.object(async_evaluate, "NoLiMa_Tester", side_effect=AssertionError),
            mock.patch.object(sys, "argv", ["run_tests.py", "--config", str(config)]),
        ):
            runpy.run_path(str(EVALUATION_DIR / "run_tests.py"), run_name="__main__")
        self.fail("run_tests.py did not parse its arguments")

    def test_parser_accepts_a_shipped_config(self):
        config = EVALUATION_DIR / "run_config" / "multi_test_config_book_250.yaml"
        with self.assertRaises(Parsed) as parsed:
            self.parse(config)
        args = parsed.exception.namespace
        self.assertEqual(args.model_name, "gpt_4o_20241120")
        self.assertEqual(args.context_length, 250)
        self.assertEqual(args.document_depth_percent_intervals, 26)
        self.assertEqual(args.metric, "contains")
        self.assertIs(args.use_default_system_prompt, True)
        self.assertIs(args.prevent_duplicate_tests, True)
        self.assertEqual(args.base_seed, 42)

    def test_parser_rejects_a_misspelled_key(self):
        shipped = EVALUATION_DIR / "run_config" / "multi_test_config_book_250.yaml"
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "typo.yaml"
            config.write_text(
                shipped.read_text(encoding="utf-8").replace("context_length:", "contxt_length:"),
                encoding="utf-8",
            )
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors), self.assertRaises(SystemExit) as stopped:
                self.parse(config)
        self.assertNotEqual(stopped.exception.code, 0)
        self.assertIn("contxt_length", errors.getvalue())


class UpstreamFilesTests(unittest.TestCase):
    def test_adobe_notices_stay_in_the_files_derived_from_upstream(self):
        notice = (
            "# Copyright 2022 Adobe\n# All Rights Reserved.\n\n"
            "# NOTICE: Adobe permits you to use, modify, and distribute this file in\n"
            "# accordance with the terms of the Adobe license agreement accompanying\n"
            "# it.\n"
        )
        for name in (
            "async_api_connector.py",
            "async_evaluate.py",
            "run_tests.py",
        ):
            with self.subTest(name):
                text = (Path(__file__).parent / name).read_text(encoding="utf-8")
                self.assertTrue(text.startswith(notice))

    def test_connector_and_notebook_are_byte_identical_to_upstream(self):
        for name, blob in UPSTREAM_BLOBS.items():
            with self.subTest(name):
                self.assertEqual(git_blob_id(EVALUATION_DIR / name), blob)

    def test_build_tests_is_upstreams_test_list(self):
        import run_tests

        needle_set = [
            {
                "id": "0401_fixture",
                "system_prompt": "",
                "needle": "{1} lives near {2}.",
                "questions": {"onehop": "Who lives near {2}?"},
                "tests": {"T01": {"input_args": ["Yuki", "Kyoto"], "gold_answers": ["Yuki"]}},
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "needles.json"
            path.write_text(json.dumps(needle_set), encoding="utf-8")
            tests = run_tests.build_tests(SimpleNamespace(needle_set_path=str(path), base_seed=42))
        self.assertEqual(
            tests,
            [
                {
                    "test_name": "0401_fixture_T01_onehop",
                    "system_prompt": "",
                    "task_template": run_tests.DEFAULT_TASK_TEMPLATE,
                    "gold_answers": ["Yuki"],
                    "seed": 42 + 401,
                    "character_set": "",
                    "needle": "Yuki lives near Kyoto.",
                    "retrieval_question": "Who lives near Kyoto?",
                    "distractor": None,
                }
            ],
        )


class UpstreamConnectorSDKTests(unittest.TestCase):
    """Exercise upstream APIConnector's OpenAI, Azure, and Gemini paths with mocked transports."""

    def test_openai_and_azure_connectors_round_trip_through_sdk_and_httpx(self):
        import httpx

        captured = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured.append((str(request.url), body))
            payload = {
                "id": "chatcmpl-fixture",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Yuki"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 4,
                    "total_tokens": 16,
                    "prompt_tokens_details": {"cached_tokens": 2},
                    "completion_tokens_details": {"reasoning_tokens": 3},
                },
            }
            return httpx.Response(200, json=payload)

        async def run():
            with mock.patch.object(
                async_api_connector.tiktoken, "get_encoding", return_value=CharacterEncoding()
            ):
                openai_conn = APIConnector(
                    api_key="fixture-key",
                    api_url="http://example.invalid/v1",
                    api_provider="openai",
                    model="gpt-fixture",
                    tokenizer_model="fixture",
                    openai_thinking_model=True,
                )
                openai_conn.api._client = httpx.AsyncClient(
                    transport=httpx.MockTransport(handler), trust_env=False
                )
                try:
                    openai_result = await openai_conn.generate_response(
                        system_prompt="", user_prompt="Who?", max_tokens=64
                    )
                finally:
                    await openai_conn.api.close()

                azure_conn = APIConnector(
                    api_key="fixture-key",
                    api_url="http://azure.example.invalid",
                    api_provider="azure-openai",
                    model="azure-deployment",
                    tokenizer_model="fixture",
                    azure_api_version="2024-10-21",
                )
                azure_conn.api._client = httpx.AsyncClient(
                    transport=httpx.MockTransport(handler), trust_env=False
                )
                try:
                    azure_result = await azure_conn.generate_response(
                        system_prompt="", user_prompt="Who?", max_tokens=64
                    )
                finally:
                    await azure_conn.api.close()
            return openai_result, azure_result

        openai_result, azure_result = asyncio.run(run())
        self.assertEqual(openai_result["response"], "Yuki")
        self.assertEqual(openai_result["cached_tokens"], 2)
        self.assertEqual(openai_result["reasoning_tokens"], 3)
        self.assertEqual(captured[0][1]["max_completion_tokens"], 64)
        self.assertEqual(azure_result["response"], "Yuki")
        self.assertIn("api-version=2024-10-21", captured[1][0])
        self.assertEqual(captured[1][1]["max_tokens"], 64)

    def test_gemini_connector_builds_thinking_config_and_reads_thoughts_tokens(self):
        import google.auth.credentials as gcreds
        from google.genai import types

        class DummyCreds(gcreds.Credentials):
            def refresh(self, request):
                pass

        seen = {}

        async def fake_generate_content(*, model, contents, config):
            seen["model"] = model
            seen["contents"] = contents
            seen["config"] = config
            return types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        content=types.Content(parts=[types.Part(text="Yuki")]),
                        finish_reason=types.FinishReason.STOP,
                    )
                ],
                usage_metadata=types.GenerateContentResponseUsageMetadata(
                    prompt_token_count=10,
                    candidates_token_count=2,
                    total_token_count=15,
                    thoughts_token_count=3,
                    cached_content_token_count=1,
                ),
            )

        with (
            mock.patch("google.auth.default", return_value=(DummyCreds(), "fixture-project")),
            mock.patch.object(
                async_api_connector, "get_tokenizer_for_model", return_value=object()
            ),
        ):
            connector = APIConnector(
                api_key="",
                api_url="",
                api_provider="gemini",
                model="gemini-2.5-flash",
                project_ID="fixture-project",
                location="us-central1",
                http_timeout=5,
                retry_delay=1,
                retry_max_delay=2,
                retry_multiplier=1,
                retry_timeout=5,
                thinking_budget=0,
            )
            with mock.patch.object(
                connector.api.aio.models, "generate_content", side_effect=fake_generate_content
            ):
                result = asyncio.run(
                    connector.generate_response(
                        system_prompt="", user_prompt="Who?", max_tokens=192
                    )
                )
        self.assertEqual(seen["model"], "gemini-2.5-flash")
        self.assertEqual(seen["config"].thinking_config.thinking_budget, 0)
        self.assertEqual(result["response"], "Yuki")
        self.assertEqual(result["reasoning_tokens"], 3)
        self.assertEqual(result["cached_tokens"], 1)


if __name__ == "__main__":
    unittest.main()
