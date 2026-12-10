"""Offline tests for the resumable CLIProxy evaluator and the worker run_benchmark launches."""

from __future__ import annotations

import asyncio
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import warnings

import anthropic
import httpx

import async_evaluate
from cliproxyapi import cliproxy_evaluate
from cliproxyapi import run_benchmark as runner
from cliproxyapi.benchmark_common import PUBLIC_CONFIG_KEYS, gemini_usage_issue, public_model_config
from cliproxyapi.cliproxy_api_connector import ProviderRefusalError
from cliproxyapi.cliproxy_evaluate import ResumableTester
from cliproxyapi.run_telemetry import RunTelemetry


class RecordingConnector:
    """Records each prompt; prompt "0" fails like a provider error, the others answer."""

    telemetry = None

    def __init__(self):
        self.calls = []

    async def generate_response(self, *, user_prompt, **_kwargs):
        self.calls.append(user_prompt)
        if user_prompt == "0":
            raise RuntimeError("HTTP 400")
        return {"response": "Yuki", "finish_reason": "stop"}

    def recent_calls_per_second(self):
        return None


def three_placement_tester() -> tuple[ResumableTester, list[dict]]:
    """A tester with only what _run_missing reads, on a RecordingConnector, and its placements."""
    tester = ResumableTester.__new__(ResumableTester)
    tester.document_depth_percent_intervals = 3
    tester.model_config = {"model": "fake", "max_tokens": 192, "temperature": 0, "top_p": 1}
    tester.system_prompt = ""
    tester.use_default_system_prompt = True
    tester.needle = "needle"
    tester.gold_answers = ["Yuki"]
    tester.metric = "contains"
    tester.result_id = "fixture/book.json"
    tester.api_connector = RecordingConnector()
    placements = [
        {"index": index, "output": {"placement_index": index}, "prompt": str(index)}
        for index in range(3)
    ]
    return tester, placements


class ResumableTesterTests(unittest.TestCase):
    maxDiff = None

    def test_saved_result_from_another_cloak_default_is_refused(self):
        tester = ResumableTester.__new__(ResumableTester)
        tester.document_depth_percent_intervals = 1
        tester.model_config = {
            "api_provider": "cliproxy-anthropic",
            "max_tokens": 192,
            "client_cloak_default": "off",
        }
        placement = {
            "placement_index": 0,
            "response": "Yuki",
            "finish_reason": "end_turn",
            "metric": 1,
        }

        def result(cloak):
            config = {"api_provider": "cliproxy-anthropic"}
            if cloak is not None:
                config["client_cloak_default"] = cloak
            data = {
                "model_name": "claude_opus_5",
                "model_config": config,
                "context_length": 250,
                "results": [placement],
            }
            data["test_hash"] = tester.get_hash(data)
            return data

        requested = result("off")

        def validate(saved):
            return tester._validate_saved_result(
                saved, requested["test_hash"], require_complete=True
            )

        saved = result("off")
        before = deepcopy(saved)
        self.assertEqual(validate(saved), {0: placement})
        self.assertEqual(saved, before)
        # The cloak is part of a result's identity, so a missing or malformed one is refused too.
        for cloak in ("on", None, False, 0, "", "unknown", [], {}):
            with self.subTest(cloak=cloak):
                with self.assertRaisesRegex(RuntimeError, "ran with cloak default"):
                    validate(result(cloak))

    def test_checkpoint_resume_requests_only_missing_placements_and_is_pii_safe(self):
        class FakeConnector:
            fail_once = True
            completed_prompts = []

            def __init__(self, **config):
                self.SYSTEM_PROMPT = config["system_prompt"]
                self.tokenizer_type = "fake"
                self.tokenizer_model = "fake"
                self.token_count_scale_factor = 1.0
                self.client_version = "fake-1"
                self.telemetry = None

            def encode(self, text):
                return [ord(character) for character in text]

            def decode(self, tokens):
                return "".join(chr(token) for token in tokens)

            def token_count(self, text):
                return len(text)

            def recent_calls_per_second(self):
                return None

            async def generate_response(self, **kwargs):
                prompt = kwargs["user_prompt"]
                marker = prompt.rsplit("PLACEMENT-", 1)[-1]
                if marker.startswith("1") and FakeConnector.fail_once:
                    FakeConnector.fail_once = False
                    await asyncio.sleep(0.01)
                    raise RuntimeError("simulated transient exhaustion")
                if marker.startswith("2") and FakeConnector.fail_once:
                    await asyncio.sleep(1)
                FakeConnector.completed_prompts.append(marker)
                return {
                    "response": "Yuki",
                    "prompt_tokens": 10,
                    "completion_tokens": 1,
                    "total_tokens": 11,
                    "finish_reason": "stop",
                    "resolved_model": "fake-resolved",
                }

            async def aclose(self):
                return

        class FakeHaystack:
            def __init__(self, path):
                self.counter = 0

            def get_hash(self):
                return "haystack-hash"

            def generate_w_needle_placement(self, **kwargs):
                marker = self.counter
                self.counter += 1
                return {"text": f"PLACEMENT-{marker}", "depth": kwargs["depth"]}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / "models"
            models.mkdir()
            (models / "fake.json").write_text(
                json.dumps(
                    {
                        "model": "fake-alias",
                        "requested_model": "fake-alias",
                        "api_provider": "fake",
                        "api_url": "http://127.0.0.1:8317",
                        "api_key_env": "CLIPROXY_API_KEY",
                        "status_file": f"/home/private-user/{directory}/status.json",
                        "max_tokens": 192,
                        "temperature": 0,
                        "top_p": 1,
                        "system_prompt": runner.DEFAULT_SYSTEM_PROMPT,
                        "token_limit_enforced": True,
                        "protocol": "nolima_unbounded",
                        "protocol_disposition": "canonical_published_methodology",
                        "transport": "cliproxy",
                    }
                ),
                encoding="utf-8",
            )
            book = root / "book.txt"
            book.write_text("fixture", encoding="utf-8")
            results = root / "results"
            kwargs = {
                "model_name": "fake",
                "model_configs_dir": str(models),
                "needle": "needle",
                "haystack_path": str(book),
                "results_dir": str(results),
                "retrieval_question": "Who?",
                "gold_answers": json.dumps(["Yuki"]),
                "system_prompt": "",
                "use_default_system_prompt": True,
                "task_template": "{haystack}\n{question}",
                "context_length": 250,
                "document_depth_percent_intervals": 3,
                "metric": "contains",
                "test_name": "fixture",
            }
            with (
                mock.patch.object(cliproxy_evaluate, "CLIProxyConnector", FakeConnector),
                mock.patch.object(async_evaluate, "BookHaystack", FakeHaystack),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated"):
                    ResumableTester(**kwargs).evaluate()
                partial = results / "book.partial.json"
                self.assertTrue(partial.exists())
                first = json.loads(partial.read_text(encoding="utf-8"))
                first_completed = len(first["results"])
                self.assertGreaterEqual(first_completed, 1)
                ResumableTester(**kwargs).evaluate()

            canonical = results / "book.json"
            self.assertTrue(canonical.exists())
            self.assertFalse(partial.exists())
            payload = canonical.read_text(encoding="utf-8")
            self.assertNotIn("/home/private-user", payload)
            self.assertNotIn("127.0.0.1:8317", payload)
            data = json.loads(payload)
            self.assertEqual([item["placement_index"] for item in data["results"]], [0, 1, 2])
            self.assertEqual(len(data["results"]), 3)
            self.assertEqual(
                len(FakeConnector.completed_prompts),
                3,
                "only placements not already checkpointed should complete after resume",
            )

    def test_interruption_after_17_resumes_exactly_nine_placements(self):
        class FakeConnector:
            fail_once = True
            successful = []
            resolved = "fake-resolved"

            def __init__(self, **config):
                self.SYSTEM_PROMPT = config["system_prompt"]
                self.tokenizer_type = "fake"
                self.tokenizer_model = "fake"
                self.token_count_scale_factor = 1.0
                self.client_version = "fake-1"
                self.telemetry = None

            def encode(self, text):
                return [ord(character) for character in text]

            def decode(self, tokens):
                return "".join(chr(token) for token in tokens)

            def token_count(self, text):
                return len(text)

            def recent_calls_per_second(self):
                return None

            async def generate_response(self, **kwargs):
                marker = int(
                    kwargs["user_prompt"].split("PLACEMENT-", 1)[1].split()[0]
                )
                if FakeConnector.fail_once and marker == 17:
                    await asyncio.sleep(0.02)
                    FakeConnector.fail_once = False
                    raise RuntimeError("simulated interruption")
                if FakeConnector.fail_once and marker > 17:
                    await asyncio.sleep(10)
                FakeConnector.successful.append(marker)
                return {
                    "response": "Yuki",
                    "prompt_tokens": 10,
                    "completion_tokens": 1,
                    "total_tokens": 11,
                    "finish_reason": "stop",
                    "resolved_model": FakeConnector.resolved,
                }

            async def aclose(self):
                return

        class FakeHaystack:
            def __init__(self, path):
                self.counter = 0

            def get_hash(self):
                return "haystack-hash"

            def generate_w_needle_placement(self, **kwargs):
                marker = self.counter
                self.counter += 1
                return {"text": f"PLACEMENT-{marker}", "depth": kwargs["depth"]}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / "models"
            models.mkdir()
            model_config = json.dumps(
                {
                    "model": "fake-alias",
                    "api_provider": "fake",
                    "max_tokens": 192,
                    "temperature": 0,
                    "top_p": 1,
                    "system_prompt": runner.DEFAULT_SYSTEM_PROMPT,
                    "token_limit_enforced": True,
                    "protocol": "nolima_unbounded",
                    "protocol_disposition": "canonical_published_methodology",
                    "transport": "cliproxy",
                }
            )
            (models / "fake.json").write_text(
                model_config, encoding="utf-8"
            )
            (models / "fake.json").write_text(model_config, encoding="utf-8")
            book = root / "book.txt"
            book.write_text("fixture", encoding="utf-8")
            results = root / "results"
            kwargs = {
                "model_name": "fake",
                "model_configs_dir": str(models),
                "needle": "needle",
                "haystack_path": str(book),
                "results_dir": str(results),
                "retrieval_question": "Who?",
                "gold_answers": json.dumps(["Yuki"]),
                "system_prompt": "",
                "use_default_system_prompt": True,
                "task_template": "{haystack}\n{question}",
                "context_length": 250,
                "document_depth_percent_intervals": 26,
                "metric": "contains",
                "test_name": "fixture",
            }
            with (
                mock.patch.object(cliproxy_evaluate, "CLIProxyConnector", FakeConnector),
                mock.patch.object(async_evaluate, "BookHaystack", FakeHaystack),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    ResumableTester(**kwargs).evaluate()
                partial = results / "book.partial.json"
                first = json.loads(partial.read_text(encoding="utf-8"))
                self.assertEqual(len(first["results"]), 17)
                self.assertEqual(first["model_name"], "fake")
                # The provider now answers under another model name. Nothing joins the
                # checkpoint, and the error names both models, the file and the way out.
                sent = list(FakeConnector.successful)
                FakeConnector.resolved = "fake-renamed"
                with self.assertRaisesRegex(
                    RuntimeError,
                    "conflicting resolved model identities: the checkpoint book.partial.json "
                    "holds answers from fake-resolved and the provider now answers as "
                    "fake-renamed. Nothing was added to it. Delete the checkpoint",
                ):
                    ResumableTester(**kwargs).evaluate()
                self.assertEqual(json.loads(partial.read_text(encoding="utf-8")), first)
                FakeConnector.resolved, FakeConnector.successful = "fake-resolved", sent
                before_resume = len(FakeConnector.successful)
                kwargs["model_name"] = "fake"
                ResumableTester(**kwargs).evaluate()

            self.assertEqual(before_resume, 17)
            self.assertEqual(len(FakeConnector.successful) - before_resume, 9)
            self.assertEqual(sorted(FakeConnector.successful), list(range(26)))
            self.assertFalse(partial.exists())
            canonical = results / "book.json"
            self.assertTrue(canonical.exists())
            self.assertEqual(
                json.loads(canonical.read_text(encoding="utf-8"))["model_name"],
                "fake",
            )

    def test_provider_refusals_stay_incomplete_and_are_retried_only_on_request(self):
        class FakeConnector:
            refused_markers = frozenset({1})
            fail_once = True
            requests = []
            shared_telemetry = None

            def __init__(self, **config):
                self.SYSTEM_PROMPT = config["system_prompt"]
                self.tokenizer_type = "fake"
                self.tokenizer_model = "fake"
                self.token_count_scale_factor = 1.0
                self.client_version = "fake-1"
                self.telemetry = FakeConnector.shared_telemetry

            def encode(self, text):
                return [ord(character) for character in text]

            def decode(self, tokens):
                return "".join(chr(token) for token in tokens)

            def token_count(self, text):
                return len(text)

            def recent_calls_per_second(self):
                return None

            async def generate_response(self, **kwargs):
                marker = int(kwargs["user_prompt"].split("PLACEMENT-", 1)[1].split()[0])
                FakeConnector.requests.append(marker)
                if marker in FakeConnector.refused_markers:
                    raise ProviderRefusalError("cyber", 400)
                if marker == 3 and FakeConnector.fail_once:
                    FakeConnector.fail_once = False
                    await asyncio.sleep(0.05)
                    raise RuntimeError("simulated outage")
                return {
                    "response": "Yuki",
                    "prompt_tokens": 10,
                    "completion_tokens": 1,
                    "total_tokens": 11,
                    "finish_reason": "stop",
                    "resolved_model": "fake-resolved",
                }

            async def aclose(self):
                return

        class FakeHaystack:
            def __init__(self, path):
                self.counter = 0

            def get_hash(self):
                return "haystack-hash"

            def generate_w_needle_placement(self, **kwargs):
                marker = self.counter
                self.counter += 1
                return {"text": f"PLACEMENT-{marker}", "depth": kwargs["depth"]}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / "models"
            models.mkdir()
            (models / "fake.json").write_text(
                json.dumps(
                    {
                        "model": "fake-alias",
                        "api_provider": "fake",
                        "max_tokens": 192,
                        "temperature": 0,
                        "top_p": 1,
                        "system_prompt": runner.DEFAULT_SYSTEM_PROMPT,
                    }
                ),
                encoding="utf-8",
            )
            book = root / "book.txt"
            book.write_text("fixture", encoding="utf-8")
            results = root / "results"
            partial = results / "book.partial.json"
            canonical = results / "book.json"
            kwargs = {
                "model_name": "fake",
                "model_configs_dir": str(models),
                "needle": "needle",
                "haystack_path": str(book),
                "results_dir": str(results),
                "retrieval_question": "Who?",
                "gold_answers": json.dumps(["Yuki"]),
                "system_prompt": "",
                "use_default_system_prompt": True,
                "task_template": "{haystack}\n{question}",
                "context_length": 250,
                "document_depth_percent_intervals": 4,
                "metric": "contains",
                "test_name": "fixture",
            }

            def saved():
                return json.loads(partial.read_text(encoding="utf-8"))

            refused = [{"placement_index": 1, "status_code": 400, "category": "cyber", "route": "subscription"}]
            status = root / "status.json"
            FakeConnector.shared_telemetry = RunTelemetry(
                status_file=status, event_log_file=root / "events.jsonl", run_id="run-1",
                model="fake", provider="fake", profile="nolima_unbounded",
            )

            def refused_this_run():
                return json.loads(status.read_text(encoding="utf-8")).get("refused_this_run")

            def events(name):
                lines = (root / "events.jsonl").read_text(encoding="utf-8").splitlines()
                return [event for event in map(json.loads, lines) if event["event"] == name]

            with (
                mock.patch.object(cliproxy_evaluate, "CLIProxyConnector", FakeConnector),
                mock.patch.object(async_evaluate, "BookHaystack", FakeHaystack),
            ):
                # A refusal is kept while another failure stops the result.
                with self.assertRaisesRegex(RuntimeError, "simulated outage"):
                    ResumableTester(**kwargs).evaluate()
                self.assertEqual(saved()["skipped_placements"], refused)
                self.assertEqual([r["placement_index"] for r in saved()["results"]], [0, 2])
                # The event log names the failure by its class, without its message.
                self.assertEqual(events("result_failed")[-1]["error_type"], "RuntimeError")
                self.assertNotIn("error", events("result_failed")[-1])

                # The resume finishes the other placements, sends no refused request again,
                # and leaves the result incomplete instead of failing.
                FakeConnector.requests.clear()
                ResumableTester(**kwargs).evaluate()
                self.assertEqual(FakeConnector.requests, [3])
                self.assertFalse(canonical.exists())
                self.assertEqual(saved()["skipped_placements"], refused)
                self.assertEqual([r["placement_index"] for r in saved()["results"]], [0, 2, 3])

                FakeConnector.requests.clear()
                ResumableTester(**kwargs).evaluate()
                self.assertEqual(FakeConnector.requests, [])

                # A run that leaves refusals open does not count them.
                self.assertIsNone(refused_this_run())

                # A requested retry sends only the refused placement; refused again, it stays
                # recorded, and the run's status counts it as no longer waiting to be sent.
                ResumableTester(**kwargs, retry_refusals=True).evaluate()
                self.assertEqual(FakeConnector.requests, [1])
                self.assertEqual(saved()["skipped_placements"], refused)
                self.assertEqual(refused_this_run(), 1)

                # Answered on a retry, the result completes and the answer records the earlier refusal.
                FakeConnector.refused_markers = frozenset()
                FakeConnector.requests.clear()
                ResumableTester(**kwargs, retry_refusals=True).evaluate()
                self.assertEqual(FakeConnector.requests, [1])
                self.assertEqual(refused_this_run(), 1)

                # A retrying run does not send a placement it has refused for the first time
                # again either, so its status counts that refusal too.
                second = {**kwargs, "results_dir": str(root / "results2")}
                FakeConnector.refused_markers = frozenset({1})
                FakeConnector.fail_once = True
                with self.assertRaisesRegex(RuntimeError, "simulated outage"):
                    ResumableTester(**second).evaluate()
                FakeConnector.refused_markers = frozenset({1, 3})
                FakeConnector.requests.clear()
                ResumableTester(**second, retry_refusals=True).evaluate()
                self.assertEqual(sorted(FakeConnector.requests), [1, 3])
                second_partial = json.loads((root / "results2" / "book.partial.json").read_text(encoding="utf-8"))
                self.assertEqual([r["placement_index"] for r in second_partial["skipped_placements"]], [1, 3])
                self.assertEqual(refused_this_run(), 3)

            self.assertFalse(partial.exists())
            data = json.loads(canonical.read_text(encoding="utf-8"))
            self.assertNotIn("skipped_placements", data)
            self.assertEqual(
                [result.get("provider_refusal") for result in data["results"]],
                [None, {"status_code": 400, "category": "cyber"}, None, None],
            )

    def test_saved_refusal_records_are_checked(self):
        tester = ResumableTester.__new__(ResumableTester)
        tester.document_depth_percent_intervals = 3
        tester.model_config = {"api_provider": "cliproxy-anthropic", "max_tokens": 192}
        answer = {"placement_index": 0, "response": "Yuki", "finish_reason": "end_turn", "metric": 1}

        def result(skipped, results=(answer,), **extra):
            data = {"model_name": "fake", "model_config": {"api_provider": "cliproxy-anthropic"},
                    "results": list(results), **extra}
            if skipped is not None:
                data["skipped_placements"] = skipped
            data["test_hash"] = tester.get_hash(data)
            return data

        good = {"placement_index": 1, "status_code": 400, "category": "cyber", "route": "subscription"}
        data = result([good])
        self.assertEqual(tester._saved_refusals(data), {1: good})
        bad_records = {
            "not a list": {"placement_index": 1},
            "already answered": [{**good, "placement_index": 0}],
            "out of range": [{**good, "placement_index": 3}],
            "duplicate": [good, good],
            "unknown status": [{**good, "status_code": 500}],
            "malformed category": [{**good, "category": "Cyber!"}],
            "extra field": [{**good, "note": "x"}],
            # Without its route a refusal-only checkpoint could resume through the other route.
            "no route": [{key: value for key, value in good.items() if key != "route"}],
            "unknown route": [{**good, "route": "oauth"}],
        }
        for label, skipped in bad_records.items():
            with self.subTest(label), self.assertRaisesRegex(RuntimeError, "refusal record"):
                tester._saved_refusals(result(skipped))
        # A finished result never holds an open refusal, and a stored refusal is not an answer.
        complete = [{**answer, "placement_index": index} for index in range(3)]
        with self.assertRaisesRegex(RuntimeError, "unresolved provider refusals"):
            tester._validate_saved_result(result([good], complete), result(None, complete)["test_hash"],
                                          require_complete=True)
        with self.assertRaisesRegex(ValueError, "invalid finish_reason='refusal'"):
            tester._validate_placement({**answer, "response": "[PROVIDER_REFUSAL]", "finish_reason": "refusal"}, 0)
        for trace in ({"status_code": 400, "category": "cyber"}, {"status_code": 200, "category": "unspecified"}):
            tester._validate_placement({**answer, "provider_refusal": trace}, 0)
        for trace in ({"status_code": 400}, {"status_code": 500, "category": "cyber"}, "cyber"):
            with self.subTest(trace=trace), self.assertRaisesRegex(ValueError, "provider refusal"):
                tester._validate_placement({**answer, "provider_refusal": trace}, 0)

    def test_run_all_reuses_one_loop_and_closes_one_shared_connector(self):
        class FakeConnector:
            instances = 0
            closes = 0
            loops = set()

            def __init__(self, **config):
                FakeConnector.instances += 1
                self.SYSTEM_PROMPT = config["system_prompt"]
                self.tokenizer_type = "fake"
                self.tokenizer_model = "fake"
                self.token_count_scale_factor = 1.0
                self.client_version = "fake-1"
                self.telemetry = None

            def encode(self, text):
                return [ord(character) for character in text]

            def decode(self, tokens):
                return "".join(chr(token) for token in tokens)

            def token_count(self, text):
                return len(text)

            def recent_calls_per_second(self):
                return None

            async def generate_response(self, **kwargs):
                FakeConnector.loops.add(id(asyncio.get_running_loop()))
                return {
                    "response": "Yuki",
                    "prompt_tokens": 10,
                    "completion_tokens": 1,
                    "total_tokens": 11,
                    "finish_reason": "stop",
                    "resolved_model": "fake-resolved",
                }

            async def aclose(self):
                FakeConnector.loops.add(id(asyncio.get_running_loop()))
                FakeConnector.closes += 1

        class FakeHaystack:
            def __init__(self, path):
                self.counter = 0

            def get_hash(self):
                return "haystack-hash"

            def generate_w_needle_placement(self, **kwargs):
                marker = self.counter
                self.counter += 1
                return {"text": f"PLACEMENT-{marker}", "depth": kwargs["depth"]}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / "models"
            books = root / "books"
            results = root / "results"
            models.mkdir()
            books.mkdir()
            config = {
                "model": "fake-alias",
                "api_provider": "fake",
                "max_tokens": 192,
                "temperature": 0,
                "top_p": 1,
                "system_prompt": runner.DEFAULT_SYSTEM_PROMPT,
                "token_limit_enforced": True,
                "protocol": "nolima_unbounded",
                "protocol_disposition": "canonical_published_methodology",
                "transport": "cliproxy",
            }
            (models / "fake.json").write_text(json.dumps(config), encoding="utf-8")
            for name in ("a.txt", "b.txt"):
                (books / name).write_text("fixture", encoding="utf-8")
            args = SimpleNamespace(
                model_name="fake",
                model_configs_dir=str(models),
                haystack_dir=str(books),
                parent_results_dir=str(results),
                use_default_system_prompt=True,
                context_length=250,
                document_depth_percent_min=0,
                document_depth_percent_max=100,
                document_depth_percent_intervals=1,
                shift=0,
                static_depth=-1,
                metric="contains",
                log_placements_dir="",
                suite="full_regular",
                prompt_mode="regular",
                base_seed=42,
                retry_refusals=False,
            )
            tests = [
                {
                    "test_name": "fixture",
                    "system_prompt": "",
                    "task_template": "{haystack}\n{question}",
                    "gold_answers": ["Yuki"],
                    "character_set": "",
                    "needle": "needle",
                    "retrieval_question": "Who?",
                    "distractor": None,
                    "seed": 42,
                }
            ]
            with (
                mock.patch.object(cliproxy_evaluate, "CLIProxyConnector", FakeConnector),
                mock.patch.object(async_evaluate, "BookHaystack", FakeHaystack),
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always")
                asyncio.run(cliproxy_evaluate.run_all(args, tests, ["a.txt", "b.txt"]))

            self.assertEqual(FakeConnector.instances, 1)
            self.assertEqual(FakeConnector.closes, 1)
            self.assertEqual(len(FakeConnector.loops), 1)
            self.assertEqual(len(list(results.rglob("*.json"))), 2)
            warning_text = "\n".join(str(item.message) for item in caught)
            self.assertNotIn("Event loop is closed", warning_text)
            self.assertNotIn("unclosed", warning_text.lower())

    def test_failure_events_keep_a_provider_reply_out_of_the_logs(self):
        # A provider's error can quote the request, and so can a value read from its reply, so
        # the worker and the evaluator log a failure's class and HTTP status only.
        marker = "PROMPT-MARKER-7F3A"
        request = httpx.Request("POST", "http://127.0.0.1:8317/v1/messages")
        provider_error = anthropic.BadRequestError(
            f"Error code: 400 - bad input near {marker}",
            response=httpx.Response(400, request=request),
            body={"type": "error", "error": {"type": "invalid_request_error", "message": f"bad input near {marker}"}},
        )

        class FakeConnector:
            error = provider_error

            def __init__(self, **config):
                self.SYSTEM_PROMPT = config["system_prompt"]
                self.tokenizer_type = "fake"
                self.tokenizer_model = "fake"
                self.token_count_scale_factor = 1.0
                self.client_version = "fake-1"
                self.telemetry = RunTelemetry.from_config(config, model="fake", provider="fake")

            def encode(self, text):
                return [ord(character) for character in text]

            def decode(self, tokens):
                return "".join(chr(token) for token in tokens)

            def token_count(self, text):
                return len(text)

            def recent_calls_per_second(self):
                return None

            async def generate_response(self, **kwargs):
                raise FakeConnector.error

            async def aclose(self):
                return

        class FakeHaystack:
            def __init__(self, path):
                pass

            def get_hash(self):
                return "haystack-hash"

            def generate_w_needle_placement(self, **kwargs):
                return {"text": "PLACEMENT", "depth": kwargs["depth"]}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / "models"
            books = root / "books"
            models.mkdir()
            books.mkdir()
            (books / "a.txt").write_text("fixture", encoding="utf-8")
            events = root / "events.jsonl"
            config = {
                "model": "fake-alias", "api_provider": "fake", "max_tokens": 192, "temperature": 0,
                "top_p": 1, "system_prompt": runner.DEFAULT_SYSTEM_PROMPT,
                "status_file": str(root / "status.json"), "event_log_file": str(events), "run_id": "run-1",
            }
            (models / "fake.json").write_text(json.dumps(config), encoding="utf-8")
            args = SimpleNamespace(
                model_name="fake", model_configs_dir=str(models), haystack_dir=str(books),
                parent_results_dir=str(root / "results"), use_default_system_prompt=True,
                context_length=250, document_depth_percent_min=0, document_depth_percent_max=100,
                document_depth_percent_intervals=1, shift=0, static_depth=-1, metric="contains",
                log_placements_dir="", suite="full_regular", prompt_mode="regular", base_seed=42,
                retry_refusals=False,
            )
            test = {
                "test_name": "fixture", "system_prompt": "", "task_template": "{haystack}\n{question}",
                "gold_answers": ["Yuki"], "character_set": "", "needle": "needle",
                "retrieval_question": "Who?", "distractor": None, "seed": 42,
            }

            def failures():
                logged = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
                return {event["event"]: event for event in logged if event["event"].endswith("_failed")}

            with (
                mock.patch.object(cliproxy_evaluate, "CLIProxyConnector", FakeConnector),
                mock.patch.object(async_evaluate, "BookHaystack", FakeHaystack),
            ):
                with self.assertRaises(anthropic.BadRequestError):
                    asyncio.run(cliproxy_evaluate.run_all(args, [test], ["a.txt"]))
                self.assertNotIn(marker, events.read_text(encoding="utf-8") + (root / "status.json").read_text(encoding="utf-8"))
                for name in ("result_failed", "job_failed"):
                    event = failures()[name]
                    self.assertEqual((event["error_type"], event.get("status_code")), ("BadRequestError", 400))
                    self.assertNotIn("error", event)

                FakeConnector.error = ValueError(f"invalid literal for int() with base 10: '{marker}'")
                with self.assertRaises(ValueError):
                    asyncio.run(cliproxy_evaluate.run_all(args, [test], ["a.txt"]))
                self.assertNotIn(marker, events.read_text(encoding="utf-8"))
                for name in ("result_failed", "job_failed"):
                    self.assertEqual(failures()[name]["error_type"], "ValueError")

    def test_conflicting_partial_fails_before_any_provider_request(self):
        class FakeConnector:
            calls = 0

            def __init__(self, **config):
                self.SYSTEM_PROMPT = config["system_prompt"]
                self.tokenizer_type = "fake"
                self.tokenizer_model = "fake"
                self.token_count_scale_factor = 1.0
                self.client_version = "fake-1"
                self.telemetry = None

            async def generate_response(self, **kwargs):
                FakeConnector.calls += 1
                raise AssertionError("provider must not be called")

            async def aclose(self):
                return

        class FakeHaystack:
            def __init__(self, path):
                pass

            def get_hash(self):
                return "haystack-hash"

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / "models"
            results = root / "results"
            models.mkdir()
            results.mkdir()
            (models / "fake.json").write_text(
                json.dumps(
                    {
                        "model": "fake-alias",
                        "api_provider": "fake",
                        "max_tokens": 192,
                        "temperature": 0,
                        "top_p": 1,
                        "system_prompt": runner.DEFAULT_SYSTEM_PROMPT,
                        "token_limit_enforced": True,
                        "protocol": "nolima_unbounded",
                        "protocol_disposition": "canonical_published_methodology",
                        "transport": "cliproxy",
                    }
                ),
                encoding="utf-8",
            )
            book = root / "book.txt"
            book.write_text("fixture", encoding="utf-8")
            (results / "book.partial.json").write_text(
                json.dumps({"test_hash": "conflicting", "results": []}),
                encoding="utf-8",
            )
            with (
                mock.patch.object(cliproxy_evaluate, "CLIProxyConnector", FakeConnector),
                mock.patch.object(async_evaluate, "BookHaystack", FakeHaystack),
            ):
                with self.assertRaisesRegex(RuntimeError, "semantic identity"):
                    ResumableTester(
                        model_name="fake",
                        model_configs_dir=str(models),
                        needle="needle",
                        haystack_path=str(book),
                        results_dir=str(results),
                        retrieval_question="Who?",
                        gold_answers=json.dumps(["Yuki"]),
                        system_prompt="",
                        use_default_system_prompt=True,
                        task_template="{haystack}\n{question}",
                        context_length=250,
                        document_depth_percent_intervals=26,
                        metric="contains",
                        test_name="fixture",
                    ).evaluate()
            self.assertEqual(FakeConnector.calls, 0)

    def test_canonical_validation_rejects_partial_empty_and_wrong_order(self):
        tester = ResumableTester.__new__(ResumableTester)
        tester.document_depth_percent_intervals = 2
        tester.model_config = {"max_tokens": 192, "token_limit_enforced": True}
        base = {
            "value": 1,
            "results": [
                {
                    "placement_index": 0,
                    "response": "Yuki",
                    "finish_reason": "stop",
                    "completion_tokens": 1,
                    "metric": 1,
                }
            ],
        }
        expected = tester.get_hash(base)
        base["test_hash"] = expected
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            tester._validate_saved_result(base, expected, require_complete=True)
        empty = json.loads(json.dumps(base))
        empty["results"][0]["response"] = ""
        with self.assertRaisesRegex(ValueError, "empty"):
            tester._validate_saved_result(empty, expected, require_complete=False)
        wrong = json.loads(json.dumps(base))
        wrong["results"].append(
            {
                "placement_index": 0,
                "response": "Yuki",
                "finish_reason": "stop",
                "completion_tokens": 1,
                "metric": 1,
            }
        )
        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            tester._validate_saved_result(wrong, expected, require_complete=True)
        # JSON true is not a placement number, though Python counts it as 1.
        boolean = json.loads(json.dumps(wrong))
        boolean["results"][1]["placement_index"] = True
        with self.assertRaisesRegex(RuntimeError, "invalid placement index True"):
            tester._validate_saved_result(boolean, expected, require_complete=True)
        conflicting = json.loads(json.dumps(base))
        conflicting["results"].append(
            {
                "placement_index": 1,
                "response": "Yuki",
                "finish_reason": "stop",
                "completion_tokens": 1,
                "metric": 1,
                "resolved_model": "model-b",
            }
        )
        conflicting["results"][0]["resolved_model"] = "model-a"
        with self.assertRaisesRegex(RuntimeError, "conflicting resolved model"):
            tester._validate_saved_result(
                conflicting, expected, require_complete=True
            )
        capped = json.loads(json.dumps(base))
        capped["results"].append(
            {
                "placement_index": 1,
                "response": "Yuki",
                "finish_reason": "max_output_tokens",
                "completion_tokens": 192,
                "metric": 1,
            }
        )
        tester._validate_saved_result(capped, expected, require_complete=True)
        # A finished result counts on either route, but no run writes one that holds answers
        # from both.
        api_key = json.loads(json.dumps(capped))
        api_key["results"][1]["transport_provenance"] = {"authentication": "api_key"}
        with self.assertRaisesRegex(RuntimeError, "placements mix the api/subscription routes"):
            tester._validate_saved_result(api_key, expected, require_complete=True)
        api_key["results"][0]["transport_provenance"] = {"authentication": "api_key"}
        tester._validate_saved_result(api_key, expected, require_complete=True)
        filtered = json.loads(json.dumps(capped))
        filtered["results"][1]["finish_reason"] = "content_filter"
        with self.assertRaisesRegex(ValueError, "invalid finish_reason"):
            tester._validate_saved_result(
                filtered, expected, require_complete=True
            )

    def test_saved_result_accepts_changed_proxy_and_output_details_only(self):
        tester = ResumableTester.__new__(ResumableTester)
        tester.document_depth_percent_intervals = 1
        tester.model_config = {"max_tokens": 64000, "client_cloak_default": "off"}
        result = {
            "placement_index": 0,
            "response": "Yuki",
            "finish_reason": "stop",
            "completion_tokens": 1,
            "metric": 1,
        }
        expected = {
            "model_name": "claude_haiku_4.5",
            "model_config": {
                "model": "nolima-claude-haiku-4.5",
                "max_tokens": 64000,
                "temperature": None,
                "thinking_mode": "manual",
                "thinking_budget": 63808,
                "client_proxy_release": "v8.0.47",
                "client_proxy_sha256": "current-package-hash",
                "client_cloak_default": "off",
            },
            "resolved_model": "claude-haiku-4-5-20251001",
            "client_version": "0.117.0",
            "context_length": 250,
            "results": [result],
        }
        expected_hash = tester.get_hash(expected)

        saved = deepcopy(expected)
        saved["model_config"].update(
            max_tokens=32768,
            thinking_budget=32576,
            client_proxy_release="v7.2.84",
            client_proxy_sha256=None,
        )
        saved["resolved_model"] = "claude-haiku-4-5"
        saved["client_version"] = "0.116.0"
        saved["test_hash"] = tester.get_hash(saved)
        tester._validate_saved_result(saved, expected_hash, require_complete=True)

        for key, value in (("temperature", 0.0), ("thinking_mode", "disabled")):
            with self.subTest(key=key):
                conflicting = deepcopy(saved)
                conflicting["model_config"][key] = value
                conflicting["test_hash"] = tester.get_hash(conflicting)
                with self.assertRaisesRegex(RuntimeError, "semantic identity"):
                    tester._validate_saved_result(
                        conflicting, expected_hash, require_complete=True
                    )
        # A test_hash that its own fields do not give is refused too.
        forged = deepcopy(saved)
        forged["model_config"]["temperature"] = 0.0
        with self.assertRaisesRegex(RuntimeError, "semantic identity"):
            tester._validate_saved_result(forged, expected_hash, require_complete=True)

    def test_answers_cut_off_at_a_lower_cap_are_not_reused(self):
        tester = ResumableTester.__new__(ResumableTester)
        tester.document_depth_percent_intervals = 1

        def validate(saved_cap, current_cap, reason):
            tester.model_config = {"max_tokens": current_cap}
            data = {
                "model_config": {"max_tokens": saved_cap},
                "results": [
                    {"placement_index": 0, "response": "Yu", "finish_reason": reason, "metric": 0}
                ],
            }
            data["test_hash"] = tester.get_hash(data)
            return tester._validate_saved_result(data, data["test_hash"], require_complete=True)

        for current in (64000, None):
            with self.subTest(current=current):
                with self.assertRaisesRegex(RuntimeError, "cut off at max_tokens=192"):
                    validate(192, current, "max_tokens")
        # Answers that ended normally, and runs at the same or a lower cap, keep the result.
        validate(192, 64000, "end_turn")
        validate(192, 192, "max_tokens")
        validate(64000, 192, "length")

    def test_checkpoint_resumes_only_with_its_generation_settings(self):
        tester = ResumableTester.__new__(ResumableTester)
        tester.document_depth_percent_intervals = 2
        placement = {"placement_index": 0, "response": "Yuki", "finish_reason": "stop", "metric": 1}

        def validate(current):
            tester.model_config = current
            data = {
                "model_config": {"max_tokens": 32768, "thinking_budget": 32576},
                "results": [placement],
            }
            data["test_hash"] = tester.get_hash(data)
            return tester._validate_saved_result(data, data["test_hash"], require_complete=False)

        self.assertEqual(validate({"max_tokens": 32768, "thinking_budget": 32576}), {0: placement})
        for current in (
            {"max_tokens": 64000, "thinking_budget": 32576},
            {"max_tokens": 32768, "thinking_budget": 63808},
        ):
            with self.subTest(current=current):
                with self.assertRaisesRegex(RuntimeError, "checkpoint ran with"):
                    validate(current)

    def test_answers_returned_before_a_failure_are_checkpointed(self):
        tester, placements = three_placement_tester()
        with tempfile.TemporaryDirectory() as directory:
            partial = Path(directory) / "book.partial.json"
            completed = {}
            with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
                asyncio.run(tester._run_missing({"results": []}, placements, completed, partial))
            saved = json.loads(partial.read_text(encoding="utf-8"))
        self.assertEqual(sorted(completed), [1, 2])
        self.assertEqual([result["placement_index"] for result in saved["results"]], [1, 2])

    def test_a_stopping_worker_schedules_no_request(self):
        # SIGINT cancels the worker's task, which takes effect at its next await. A cancel that
        # arrives while placements are prepared must stop the run before any request starts.
        tester, placements = three_placement_tester()

        async def cancelled_before_dispatch(partial):
            asyncio.current_task().cancel()
            await tester._run_missing({"results": []}, placements, {}, partial)

        with tempfile.TemporaryDirectory() as directory:
            partial = Path(directory) / "book.partial.json"
            with self.assertRaises(asyncio.CancelledError):
                asyncio.run(cancelled_before_dispatch(partial))
            self.assertFalse(partial.exists())
        self.assertEqual(tester.api_connector.calls, [])

    def test_long_gemini_answer_is_a_valid_result(self):
        job = {
            "model": "gemini_3.6_flash",
            "suite": "hard_cot",
            "length": 250,
        }
        config = runner.build_model_config(job["model"], job["suite"], Path("status.json"))
        self.assertIsNone(config["max_tokens"])
        self.assertFalse(config["token_limit_enforced"])
        tester = ResumableTester.__new__(ResumableTester)
        tester.model_config = config
        tester.document_depth_percent_intervals = 1
        tester._validate_saved_placements(
            [
                {
                    "response": "Yuki",
                    "finish_reason": "stop",
                    "metric": 1,
                    "answer_tokens": 1537,
                    "reasoning_tokens": 12,
                    "completion_tokens": 1549,
                }
            ],
            require_complete=True,
        )
        with self.assertRaisesRegex(ValueError, "inconsistent Gemini token accounting"):
            tester._validate_saved_placements(
                [
                    {
                        "response": "Yuki",
                        "finish_reason": "stop",
                        "metric": 1,
                        "answer_tokens": 1537,
                        "reasoning_tokens": 12,
                        "completion_tokens": 9000,
                    }
                ],
                require_complete=True,
            )

    def test_gemini_usage_rejects_invalid_total_or_reasoning_counts(self):
        tester = ResumableTester.__new__(ResumableTester)
        tester.model_config = runner.build_model_config(
            "gemini_3.6_flash", "hard_cot", Path("status.json")
        )
        tester.document_depth_percent_intervals = 1
        response = {
            "response": "Yuki",
            "finish_reason": "stop",
            "metric": 1,
            "answer_tokens": 5,
            "reasoning_tokens": 2,
            "completion_tokens": 7,
        }
        tester._validate_saved_placements([response], require_complete=True)
        self.assertIsNone(gemini_usage_issue(response))
        for field in ("answer_tokens", "reasoning_tokens", "completion_tokens"):
            for malformed in (None, False, 1.5, "7", [], {}, -1):
                changed = {**response, field: malformed}
                with self.subTest(field=field, malformed=malformed):
                    with self.assertRaises(ValueError):
                        tester._validate_saved_placements([changed], require_complete=True)
                    self.assertIsNotNone(gemini_usage_issue(changed))
            changed = dict(response)
            changed.pop(field)
            with self.subTest(missing=field):
                with self.assertRaises(ValueError):
                    tester._validate_saved_placements([changed], require_complete=True)
                self.assertIsNotNone(gemini_usage_issue(changed))
        zero_usage = {**response, "answer_tokens": 0, "reasoning_tokens": 0, "completion_tokens": 0}
        tester._validate_saved_placements([zero_usage], require_complete=True)
        self.assertIsNone(gemini_usage_issue(zero_usage))

    def test_run_all_gives_each_book_its_seed_and_one_shared_haystack(self):
        class FakeTester:
            seen = []

            def __init__(self, **kwargs):
                self.haystack = kwargs["haystack"] or object()
                FakeTester.seen.append(
                    (kwargs["test_name"], kwargs["seed"], Path(kwargs["haystack_path"]).name, self.haystack)
                )
                FakeTester.retry_refusals = kwargs["retry_refusals"]

            async def evaluate_async(self):
                pass

        class FakeConnector:
            telemetry = None

            def __init__(self, **config):
                pass

            async def aclose(self):
                pass

        def run(base_seed):
            FakeTester.seen = []
            test = {
                "test_name": "fixture",
                "system_prompt": "",
                "task_template": "{haystack}",
                "gold_answers": "",
                "character_set": "",
                "needle": "needle",
                "retrieval_question": "Who?",
                "distractor": None,
                "seed": base_seed + 408,
            }
            other = {**test, "test_name": "other", "seed": base_seed + 401}
            with tempfile.TemporaryDirectory() as directory:
                (Path(directory) / "fake.json").write_text(
                    json.dumps({"max_tokens": 1, "api_provider": "openai"}), encoding="utf-8"
                )
                args = SimpleNamespace(
                    model_name="fake",
                    model_configs_dir=directory,
                    haystack_dir=directory,
                    parent_results_dir=directory,
                    use_default_system_prompt=True,
                    context_length=250,
                    document_depth_percent_min=0,
                    document_depth_percent_max=100,
                    document_depth_percent_intervals=1,
                    shift=0,
                    static_depth=-1,
                    metric="contains",
                    log_placements_dir="",
                    suite="full_regular",
                    prompt_mode="regular",
                    base_seed=base_seed,
                    retry_refusals=True,
                )
                with (
                    mock.patch.object(cliproxy_evaluate, "CLIProxyConnector", FakeConnector),
                    mock.patch.object(cliproxy_evaluate, "ResumableTester", FakeTester),
                ):
                    asyncio.run(cliproxy_evaluate.run_all(args, [test, other], ["a.txt", "b.txt"]))
            return FakeTester.seen

        seen = run(42)
        self.assertIs(FakeTester.retry_refusals, True)
        self.assertEqual(
            [(name, seed, book) for name, seed, book, _haystack in seen],
            [("fixture", 450, "a.txt"), ("other", 443, "a.txt"), ("fixture", 451, "b.txt"), ("other", 444, "b.txt")],
        )
        # Each book is loaded once for all its tests, so it is tokenized once.
        self.assertIs(seen[0][3], seen[1][3])
        self.assertIs(seen[2][3], seen[3][3])
        self.assertIsNot(seen[0][3], seen[2][3])
        self.assertEqual([seed for _name, seed, _book, _haystack in run(43)], [451, 444, 452, 445])

    def test_alias_in_a_response_becomes_the_provider_model(self):
        config = {"model": "nolima-gemini-3.6-flash", "provider_route": "gemini-3.6-flash-high"}
        self.assertEqual(
            cliproxy_evaluate.provider_model_name("nolima-gemini-3.6-flash", config),
            "gemini-3.6-flash-high",
        )
        self.assertEqual(
            cliproxy_evaluate.provider_model_name("gemini-3.8-flash-n", config), "gemini-3.8-flash-n"
        )
        self.assertEqual(
            cliproxy_evaluate.provider_model_name("local-model", {"model": "local-model"}), "local-model"
        )
        self.assertIsNone(cliproxy_evaluate.provider_model_name(None, config))

    def test_leftover_partial_beside_a_valid_result_is_removed(self):
        class FakeConnector:
            calls = 0

            def __init__(self, **config):
                self.SYSTEM_PROMPT = config["system_prompt"]
                self.tokenizer_type = "fake"
                self.tokenizer_model = "fake"
                self.token_count_scale_factor = 1.0
                self.client_version = "fake-1"
                self.telemetry = None

            def encode(self, text):
                return [ord(character) for character in text]

            def decode(self, tokens):
                return "".join(chr(token) for token in tokens)

            def token_count(self, text):
                return len(text)

            def recent_calls_per_second(self):
                return None

            async def generate_response(self, **kwargs):
                FakeConnector.calls += 1
                return {"response": "Yuki", "finish_reason": "stop", "completion_tokens": 1}

            async def aclose(self):
                return

        class FakeHaystack:
            def __init__(self, path):
                pass

            def get_hash(self):
                return "haystack-hash"

            def generate_w_needle_placement(self, **kwargs):
                return {"text": "PLACEMENT", "depth": kwargs["depth"]}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / "models"
            models.mkdir()
            (models / "fake.json").write_text(
                json.dumps(
                    {
                        "model": "fake-alias",
                        "api_provider": "fake",
                        "max_tokens": 192,
                        "temperature": 0,
                        "top_p": 1,
                        "system_prompt": runner.DEFAULT_SYSTEM_PROMPT,
                    }
                ),
                encoding="utf-8",
            )
            book = root / "book.txt"
            book.write_text("fixture", encoding="utf-8")
            results = root / "results"
            kwargs = {
                "model_name": "fake",
                "model_configs_dir": str(models),
                "needle": "needle",
                "haystack_path": str(book),
                "results_dir": str(results),
                "retrieval_question": "Who?",
                "gold_answers": json.dumps(["Yuki"]),
                "system_prompt": "",
                "use_default_system_prompt": True,
                "task_template": "{haystack}\n{question}",
                "context_length": 250,
                "document_depth_percent_intervals": 2,
                "metric": "contains",
                "test_name": "fixture",
            }
            canonical, partial = results / "book.json", results / "book.partial.json"
            with (
                mock.patch.object(cliproxy_evaluate, "CLIProxyConnector", FakeConnector),
                mock.patch.object(async_evaluate, "BookHaystack", FakeHaystack),
            ):
                ResumableTester(**kwargs).evaluate()
                saved = canonical.read_bytes()
                # A crash between writing the result and deleting the checkpoint.
                partial.write_bytes(saved)
                ResumableTester(**kwargs).evaluate()
                self.assertFalse(partial.exists())
                self.assertEqual(canonical.read_bytes(), saved)
                self.assertEqual(FakeConnector.calls, 2)

                # A hard kill between a write and its rename leaves the temporary file behind.
                stale = [results / ".book.json.k1ll3d00.tmp", results / ".book.partial.json.k1ll3d01.tmp"]
                other = results / ".book_2.json.k1ll3d02.tmp"
                for path in (*stale, other):
                    path.write_bytes(b"{")
                ResumableTester(**kwargs).evaluate()
                self.assertEqual([path.exists() for path in stale], [False, False])
                self.assertTrue(other.exists())
                other.unlink()
                self.assertEqual(FakeConnector.calls, 2)

                invalid = json.loads(saved)
                invalid["results"].pop()
                canonical.write_text(json.dumps(invalid), encoding="utf-8")
                partial.write_bytes(saved)
                with self.assertRaisesRegex(RuntimeError, "conflicts|incomplete"):
                    ResumableTester(**kwargs).evaluate()
                self.assertTrue(partial.exists())
            self.assertEqual(FakeConnector.calls, 2)

    def test_saved_result_must_match_the_route_and_recorded_cloak(self):
        tester = ResumableTester.__new__(ResumableTester)
        tester.document_depth_percent_intervals = 1
        subscription = {"api_provider": "cliproxy-anthropic", "client_cloak_default": "on"}
        api = {**subscription, "client_authentication": "api_key"}
        placement = {
            "placement_index": 0,
            "response": "Yuki",
            "finish_reason": "end_turn",
            "metric": 1,
        }
        api_placement = {**placement, "transport_provenance": {"authentication": "api_key"}}

        def validate(config, results, require_complete=False, skipped=None):
            tester.model_config = config
            data = {
                "model_config": {"api_provider": "cliproxy-anthropic", "client_cloak_default": "on"},
                "results": results,
            }
            if skipped is not None:
                data["skipped_placements"] = skipped
            data["test_hash"] = tester.get_hash(data)
            return tester._validate_saved_result(
                data, data["test_hash"], require_complete=require_complete
            )

        self.assertEqual(validate(subscription, [placement]), {0: placement})
        self.assertEqual(validate(api, [api_placement]), {0: api_placement})
        # A cloak-on subscription checkpoint cannot continue through the API-key route.
        with self.assertRaisesRegex(RuntimeError, "subscription route; this run uses api"):
            validate(api, [placement])
        with self.assertRaisesRegex(RuntimeError, "api route; this run uses subscription"):
            validate(subscription, [api_placement])
        # A checkpoint holding only refusals keeps to the route that sent them.
        refusal = {"placement_index": 0, "status_code": 400, "category": "cyber"}
        for route, other in (("subscription", api), ("api", subscription)):
            with self.subTest(route=route):
                self.assertEqual(validate({"api": api, "subscription": subscription}[route], [],
                                          skipped=[{**refusal, "route": route}]), {})
                with self.assertRaisesRegex(RuntimeError, f"{route} route; this run uses"):
                    validate(other, [], skipped=[{**refusal, "route": route}])
        # A complete result gets no new placements, so another route only skips it.
        self.assertEqual(validate(api, [placement], require_complete=True), {0: placement})
        with self.assertRaisesRegex(RuntimeError, "ran with cloak default on"):
            validate({"api_provider": "cliproxy-anthropic"}, [placement])

    def test_result_config_keeps_only_listed_keys(self):
        config = runner.build_model_config("gemini_3.6_flash", "full_regular", Path("status.json"))
        private = {"project_ID": "my-project", "location": "us-central1", "region": "eu-west1"}
        public = public_model_config({**config, **private})
        self.assertEqual(public, public_model_config(config))
        self.assertFalse(set(private) & set(public))

    def test_public_config_keys_are_exactly_the_keys_runs_record(self):
        # Settings only the worker uses, labels and secrets, which results never record.
        unrecorded = {
            "api_key",
            "api_key_env",
            "api_url",
            "api_url_env",
            "benchmark_model_id",
            "benchmark_prompt_mode",
            "client_authentication",
            "client_proxy_installation",
            "client_proxy_version_policy",
            "client_request_model",
            "cliproxy_payload_override",
            "effective_effort",
            "empty_response_retries",
            "event_log_file",
            "max_retries",
            "provider_model_family",
            "provider_surface",
            "reasoning_class",
            "reasoning_control",
            "reasoning_disable_supported",
            "reasoning_policy",
            "reasoning_state",
            "requested_model",
            "route_attestation_sha256",
            "run_id",
            "sampling_controls",
            "status_file",
            "system_prompt",
            "timeout",
            "token_limit_enforced",
            "transport",
            "transport_binding_id",
            "upstream_model",
        }
        recorded = set()
        for model in runner.MODEL_VARIANTS:
            for suite in runner.SUITES:
                for route in ("subscription", "api"):
                    binding = {"model_id": model}
                    if route == "api":
                        binding.update(authentication="api_key", request_model="prefix/alias-api")
                    config = runner.build_model_config(
                        model,
                        suite,
                        Path("status.json"),
                        Path("events.jsonl"),
                        runner.generate_run_id(),
                        ("8.0.47", "0" * 64),
                        {"sha256": "0" * 64, "bindings": [binding], "cloak_default": "off"},
                    )
                    with self.subTest(model=model, suite=suite, route=route):
                        self.assertEqual(set(config) - PUBLIC_CONFIG_KEYS, set(config) & unrecorded)
                    recorded |= set(public_model_config(config))
        self.assertEqual(recorded, PUBLIC_CONFIG_KEYS)


class NoticeTests(unittest.TestCase):
    def test_adobe_notices_stay_in_the_modules_that_adapt_upstream_code(self):
        notice = (
            "# Copyright 2022 Adobe\n# All Rights Reserved.\n\n"
            "# NOTICE: Adobe permits you to use, modify, and distribute this file in\n"
            "# accordance with the terms of the Adobe license agreement accompanying\n"
            "# it.\n"
        )
        for name in ("cliproxy_api_connector.py", "cliproxy_evaluate.py"):
            with self.subTest(name):
                text = (runner.PACKAGE_DIR / name).read_text(encoding="utf-8")
                self.assertTrue(text.startswith(notice))


if __name__ == "__main__":
    unittest.main()
