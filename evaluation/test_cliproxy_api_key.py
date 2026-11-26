"""Offline checks for the Claude API-key route and the cloak choice."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import async_evaluate
from benchmark_common import public_model_config
import cliproxy_doctor as doctor_module
import cliproxy_evaluate
import run_benchmark as runner
from test_cliproxy_api_connector import bare_connector


class APIKeyContinuationTests(unittest.TestCase):
    def proxy_config(self):
        return {
            "config-version": 8,
            "oauth": {
                "auth-dir": "/nonexistent-nolima-test-auth",
                "model-alias": doctor_module.expected_alias_section(),
            },
            "upstream": {"claude": {"disable-claude-cloak-mode": False}},
            "api-keys": {
                "claude": [
                    {
                        "name": "fable-api",
                        "prefix": "fable-api",
                        "request-retry": 0,
                        "headers": {"anthropic-workspace-id": "wrkspc_fixture"},
                        "models": [
                            {
                                "name": "claude-fable-5",
                                "alias": "nolima-claude-fable-5-api",
                            }
                        ],
                        "keys": [
                            {"api-key": "fixture-secret", "cloak": {"mode": "never"}}
                        ],
                    }
                ]
            },
        }

    def attest(self, config=None, models=None, route="api", cloak="off"):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "proxy.yaml"
            path.write_text(yaml.safe_dump(config or self.proxy_config()))
            return doctor_module.attest_cliproxy_bindings(
                path, models or ["claude_fable_5"], route, cloak
            )

    def test_v8_oauth_routes_remain_compatible(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "proxy.yaml"
            path.write_text(yaml.safe_dump(self.proxy_config()))
            result = doctor_module.attest_cliproxy_bindings(path, ["claude_fable_5"])
            self.assertEqual(
                result["bindings"][0]["client_alias"], "nolima-claude-fable-5"
            )
            self.assertNotIn("request_model", result["bindings"][0])

    def test_cloak_choice_picks_its_own_api_group(self):
        config = self.proxy_config()
        cloaked = deepcopy(config["api-keys"]["claude"][0])
        cloaked.update(name="fable-api-cloaked", prefix="fable-cloaked")
        cloaked["keys"][0].update({"api-key": "second-fixture-secret", "cloak": {"mode": "always"}})
        config["api-keys"]["claude"].append(cloaked)
        plain = self.attest(config, cloak="off")
        self.assertEqual(plain["bindings"][0]["request_model"], "fable-api/nolima-claude-fable-5-api")
        self.assertEqual(plain["cloak_default"], "off")
        on = self.attest(config, cloak="on")
        self.assertEqual(on["bindings"][0]["request_model"], "fable-cloaked/nolima-claude-fable-5-api")
        self.assertEqual(on["cloak_default"], "on")
        self.assertNotEqual(plain["sha256"], on["sha256"])

    def test_cloak_groups_sharing_a_key_are_refused(self):
        config = self.proxy_config()
        cloaked = deepcopy(config["api-keys"]["claude"][0])
        cloaked.update(name="fable-api-cloaked", prefix="fable-cloaked")
        cloaked["keys"][0]["cloak"]["mode"] = "always"
        config["api-keys"]["claude"].append(cloaked)
        for choice in ("on", "off"):
            with self.subTest(choice), self.assertRaisesRegex(RuntimeError, "its own API key"):
                self.attest(config, cloak=choice)

    def test_missing_cloak_group_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "cloak.mode=always"):
            self.attest(cloak="on")

    def test_api_route_needs_a_cloak_choice(self):
        with self.assertRaisesRegex(RuntimeError, "--cloak"):
            self.attest(cloak=None)

    def test_subscription_cloak_choice_must_match_the_proxy_default(self):
        self.assertEqual(self.attest(route="subscription", cloak="on")["cloak_default"], "on")
        self.assertEqual(self.attest(route="subscription", cloak=None)["cloak_default"], "on")
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            self.attest(route="subscription", cloak="off")

    def test_prompt_size_jumps_are_counted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            sizes = [176_410, 176_411, 176_412, 176_537, 176_413]
            path.write_text(json.dumps({"results": [{"prompt_tokens": size} for size in sizes]}))
            self.assertEqual(runner.prompt_size_jumps(path), 1)
            path.write_text(json.dumps({"results": []}))
            self.assertEqual(runner.prompt_size_jumps(path), 0)

    def test_cloak_choice_is_refused_without_a_claude_model(self):
        with self.assertRaisesRegex(RuntimeError, "only applies to Claude"):
            self.attest(models=["gpt_5.6_luna"], route="subscription", cloak="on")

    def test_api_route_is_pinned_without_persisting_credentials(self):
        result = self.attest()
        binding = result["bindings"][0]
        self.assertEqual(
            binding["request_model"], "fable-api/nolima-claude-fable-5-api"
        )
        self.assertEqual(binding["client_alias"], "nolima-claude-fable-5")
        self.assertEqual(binding["provider_route"], "claude-fable-5")
        self.assertEqual(binding["authentication"], "api_key")
        serialized = json.dumps(result)
        for private in (
            "fixture-secret",
            "wrkspc_fixture",
            "/nonexistent",
            "proxy.yaml",
        ):
            self.assertNotIn(private, serialized)

    def competing_group(self, config, **key_overrides):
        """Add a cloak-on group with its own prefix and key, and the given key overrides."""
        other = deepcopy(config["api-keys"]["claude"][0])
        other.update(name="fable-api-cloaked", prefix="fable-cloaked")
        other["keys"][0] = {
            "api-key": "second-fixture-secret",
            "cloak": {"mode": "always"},
            **key_overrides,
        }
        config["api-keys"]["claude"].append(other)
        return other

    def test_unsafe_or_ambiguous_api_groups_fail_closed(self):
        mapping = {"name": "claude-fable-5", "alias": "nolima-claude-fable-5-api"}
        mutations = {
            "missing prefix": lambda c, g: g.pop("prefix"),
            "unsafe prefix": lambda c, g: g.update(prefix="../oauth"),
            "missing key": lambda c, g: g.update(keys=[]),
            "multiple keys": lambda c, g: g["keys"].append(deepcopy(g["keys"][0])),
            "missing mapping": lambda c, g: g.update(models=[]),
            "malformed mappings": lambda c, g: g.update(models=["invalid"]),
            "malformed key": lambda c, g: g.update(keys=["invalid"]),
            "different upstream": lambda c, g: g["models"][0].update(
                name="claude-fable-5-1"
            ),
            "rewritten identity": lambda c, g: g["models"][0].update(
                {"force-mapping": True}
            ),
            "cloaking enabled": lambda c, g: g["keys"][0]["cloak"].update(mode="auto"),
            "CLI fingerprint": lambda c, g: g["keys"][0].update(
                {"fingerprint-profile": "claude-code-cli"}
            ),
            "hidden retries": lambda c, g: g.update({"request-retry": 3}),
            "per-key hidden retries": lambda c, g: g["keys"][0].update(
                {"request-retry": 3}
            ),
            "custom endpoint": lambda c, g: g.update(
                {"base-url": "https://example.invalid"}
            ),
            "per-key models": lambda c, g: g["keys"][0].update(models=[]),
            "per-key prefix": lambda c, g: g["keys"][0].update(prefix="fable-api"),
            "duplicate mapping": lambda c, g: g["models"].append(deepcopy(g["models"][0])),
            "duplicate prefix": lambda c, g: c["api-keys"].update(
                gemini=[{"prefix": "fable-api"}]
            ),
            "duplicate group": lambda c, g: c["api-keys"]["claude"].append(deepcopy(g)),
            "other API alias collision": lambda c, g: c["api-keys"].update(
                gemini=[
                    {
                        "models": [
                            {"alias": "nolima-claude-fable-5-api", "name": "wrong"}
                        ],
                        "keys": [{"api-key": "gemini-fixture-secret"}],
                    }
                ]
            ),
            "v7 list alias collision": lambda c, g: c.update(
                {"codex-api-key": [{"api-key": "codex-fixture-secret", "models": [mapping]}]}
            ),
            "v7 list beside another v8 family": lambda c, g: (
                c.update({"codex-api-key": [{"api-key": "codex-fixture-secret", "models": [mapping]}]}),
                c["api-keys"].update(gemini=[]),
            ),
            "per-key prefix collision": lambda c, g: self.competing_group(c, prefix="fable-api"),
            "per-key prefix and models collision": lambda c, g: self.competing_group(
                c, prefix="fable-api", models=[mapping]
            ).update(models=[]),
            "OAuth alias collision": lambda c, g: c["oauth"]["model-alias"][
                "claude"
            ].append(
                {
                    "name": "claude-fable-5",
                    "alias": "fable-api/nolima-claude-fable-5-api",
                }
            ),
        }
        # Each case names its own refusal, so a case cannot pass on an earlier check.
        no_group = "Expected one Claude API-key group with cloak.mode=never, found 0"
        differs = "mapping differs from the registry binding"
        other_credential = "alias overlaps another API-key credential"
        expected = {
            "missing prefix": "unique, nonempty model prefix",
            "unsafe prefix": "unique, nonempty model prefix",
            "missing key": no_group,
            "multiple keys": "exactly one configured key",
            "missing mapping": differs,
            "malformed mappings": "must be a list of mappings",
            "malformed key": no_group,
            "different upstream": differs,
            "rewritten identity": "preserve the upstream response model",
            "cloaking enabled": no_group,
            "CLI fingerprint": "CLI fingerprint",
            "hidden retries": "request-retry=0",
            "per-key hidden retries": "request-retry=0",
            "custom endpoint": "official Anthropic endpoint",
            "per-key models": "Per-key model or prefix overrides",
            "per-key prefix": "Per-key model or prefix overrides",
            "duplicate mapping": differs,
            "duplicate prefix": "prefix is shared by multiple provider groups",
            "duplicate group": "cloak.mode=never, found 2",
            "other API alias collision": other_credential,
            "v7 list alias collision": other_credential,
            "v7 list beside another v8 family": other_credential,
            "per-key prefix collision": other_credential,
            "per-key prefix and models collision": other_credential,
            "OAuth alias collision": "alias overlaps an OAuth alias",
        }
        self.assertEqual(set(expected), set(mutations))
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                config = self.proxy_config()
                mutate(config, config["api-keys"]["claude"][0])
                with self.assertRaisesRegex(RuntimeError, expected[name]):
                    self.attest(config)

    def test_api_group_base_url_may_be_empty_but_must_be_text(self):
        config = self.proxy_config()
        config["api-keys"]["claude"][0]["base-url"] = None
        self.attest(config)
        config["api-keys"]["claude"][0]["base-url"] = 7
        with self.assertRaisesRegex(RuntimeError, "official Anthropic endpoint"):
            self.attest(config)

    def test_key_level_endpoint_fingerprint_and_cloak_options_are_refused(self):
        refused = {
            "key base-url": (
                lambda g: g["keys"][0].update({"base-url": "https://example.invalid"}),
                "official Anthropic endpoint",
            ),
            "group fingerprint": (
                lambda g: g.update({"fingerprint-profile": "claude-code-cli"}),
                "CLI fingerprint",
            ),
            "blank key": (
                lambda g: g["keys"][0].update({"api-key": "  "}),
                "exactly one configured key",
            ),
            "strict mode": (
                lambda g: g["keys"][0]["cloak"].update({"strict-mode": True}),
                "strict-mode or sensitive-words",
            ),
            "sensitive words": (
                lambda g: g["keys"][0]["cloak"].update({"sensitive-words": ["x"]}),
                "strict-mode or sensitive-words",
            ),
        }
        for name, (mutate, message) in refused.items():
            with self.subTest(name):
                config = self.proxy_config()
                mutate(config["api-keys"]["claude"][0])
                with self.assertRaisesRegex(RuntimeError, message):
                    self.attest(config)
        isolated = self.attest()
        accepted = {
            "empty key base-url": lambda g: g["keys"][0].update({"base-url": ""}),
            "official key base-url": lambda g: g["keys"][0].update(
                {"base-url": "https://api.anthropic.com/"}
            ),
            "cloak options off": lambda g: g["keys"][0]["cloak"].update(
                {"strict-mode": False, "sensitive-words": []}
            ),
        }
        for name, mutate in accepted.items():
            with self.subTest(name):
                config = self.proxy_config()
                mutate(config["api-keys"]["claude"][0])
                self.assertEqual(self.attest(config), isolated)

    def test_another_group_whose_keys_are_not_a_list_is_refused(self):
        config = self.proxy_config()
        config["api-keys"]["claude"].append({"name": "broken", "prefix": "broken", "keys": "x"})
        with self.assertRaisesRegex(RuntimeError, "must be a list"):
            self.attest(config)

    def test_competing_key_without_the_request_model_is_accepted(self):
        isolated = self.attest()
        for name, overrides in (
            ("own prefix", {}),
            ("shared prefix, no models", {"prefix": "fable-api", "models": []}),
            ("null overrides", {"prefix": None, "models": None}),
        ):
            with self.subTest(name):
                config = self.proxy_config()
                self.competing_group(config, **overrides)
                self.assertEqual(self.attest(config, cloak="off"), isolated)

    def test_v7_lists_replaced_by_a_v8_family_are_ignored(self):
        isolated = self.attest()
        colliding = {"api-key": "old-fixture-secret", "prefix": "fable-api", "models": [
            {"name": "claude-fable-5", "alias": "nolima-claude-fable-5-api"}
        ]}
        unrelated = [{"keys": [{"api-key": "codex-fixture-secret"}], "models": [{"name": "x", "alias": "y"}]}]
        for name, family, v8_codex in (
            ("empty v8 family", "codex-api-key", []),
            ("populated v8 family", "codex-api-key", unrelated),
            ("v8 claude family", "claude-api-key", None),
        ):
            with self.subTest(name):
                config = self.proxy_config()
                config[family] = [deepcopy(colliding)]
                if v8_codex is not None:
                    config["api-keys"]["codex"] = v8_codex
                self.assertEqual(self.attest(config, cloak="off"), isolated)

    def test_api_route_reads_no_credential_files(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.proxy_config()
            config["oauth"]["auth-dir"] = directory
            credential = Path(directory) / "oauth.json"
            credential.write_text(
                json.dumps({"prefix": "fable-api", "access_token": "fixture-oauth-secret"})
            )
            read_text = Path.read_text

            def read_config_only(candidate, *args, **kwargs):
                self.assertNotEqual(candidate, credential)
                return read_text(candidate, *args, **kwargs)

            with mock.patch.object(Path, "read_text", new=read_config_only):
                result = self.attest(config)
        self.assertEqual(
            result["bindings"][0]["request_model"], "fable-api/nolima-claude-fable-5-api"
        )

    def test_api_route_rejects_non_claude_models(self):
        with self.assertRaisesRegex(RuntimeError, "Claude models"):
            self.attest(models=["gpt_5.6_luna"])
        with self.assertRaisesRegex(RuntimeError, "Claude models"):
            self.attest(models=["claude_fable_5", "gpt_5.6_luna"])

    def test_model_config_preserves_semantics_and_keeps_runtime_route_private(self):
        original = runner.build_model_config(
            "claude_fable_5", "hard_cot", Path("status.json")
        )
        api = runner.build_model_config(
            "claude_fable_5",
            "hard_cot",
            Path("status.json"),
            route_attestation=self.attest(),
        )
        self.assertEqual(api["model"], original["model"])
        self.assertEqual(api["max_tokens"], 128_000)
        self.assertEqual(api["effort"], "max")
        self.assertEqual(
            api["client_request_model"], "fable-api/nolima-claude-fable-5-api"
        )
        public = public_model_config(api)
        self.assertNotIn("client_request_model", public)
        self.assertNotIn("client_authentication", public)
        public.pop("client_cloak_default")
        self.assertEqual(public, public_model_config(original))

    def test_native_payload_changes_only_model_routing_and_rejects_wrong_model(self):
        completion = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="Yuki")],
            usage=SimpleNamespace(input_tokens=10, output_tokens=1),
            stop_reason="end_turn",
            model="claude-fable-5",
        )
        params = []
        for api_key in (False, True):
            config = {"thinking_mode": "always", "effort": "max"}
            if api_key:
                config.update(
                    client_request_model="fable-api/nolima-claude-fable-5-api",
                    client_authentication="api_key",
                    provider_route="claude-fable-5",
                )
            create = mock.AsyncMock(return_value=completion)
            connector = bare_connector(
                "cliproxy-anthropic",
                config,
                SimpleNamespace(messages=SimpleNamespace(create=create)),
            )
            connector.model = "nolima-claude-fable-5"
            asyncio.run(connector.generate_response("SYSTEM", "USER", max_tokens=32768))
            params.append(create.call_args.kwargs)
        self.assertEqual(params[1]["model"], "fable-api/nolima-claude-fable-5-api")
        params[1]["model"] = params[0]["model"]
        self.assertEqual(params[0], params[1])
        completion.model = "claude-fable-5-1"
        with self.assertRaisesRegex(RuntimeError, "differs from the attested"):
            asyncio.run(connector.generate_response("SYSTEM", "USER", max_tokens=32768))

    def test_oauth_partial_resumes_only_on_its_route_and_canonical_is_untouched(self):
        class StubConnector:
            SYSTEM_PROMPT = runner.DEFAULT_SYSTEM_PROMPT
            tokenizer_type = "fake"
            tokenizer_model = "fake"
            token_count_scale_factor = 1.3
            client_version = "stub"
            telemetry = None

            def __init__(self):
                self.calls = 0

            def encode(self, text):
                return list(text)

            def decode(self, tokens):
                return "".join(tokens)

            def token_count(self, text):
                return len(text)

            def recent_calls_per_second(self):
                return None

            async def generate_response(self, **kwargs):
                self.calls += 1
                return {
                    "response": "Yuki",
                    "prompt_tokens": 10,
                    "completion_tokens": 1,
                    "total_tokens": 11,
                    "finish_reason": "end_turn",
                    "resolved_model": "claude-fable-5",
                }

        class StubHaystack:
            def __init__(self, path):
                pass

            def get_hash(self):
                return "fixture-haystack"

            def generate_w_needle_placement(self, **kwargs):
                return {"text": "fixture", "depth": kwargs["depth"]}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_path = root / "models/claude_fable_5.json"
            model_path.parent.mkdir()
            model_path.write_text("{}")
            book = root / "rand_book_5.txt"
            book.write_text("fixture")
            # A subscription run with the API route's cloak default.
            old_config = runner.build_model_config(
                "claude_fable_5",
                "full_regular",
                root / "status.json",
                route_attestation={
                    "sha256": "0" * 64,
                    "bindings": [{"model_id": "claude_fable_5"}],
                    "cloak_default": "off",
                },
            )
            api_config = runner.build_model_config(
                "claude_fable_5",
                "full_regular",
                root / "status.json",
                route_attestation=self.attest(),
            )
            connector = StubConnector()
            kwargs = {
                "model_name": "claude_fable_5",
                "model_configs_dir": str(model_path.parent),
                "needle": "needle",
                "haystack_path": str(book),
                "results_dir": str(root / "results"),
                "retrieval_question": "Who?",
                "system_prompt": "",
                "use_default_system_prompt": True,
                "task_template": "{haystack}\n{question}",
                "context_length": 64000,
                "document_depth_percent_intervals": 11,
                "gold_answers": '["Yuki"]',
                "metric": "contains",
                "api_connector": connector,
            }
            with mock.patch.object(async_evaluate, "BookHaystack", StubHaystack):
                old_tester = cliproxy_evaluate.ResumableTester(
                    **kwargs, model_config=old_config
                )
                saved = old_tester._base_output()
                saved["test_hash"] = old_tester.get_hash(saved)
                original_answer = {
                    "placement_index": 0,
                    "response": "Yuki",
                    "metric": 1,
                    "finish_reason": "end_turn",
                    "completion_tokens": 1,
                    "resolved_model": "claude-fable-5",
                }
                saved["results"] = [deepcopy(original_answer)]
                partial = root / "results/rand_book_5.partial.json"
                cliproxy_evaluate.atomic_write_json(partial, saved)
                api_tester = cliproxy_evaluate.ResumableTester(
                    **kwargs, model_config=api_config
                )
                # The route is not part of a result's identity.
                self.assertEqual(
                    saved["test_hash"], api_tester.get_hash(api_tester._base_output())
                )
                with self.assertRaisesRegex(RuntimeError, "subscription route; this run uses api"):
                    asyncio.run(api_tester.evaluate_async())
                self.assertEqual(connector.calls, 0)
                self.assertTrue(partial.exists())
                asyncio.run(
                    cliproxy_evaluate.ResumableTester(
                        **kwargs, model_config=old_config
                    ).evaluate_async()
                )
                self.assertEqual(connector.calls, 10)
                canonical = root / "results/rand_book_5.json"
                result = json.loads(canonical.read_text())
                self.assertEqual(result["results"][0], original_answer)
                self.assertEqual(len(result["results"]), 11)
                self.assertEqual(
                    list(runner._contains_private_metadata(result)),
                    [],
                )
                self.assertEqual(result["test_hash"], saved["test_hash"])
                self.assertFalse(partial.exists())
                self.assertFalse(
                    any("transport_provenance" in answer for answer in result["results"])
                )
                # The API-key route skips the complete result and sends nothing.
                digest = hashlib.sha256(canonical.read_bytes()).hexdigest()
                asyncio.run(api_tester.evaluate_async())
                self.assertEqual(connector.calls, 10)

                self.assertEqual(
                    hashlib.sha256(canonical.read_bytes()).hexdigest(), digest
                )
                # A reasoning change must still reject an existing file, even
                # though another route may skip it.
                bad_config = dict(api_config, effort="high")
                with self.assertRaisesRegex(RuntimeError, "semantic identity"):
                    asyncio.run(
                        cliproxy_evaluate.ResumableTester(
                            **kwargs, model_config=bad_config
                        ).evaluate_async()
                    )
                self.assertEqual(connector.calls, 10)

                canonical.unlink()
                asyncio.run(api_tester.evaluate_async())
                self.assertEqual(connector.calls, 21)
                for answer in json.loads(canonical.read_text())["results"]:
                    self.assertEqual(
                        answer["transport_provenance"]["authentication"], "api_key"
                    )

    def test_malformed_yaml_does_not_disclose_secret_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text('api-keys: ["fixture-secret"\n')
            with self.assertRaisesRegex(
                RuntimeError, "^Cannot parse CLIProxy configuration$"
            ) as error:
                doctor_module.attest_cliproxy_bindings(
                    path, ["claude_fable_5"], route="api", cloak="off"
                )
            self.assertNotIn("fixture-secret", str(error.exception))


if __name__ == "__main__":
    unittest.main()
