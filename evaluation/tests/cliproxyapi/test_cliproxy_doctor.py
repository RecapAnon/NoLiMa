"""Offline tests for CLIProxy configuration, install checks, route attestation and doctor."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import httpx
import yaml

from cliproxyapi import cliproxy_doctor as doctor_module
from cliproxyapi import run_benchmark as runner


class CLIProxyDoctorTests(unittest.TestCase):
    maxDiff = None

    def example_config(self):
        return yaml.safe_load(
            (runner.PACKAGE_DIR / "cliproxy.example.yaml").read_text(encoding="utf-8")
        )

    def attest_config(self, config, models, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            return doctor_module.attest_cliproxy_bindings(path, models, **kwargs)

    @contextlib.contextmanager
    def offline_doctor(self, available, install=None):
        """Replace the books, tokenizer, binary and proxy that doctor() reads for Claude Haiku."""

        class FakeTokenizer:
            def encode(self, text, **kwargs):
                return list(text)

        with tempfile.TemporaryDirectory() as directory:
            books = []
            for index in range(5):
                path = Path(directory) / f"book-{index}.txt"
                path.write_text("x" * 2000, encoding="utf-8")
                books.append(path)
            with (
                mock.patch.object(runner, "haystack_files", return_value=books),
                mock.patch.object(doctor_module, "verify_proxy_install", return_value=install),
                mock.patch.object(
                    doctor_module,
                    "proxy_settings",
                    return_value=("http://127.0.0.1:8317", "local-key"),
                ),
                mock.patch.object(doctor_module, "proxy_model_ids", return_value=available),
                mock.patch(
                    "transformers.AutoTokenizer.from_pretrained", return_value=FakeTokenizer()
                ),
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                yield Path(directory), output

    def test_cliproxy_route_attestation_is_sanitized_and_exact(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.yaml"
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "api-keys": ["do-not-persist"],
                        "auth-dir": "/home/private-user/oauth",
                        "oauth-model-alias": doctor_module.expected_alias_section(),
                        "payload": self.example_config()["requests"]["payload"],
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            result = doctor_module.attest_cliproxy_bindings(
                config_path, ["gpt_5.6_luna", "gemini_3.6_flash"]
            )
            serialized = json.dumps(result, sort_keys=True)
            self.assertRegex(result["sha256"], r"^[0-9a-f]{64}$")
            self.assertNotIn("do-not-persist", serialized)
            self.assertNotIn("private-user", serialized)
            self.assertNotIn(str(config_path), serialized)
            broken = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            broken["oauth-model-alias"]["codex"][2]["name"] = "wrong-route"
            config_path.write_text(yaml.safe_dump(broken), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "expected codex/gpt-5.6-luna"):
                doctor_module.attest_cliproxy_bindings(config_path, ["gpt_5.6_luna"])

    def test_subscription_alias_must_not_also_be_served_by_an_api_key(self):
        alias = runner.MODEL_VARIANTS["claude_haiku_4.5"]["model"]
        shared = {"name": "claude-haiku-4-5-20251001", "alias": alias}
        cases = {
            "v8 group": {"api-keys": {"claude": [{"keys": [{"api-key": "k"}], "models": [shared]}]}},
            "v8 prefixed group": {
                "api-keys": {"claude": [{"prefix": "p", "keys": [{"api-key": "k"}], "models": [shared]}]}
            },
            "v7 list": {"claude-api-key": [{"api-key": "k", "models": [shared]}]},
            "openai compatibility": {"openai-compatibility": [{"name": "x", "models": [shared]}]},
            # A mapping without an alias serves its upstream name.
            "name without an alias": {
                "api-keys": {"claude": [{"keys": [{"api-key": "k"}], "models": [{"name": alias}]}]}
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            base = {"oauth-model-alias": doctor_module.expected_alias_section()}
            for label, extra in cases.items():
                with self.subTest(label):
                    path.write_text(yaml.safe_dump({**base, **extra}), encoding="utf-8")
                    with self.assertRaisesRegex(RuntimeError, "also served by an API-key group"):
                        doctor_module.attest_cliproxy_bindings(path, ["claude_haiku_4.5"])
            # A prefixed group under force-model-prefix serves only prefix/alias.
            forced = {
                **base,
                **cases["v8 prefixed group"],
                "routing": {"force-model-prefix": True},
            }
            path.write_text(yaml.safe_dump(forced), encoding="utf-8")
            doctor_module.attest_cliproxy_bindings(path, ["claude_haiku_4.5"])

    def test_api_key_names_follow_each_keys_inherited_settings(self):
        alias = runner.MODEL_VARIANTS["claude_haiku_4.5"]["model"]
        models = [{"name": "claude-haiku-4-5-20251001", "alias": alias}]

        def names(*keys, **group):
            return doctor_module.api_key_model_names(
                {"routing": {"force-model-prefix": True},
                 "api-keys": {"claude": [{"prefix": "isolated", "models": models, **group, "keys": list(keys)}]}}
            )

        # A key's empty prefix replaces the group's, so it serves the bare alias.
        self.assertIn(alias, names({"api-key": "k", "prefix": ""}))
        # A null override inherits the group's prefix.
        self.assertEqual(names({"api-key": "k", "prefix": None}), {f"isolated/{alias}"})
        # A key's own model list replaces the group's.
        self.assertEqual(
            names({"api-key": "k", "models": [{"name": "other", "alias": "other-alias"}]}),
            {"isolated/other-alias"},
        )

    def test_api_key_group_without_keys_serves_no_alias(self):
        alias = runner.MODEL_VARIANTS["claude_haiku_4.5"]["model"]
        group = {"keys": [], "models": [{"name": "claude-haiku-4-5-20251001", "alias": alias}]}
        self.assertEqual(doctor_module.api_key_model_names({"api-keys": {"claude": [group]}}), set())
        # An OpenAI-compatibility group routes as a whole, keys or not.
        self.assertIn(alias, doctor_module.api_key_model_names({"api-keys": {"openai-compatibility": [group]}}))

    def test_v8_family_replaces_its_v7_list_even_when_empty(self):
        alias = runner.MODEL_VARIANTS["claude_haiku_4.5"]["model"]
        legacy = {"codex-api-key": [{"api-key": "fixture", "models": [{"name": "x", "alias": alias}]}]}
        self.assertIn(alias, doctor_module.api_key_model_names(legacy))
        for families in ({"codex": []}, {"codex": [{"keys": [{"api-key": "other"}], "models": []}]}):
            with self.subTest(families):
                self.assertEqual(doctor_module.api_key_model_names({**legacy, "api-keys": families}), set())
        # Another family does not replace it.
        self.assertIn(alias, doctor_module.api_key_model_names({**legacy, "api-keys": {"gemini": []}}))

    def test_secret_free_proxy_config_disables_fallbacks_and_injection_modes(self):
        config = yaml.safe_load(
            (runner.PACKAGE_DIR / "cliproxy.example.yaml").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(config["config-version"], 8)
        self.assertEqual(config["server"]["host"], "127.0.0.1")
        self.assertEqual(config["routing"]["retry"]["request-retry"], 0)
        self.assertEqual(config["routing"]["retry"]["max-retry-credentials"], 1)
        self.assertEqual(
            config["routing"]["cooldown"]["transient-error-cooldown-seconds"], -1
        )
        self.assertFalse(config["plugins"]["enabled"])
        self.assertTrue(config["upstream"]["claude"]["disable-claude-cloak-mode"])
        self.assertEqual(
            config["quota-exceeded"],
            {"switch-project": False, "switch-preview-model": False},
        )
        self.assertFalse(
            config["oauth"]["providers"]["antigravity"]["antigravity-credits"]
        )
        self.assertNotIn("codex-instructions-enabled", config)
        self.assertFalse(config["requests"]["passthrough-headers"])
        self.assertEqual(config["oauth"]["model-alias"], doctor_module.expected_alias_section())
        self.assertEqual(
            (doctor_module.cliproxy_client_url(config), doctor_module.cliproxy_client_key(config)),
            ("http://127.0.0.1:8317", "REPLACE_WITH_A_LONG_RANDOM_LOCAL_KEY"),
        )
        self.assertEqual(config["access"]["api-keys"], [doctor_module.EXAMPLE_CLIENT_KEY])
        self.assertEqual(doctor_module.proxy_config_warnings(config), [])
        self.assertIn(
            doctor_module.render_alias_block(),
            (runner.PACKAGE_DIR / "cliproxy.example.yaml").read_text(encoding="utf-8"),
        )
        override_rules = config["requests"]["payload"]["override"]
        self.assertEqual(len(override_rules), 4)
        self.assertEqual(
            override_rules[0]["models"][0],
            {
                "name": "nolima-codex-gpt-5.6-*",
                "protocol": "codex",
                "from-protocol": "responses",
                "headers": {
                    "X-NoLiMa-Transport": "benchmark-v1",
                    "X-NoLiMa-Reasoning-Effort": "none",
                },
            },
        )
        self.assertEqual(override_rules[0]["params"], {"reasoning.effort": "none"})
        self.assertEqual(override_rules[1]["params"], {"reasoning.effort": "max"})
        self.assertEqual(
            override_rules[2]["models"][0]["name"], "nolima-codex-gpt-6-astra"
        )
        self.assertEqual(override_rules[2]["params"], {"reasoning.effort": "low"})
        self.assertEqual(override_rules[3]["params"], {"reasoning.effort": "max"})
        self.assertFalse(
            any("max_output_tokens" in rule["params"] for rule in override_rules)
        )
        self.assertEqual(
            runner.REGISTRY["cliproxy_version_policy"],
            {
                "minimum": "7.2.84",
                "last_tested": "8.0.48",
            },
        )

    def test_version_probe_uses_the_hashed_file_even_without_a_directory(self):
        binary = Path("run_tests.py")
        directory = Path(__file__).resolve().parents[2]
        with contextlib.chdir(directory):
            with mock.patch.object(doctor_module.subprocess, "run") as run:
                run.return_value = SimpleNamespace(stdout="CLIProxyAPI Version: 8.0.48,", stderr="")
                doctor_module.verify_proxy_install(binary, hashlib.sha256(binary.read_bytes()).hexdigest())
            self.assertEqual(run.call_args.args[0], [str(binary.resolve()), "--version"])

    def test_proxy_release_is_portable_and_optional_hash_is_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "cliproxyapi"
            binary.write_bytes(b"portable-cliproxy-fixture")
            digest = hashlib.sha256(binary.read_bytes()).hexdigest()
            response = SimpleNamespace(
                    stdout="",
                    stderr=(
                        "CLIProxyAPI Version: 7.2.94, Commit: v7.2.94, "
                        "BuiltAt: fixture\n"
                    ),
                    returncode=2,
                )
            with mock.patch.object(
                doctor_module.subprocess,
                "run",
                return_value=response,
            ):
                self.assertEqual(
                    doctor_module.verify_proxy_install(binary, expected_sha256=digest),
                    ("7.2.94", digest),
                )
                with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                    doctor_module.verify_proxy_install(binary, expected_sha256="0" * 64)

    def test_proxy_release_minimum_rejects_old_but_allows_newer_versions(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "cliproxyapi"
            binary.write_bytes(b"fixture")
            for version in ("7.2.83", "6.99.99"):
                response = SimpleNamespace(
                    stdout=f"CLIProxyAPI Version: {version}, Commit: fixture\n",
                    stderr="",
                    returncode=0,
                )
                with mock.patch.object(
                    doctor_module.subprocess,
                    "run",
                    return_value=response,
                ):
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "below the supported minimum",
                    ):
                        doctor_module.verify_proxy_install(binary)
            for version in ("7.2.84", "7.10.0", "8.0.0", "8.0.10", "10.0.0"):
                response = SimpleNamespace(
                    stdout=f"CLIProxyAPI Version: {version}, Commit: fixture\n",
                    stderr="",
                    returncode=0,
                )
                with mock.patch.object(
                    doctor_module.subprocess,
                    "run",
                    return_value=response,
                ):
                    self.assertEqual(
                        doctor_module.verify_proxy_install(binary)[0],
                        version,
                    )

    @mock.patch.dict(os.environ, {"CLIPROXY_BIN": "", "CLIPROXY_EXPECTED_SHA256": ""})
    def test_proxy_binary_can_be_discovered_from_path_or_managed_externally(self):
        with mock.patch.object(doctor_module.shutil, "which", return_value=None):
            self.assertIsNone(doctor_module.verify_proxy_install())
            with self.assertRaisesRegex(RuntimeError, "binary"):
                doctor_module.verify_proxy_install(expected_sha256="a" * 64)
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "cliproxyapi"
            binary.write_bytes(b"fixture")
            response = SimpleNamespace(
                stdout="CLIProxyAPI Version: 7.2.94, Commit: v7.2.94\n",
                stderr="",
                returncode=0,
            )
            with (
                mock.patch.object(doctor_module.shutil, "which", return_value=str(binary)),
                mock.patch.object(doctor_module.subprocess, "run", return_value=response),
            ):
                self.assertEqual(
                    doctor_module.verify_proxy_install(),
                    ("7.2.94", hashlib.sha256(b"fixture").hexdigest()),
                )
            packaged = {"cli-proxy-api": str(binary)}
            with (
                mock.patch.object(doctor_module.shutil, "which", side_effect=packaged.get),
                mock.patch.object(doctor_module.subprocess, "run", return_value=response),
            ):
                self.assertEqual(doctor_module.verify_proxy_install()[0], "7.2.94")

    def test_client_settings_are_read_from_v8_and_v7_configs(self):
        v8 = {
            "access": {"api-keys": ["client-key"]},
            # Since v8 this mapping holds upstream provider keys, not client keys.
            "api-keys": {"claude": [{"keys": [{"api-key": "provider-key"}]}]},
            "server": {"host": "localhost", "port": 9000},
        }
        v7 = {"api-keys": ["client-key"], "host": "127.0.0.1", "port": 9001}
        cases = {
            "v8": (v8, ("http://localhost:9000", "client-key")),
            "v7": (v7, ("http://127.0.0.1:9001", "client-key")),
            "defaults": (
                {"access": {"api-keys": ["client-key"]}},
                ("http://127.0.0.1:8317", "client-key"),
            ),
            "wildcard bind": (
                {"access": {"api-keys": ["client-key"]}, "server": {"host": "0.0.0.0"}},
                ("http://127.0.0.1:8317", "client-key"),
            ),
            "ipv6": (
                {"access": {"api-keys": ["client-key"]}, "server": {"host": "::1"}},
                ("http://[::1]:8317", "client-key"),
            ),
            "v8 tls": (
                {"access": {"api-keys": ["client-key"]}, "server": {"tls": {"enable": True}}},
                ("https://127.0.0.1:8317", "client-key"),
            ),
            "v7 tls": (
                {**v7, "tls": {"enable": True}},
                ("https://127.0.0.1:9001", "client-key"),
            ),
            "v7 enable with a v8 tls map": (
                {"access": {"api-keys": ["client-key"]}, "tls": {"enable": True},
                 "server": {"tls": {"cert": "cert.pem"}}},
                ("https://127.0.0.1:8317", "client-key"),
            ),
            "v8 tls wins": (
                {**v8, "tls": {"enable": True}, "server": {**v8["server"], "tls": {"enable": False}}},
                ("http://localhost:9000", "client-key"),
            ),
        }
        for name, (config, expected) in cases.items():
            with self.subTest(name):
                self.assertEqual((doctor_module.cliproxy_client_url(config), doctor_module.cliproxy_client_key(config)), expected)

    def test_malformed_client_settings_are_refused_without_the_key(self):
        access = {"api-keys": ["client-secret"]}
        cases = (
            {},
            {"access": "client-secret"},
            {"access": {"api-keys": []}},
            {"access": {"api-keys": [""]}},
            {"access": {"api-keys": [{"key": "client-secret"}]}},
            {"api-keys": {"claude": []}},
            {"access": access, "server": "client-secret"},
            {"access": access, "server": {"port": "8317"}},
            {"access": access, "server": {"port": True}},
            {"access": access, "server": {"port": 70000}},
            {"access": access, "server": {"host": 7}},
            {"access": access, "server": {"host": "bad\nhost"}},
        )
        for config in cases:
            with self.subTest(config):
                with self.assertRaises(RuntimeError) as caught:
                    (doctor_module.cliproxy_client_url(config), doctor_module.cliproxy_client_key(config))
                self.assertNotIn("client-secret", str(caught.exception))

    def test_environment_overrides_settings_from_the_proxy_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(
                yaml.safe_dump(
                    {"access": {"api-keys": ["from-config"]}, "server": {"port": 9000}}
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                doctor_module.export_cliproxy_client_settings(path)
                self.assertEqual(
                    doctor_module.proxy_settings(), ("http://127.0.0.1:9000", "from-config")
                )
            with mock.patch.dict(
                os.environ, {"CLIPROXY_API_KEY": "from-environment"}, clear=True
            ):
                doctor_module.export_cliproxy_client_settings(path)
                self.assertEqual(
                    doctor_module.proxy_settings(),
                    ("http://127.0.0.1:9000", "from-environment"),
                )
            both = {
                "CLIPROXY_API_KEY": "from-environment",
                "CLIPROXY_BASE_URL": "http://127.0.0.1:9100",
            }
            with mock.patch.dict(os.environ, both, clear=True):
                doctor_module.export_cliproxy_client_settings(Path(directory) / "missing.yaml")
                self.assertEqual(
                    doctor_module.proxy_settings(),
                    ("http://127.0.0.1:9100", "from-environment"),
                )
            # A value the environment replaces is not read, so it cannot stop the run.
            for variable, config in (
                ("CLIPROXY_API_KEY", {"access": {"api-keys": [None]}, "server": {"port": 9000}}),
                ("CLIPROXY_BASE_URL", {"access": {"api-keys": ["from-config"]}, "server": {"port": "x"}}),
            ):
                with self.subTest(override=variable):
                    path.write_text(yaml.safe_dump(config), encoding="utf-8")
                    with mock.patch.dict(os.environ, {variable: both[variable]}, clear=True):
                        doctor_module.export_cliproxy_client_settings(path)
                        self.assertEqual(os.environ[variable], both[variable])
                    # Without the override, the malformed value is still refused.
                    with mock.patch.dict(os.environ, {}, clear=True), self.assertRaises(RuntimeError):
                        doctor_module.export_cliproxy_client_settings(path)

    def test_cloak_default_is_read_from_v8_and_v7_configs(self):
        cases = (
            ({"upstream": {"claude": {"disable-claude-cloak-mode": True}}}, "off"),
            ({"upstream": {"claude": {"disable-claude-cloak-mode": False}}}, "on"),
            ({"disable-claude-cloak-mode": True}, "off"),
            ({"disable-claude-cloak-mode": False}, "on"),
            ({}, "on"),
            ({"upstream": "malformed", "disable-claude-cloak-mode": True}, "off"),
            # The earlier v8 OAuth spelling, which CLIProxy reads after the current one.
            ({"oauth": {"providers": {"claude": {"disable-claude-cloak-mode": True}}}}, "off"),
            (
                {
                    "upstream": {"claude": {"disable-claude-cloak-mode": False}},
                    "oauth": {"providers": {"claude": {"disable-claude-cloak-mode": True}}},
                },
                "on",
            ),
            (
                {
                    "oauth": {"providers": {"claude": {"disable-claude-cloak-mode": None}}},
                    "disable-claude-cloak-mode": True,
                },
                "on",
            ),
        )
        for config, expected in cases:
            with self.subTest(config):
                self.assertEqual(doctor_module.cliproxy_cloak_default(config), expected)

    def test_cloak_attestation_reports_the_default_without_reading_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            credential = root / "auth" / "claude.json"
            credential.parent.mkdir()
            credential.write_text(
                json.dumps({"type": "claude", "cloak_mode": "always"}),
                encoding="utf-8",
            )
            config = {
                "oauth": {
                    "auth-dir": str(credential.parent),
                    "model-alias": doctor_module.expected_alias_section(),
                },
                "upstream": {"claude": {"disable-claude-cloak-mode": True}},
            }
            path = root / "proxy.yaml"
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            read_text = Path.read_text

            def read_config_only(candidate, *args, **kwargs):
                self.assertNotEqual(candidate, credential)
                return read_text(candidate, *args, **kwargs)

            with mock.patch.object(Path, "read_text", new=read_config_only):
                attestation = doctor_module.attest_cliproxy_bindings(path, ["claude_haiku_4.5"])
        self.assertEqual(attestation["cloak_default"], "off")
        self.assertNotIn("cloak", attestation)

    def test_doctor_requires_every_selected_alias_in_model_listing(self):
        model_name = "gpt_5.6_sol"

        class FakeTokenizer:
            def encode(self, text):
                return list(text)

        with tempfile.TemporaryDirectory() as directory:
            books = []
            for index in range(5):
                path = Path(directory) / f"book-{index}.txt"
                path.write_text("x" * 2000, encoding="utf-8")
                books.append(path)
            # A stub, so the test never runs a locally installed CLIProxy.
            binary = Path(directory) / "cliproxyapi"
            binary.write_text(
                "#!/bin/sh\necho 'CLIProxyAPI Version: 8.0.46, Commit: fixture'\n",
                encoding="utf-8",
            )
            binary.chmod(0o755)
            datasets = {
                "full_regular": "full_regular",
                "hard_regular": "hard_regular",
                "hard_cot": "hard_cot",
            }
            with (
                mock.patch.object(runner, "haystack_files", return_value=books),
                mock.patch.object(
                    runner,
                    "suite_dataset",
                    side_effect=lambda name: datasets[name],
                ),
                mock.patch.object(
                    runner,
                    "expanded_case_names",
                    side_effect=lambda dataset: list(
                        range(58 if dataset == "full_regular" else 10)
                    ),
                ),
                mock.patch.object(
                    doctor_module,
                    "proxy_settings",
                    return_value=("http://127.0.0.1:8317", "local-key"),
                ),
                mock.patch.object(doctor_module, "proxy_model_ids", return_value=set()),
                mock.patch("tiktoken.get_encoding", return_value=FakeTokenizer()),
                mock.patch.dict(os.environ, {"CLIPROXY_BIN": str(binary)}),
                mock.patch.object(
                    doctor_module.shutil,
                    "which",
                    side_effect=AssertionError("doctor looked for an installed CLIProxy"),
                ),
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                with self.assertRaisesRegex(RuntimeError, "aliases missing") as caught:
                    doctor_module.doctor(
                        [model_name],
                        ["full_regular"],
                        {"full_regular": (250, 500, 1000)},
                    )
            self.assertNotIn("CLIProxy install", str(caught.exception))
            self.assertIn("OK CLIProxy binary 8.0.46", output.getvalue())

    def test_doctor_checks_each_model_against_the_lengths_it_can_run(self):
        class FakeTokenizer:
            def encode(self, text, **kwargs):
                return list(text)

        with tempfile.TemporaryDirectory() as directory:
            books = []
            for index in range(5):
                path = Path(directory) / f"book-{index}.txt"
                path.write_text("x" * 2000, encoding="utf-8")
                books.append(path)
            with (
                mock.patch.object(runner, "haystack_files", return_value=books),
                mock.patch.object(doctor_module, "verify_proxy_install", return_value=None),
                mock.patch.object(
                    doctor_module,
                    "proxy_settings",
                    return_value=("http://127.0.0.1:8317", "local-key"),
                ),
                mock.patch.object(
                    doctor_module, "proxy_model_ids", return_value={"nolima-claude-haiku-4.5"}
                ),
                mock.patch(
                    "transformers.AutoTokenizer.from_pretrained", return_value=FakeTokenizer()
                ),
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                # Haiku cannot hold 256K, so the 256K books it never reads are not checked.
                doctor_module.doctor(
                    ["claude_haiku_4.5"],
                    ["full_regular"],
                    {"full_regular": (250, 1000, 256000)},
                )
        self.assertIn("OK corpus capacity claude_haiku_4.5", output.getvalue())

    def test_client_key_that_cannot_be_a_header_is_refused_without_the_key(self):
        for key in ("client-secret\r", "client-secret\n", " client-secret", "cl\u00e9-secret"):
            environment = {"CLIPROXY_API_KEY": key, "CLIPROXY_BASE_URL": "http://127.0.0.1:8317"}
            with self.subTest(key), mock.patch.dict(os.environ, environment, clear=True):
                with self.assertRaises(ValueError) as caught:
                    doctor_module.proxy_settings()
                self.assertNotIn("secret", str(caught.exception))

    def test_model_listing_must_be_a_mapping_with_text_ids(self):
        for body in ([], "ok", {"data": {}}, {"data": [{"id": ["x"]}]}):
            response = mock.Mock()
            response.json.return_value = body
            client = mock.MagicMock()
            client.__enter__.return_value.get.return_value = response
            with (
                self.subTest(body),
                mock.patch.object(doctor_module.httpx, "Client", return_value=client),
                self.assertRaisesRegex(RuntimeError, "malformed payload"),
            ):
                doctor_module.proxy_model_ids("http://127.0.0.1:8317", "local-key")

    def test_proxy_version_is_read_without_a_leading_v_and_from_any_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "cliproxyapi"
            binary.write_bytes(
                b"#!/bin/sh\nprintf 'caf\\351\\n'\necho 'CLIProxyAPI Version: v8.0.46, Commit: fixture'\n"
            )
            binary.chmod(0o755)
            self.assertEqual(doctor_module.verify_proxy_install(binary)[0], "8.0.46")

    def test_doctor_reports_a_missing_tokenizer_package_with_the_other_failures(self):
        real_import = __import__

        def without_tiktoken(name, *args, **kwargs):
            if name == "tiktoken":
                raise ModuleNotFoundError("No module named 'tiktoken'")
            return real_import(name, *args, **kwargs)

        with (
            mock.patch.object(doctor_module.importlib, "import_module", side_effect=without_tiktoken),
            mock.patch("builtins.__import__", side_effect=without_tiktoken),
            mock.patch.object(doctor_module, "verify_proxy_install", return_value=None),
            mock.patch.object(doctor_module, "proxy_settings", side_effect=RuntimeError("no proxy")),
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(RuntimeError, "Doctor failed") as caught,
        ):
            doctor_module.doctor(["gpt_5.6_sol"], ["full_regular"], {"full_regular": (250,)})
        self.assertIn("dependency tiktoken", str(caught.exception))
        self.assertIn("CLIProxy: no proxy", str(caught.exception))

    def test_example_payload_rules_restore_every_marked_effort(self):
        config = self.example_config()
        marked = [
            name
            for name, spec in runner.MODEL_VARIANTS.items()
            if spec.get("cliproxy_payload_override")
        ]
        self.assertIn("gpt_5.6_luna", marked)
        self.assertEqual(len(self.attest_config(config, marked)["bindings"]), len(marked))
        # A rule for another model changes nothing.
        config["requests"]["payload"]["override"].append(
            {"models": [{"name": "some-other-model"}], "params": {"reasoning.effort": "high"}}
        )
        self.attest_config(config, marked)
        # The other routes send their own reasoning settings and need no rule.
        del config["requests"]
        self.attest_config(config, ["claude_haiku_4.5", "gemini_3.6_flash"])

    def test_payload_rule_forms_that_keep_the_effort_are_accepted(self):
        config = self.example_config()
        payload = config["requests"]["payload"]
        rules = payload["override"]
        other_effort = {"reasoning.effort": "high"}
        # The whole reasoning object, when it holds only the effort.
        rules[0]["params"] = {"reasoning": {"effort": "none"}}
        # Spellings CLIProxy reads the same way.
        rules[1]["models"][0].update({"protocol": " Codex ", "from-protocol": "openai-response"})
        # The last write wins, so an earlier rule for another effort is harmless.
        rules.insert(0, {"models": [{"name": "gpt-5.6-luna"}], "params": other_effort})
        # Rules that do not reach the runner's requests.
        rules.append({"models": [{"name": "gpt-5.6-*", "protocol": "claude"}], "params": other_effort})
        rules.append(
            {"models": [{"name": "gpt-5.6-*", "from-protocol": "openai"}], "params": other_effort}
        )
        rules.append({"models": [{"name": "GPT-5.6-*"}], "params": other_effort})
        rules.append({"models": [{"name": " "}], "params": other_effort})
        # Rules that reach them and leave the reasoning settings alone.
        rules.append({"models": [{"name": "gpt-5.6-*"}], "params": {"text.verbosity": "low"}})
        payload["default"] = [{"models": [{"name": "*"}], "params": other_effort}]
        payload["filter"] = [{"models": [{"name": "*"}], "params": ["metadata"]}]
        self.attest_config(config, ["gpt_5.6_luna"])

    def test_payload_rules_that_lose_or_change_the_effort_are_refused(self):
        marked = {"name": "nolima-codex-gpt-5.6-*"}
        other_effort = {"reasoning.effort": "high"}

        def payload(config):
            return config["requests"]["payload"]

        def rules(config):
            return payload(config)["override"]

        mutations = {
            "no requests section": (
                lambda c: c.pop("requests"),
                "effort max: no override rule restores",
            ),
            "no override rules": (
                lambda c: payload(c).update(override=[]),
                "effort max: no override rule restores",
            ),
            "one effort has no rule": (
                lambda c: rules(c).pop(0),
                "effort none: no override rule restores",
            ),
            "rule sets another effort": (
                lambda c: rules(c)[0]["params"].update(other_effort),
                "effort none: the override rules set it to 'high'",
            ),
            "later rule wins": (
                lambda c: rules(c).append({"models": [{"name": "gpt-5.6-*"}], "params": other_effort}),
                "effort max: the override rules set it to 'high'",
            ),
            "another reasoning setting": (
                lambda c: rules(c)[0]["params"].update({"reasoning.summary": "auto"}),
                "other than the effort",
            ),
            "whole reasoning object with more than the effort": (
                lambda c: rules(c)[0].update(
                    params={"reasoning": {"effort": "none", "summary": "auto"}}
                ),
                "other than the effort",
            ),
            "condition the doctor does not model": (
                lambda c: rules(c)[0]["models"][0].update({"match": {"x": "y"}}),
                "cannot judge",
            ),
            "header the runner does not send": (
                lambda c: rules(c)[0]["models"][0]["headers"].update({"X-Other": "x"}),
                "cannot judge",
            ),
            "raw override": (
                lambda c: payload(c).update(
                    {"override-raw": [{"models": [marked], "params": {"reasoning": "{}"}}]}
                ),
                "rule under override-raw changes",
            ),
            "filter": (
                lambda c: payload(c).update(
                    filter=[{"models": [{"name": "*"}], "params": ["reasoning.effort"]}]
                ),
                "rule under filter changes",
            ),
            # CLIProxy reads the v8 place even when it is null.
            "v8 null beside v7 rules": (
                lambda c: (c.update(payload={"override": rules(c)}), payload(c).update(override=None)),
                "no override rule restores",
            ),
            "rules not a list": (
                lambda c: payload(c).update(override="x"),
                "payload override rules must be a list",
            ),
            "rule not a mapping": (
                lambda c: payload(c).update(override=["x"]),
                "payload rule is malformed",
            ),
            "params not a mapping": (
                lambda c: rules(c)[0].update(params=5),
                "payload rule is malformed",
            ),
            "targets not a list": (
                lambda c: rules(c)[0].update(models="x"),
                "payload rule models must be a list",
            ),
            "target not a mapping": (
                lambda c: rules(c)[0].update(models=["x"]),
                "payload rule is malformed",
            ),
        }
        for name, (mutate, message) in mutations.items():
            with self.subTest(name):
                config = self.example_config()
                mutate(config)
                with self.assertRaisesRegex(RuntimeError, message):
                    self.attest_config(config, ["gpt_5.6_luna"])

    def test_proxy_settings_that_change_a_run_are_reported(self):
        quiet = {"host": "127.0.0.1", "max-retry-credentials": 1}
        everywhere = "listens on every network interface"
        self.assertEqual(doctor_module.proxy_config_warnings(quiet), [])
        cases = {
            "retry count": ({**quiet, "request-retry": 3}, "request-retry is not 0"),
            "retry as a boolean": ({**quiet, "request-retry": False}, "request-retry is not 0"),
            "v8 retry beside v7 settings": (
                {**quiet, "routing": {"retry": {"request-retry": 2}}},
                "request-retry is not 0",
            ),
            "credentials omitted": ({"host": "127.0.0.1"}, "max-retry-credentials is not 1"),
            "every credential": (
                {**quiet, "max-retry-credentials": 0},
                "max-retry-credentials is not 1",
            ),
            "project switch": (
                {**quiet, "quota-exceeded": {"switch-project": True}},
                "quota-exceeded.switch-project is on",
            ),
            "preview model switch": (
                {**quiet, "quota-exceeded": {"switch-preview-model": True}},
                "quota-exceeded.switch-preview-model is on",
            ),
            "host omitted": ({"max-retry-credentials": 1}, everywhere),
            "v8 null host beside v7": ({**quiet, "server": {"host": None}}, everywhere),
        }
        for host in ("", " ", "0.0.0.0", "::", "[::]"):
            cases[f"host {host!r}"] = ({**quiet, "host": host}, everywhere)
        for name, (config, message) in cases.items():
            with self.subTest(name):
                warnings = doctor_module.proxy_config_warnings(config)
                self.assertEqual(len(warnings), 1, warnings)
                self.assertIn(message, warnings[0])
        # The v8 place wins over a v7 value left beside it.
        both = {
            "request-retry": 5,
            "max-retry-credentials": 0,
            "host": "0.0.0.0",
            "routing": {"retry": {"request-retry": 0, "max-retry-credentials": 1}},
            "server": {"host": "127.0.0.1"},
            "quota-exceeded": {"switch-project": False, "switch-preview-model": False},
        }
        self.assertEqual(doctor_module.proxy_config_warnings(both), [])

    def test_doctor_prints_configuration_warnings_and_still_attests(self):
        config = self.example_config()
        config["server"]["host"] = "0.0.0.0"
        with self.offline_doctor({"nolima-claude-haiku-4.5"}) as (directory, output):
            path = directory / "config.yaml"
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            doctor_module.doctor(
                ["claude_haiku_4.5"],
                ["full_regular"],
                {"full_regular": (250, 1000)},
                cliproxy_config=path,
            )
        self.assertIn("WARNING CLIProxy server host is empty or a wildcard", output.getvalue())
        self.assertIn("OK CLIProxy route attestation", output.getvalue())

    def test_antigravity_sensitive_words_are_refused_for_the_models_they_rewrite(self):
        v8 = self.example_config()
        v8["oauth"]["providers"]["antigravity"]["sensitive-words"] = ["x"]
        v7 = self.example_config()
        del v7["oauth"]["providers"]
        v7["antigravity"] = {"sensitive-words": ["x"]}
        for name, config in (("v8", v8), ("v7", v7)):
            with self.subTest(name):
                with self.assertRaisesRegex(RuntimeError, "antigravity sensitive-words is set"):
                    self.attest_config(config, ["gemini_3.6_flash"])
                self.attest_config(config, ["claude_haiku_4.5"])
        # An empty v8 list wins over v7 words left beside it.
        v7["oauth"]["providers"] = {"antigravity": {"sensitive-words": []}}
        self.attest_config(v7, ["gemini_3.6_flash"])

    def test_example_placeholder_key_is_refused(self):
        environment = {
            "CLIPROXY_API_KEY": "REPLACE_WITH_A_LONG_RANDOM_LOCAL_KEY",
            "CLIPROXY_BASE_URL": "http://127.0.0.1:8317",
        }
        with mock.patch.dict(os.environ, environment, clear=True):
            with self.assertRaisesRegex(RuntimeError, "placeholder"):
                doctor_module.proxy_settings()
        example = runner.PACKAGE_DIR / "cliproxy.example.yaml"
        with mock.patch.dict(os.environ, {}, clear=True):
            doctor_module.export_cliproxy_client_settings(example)
            with self.assertRaisesRegex(RuntimeError, "placeholder"):
                doctor_module.proxy_settings()

    def test_pinned_binary_is_checked_before_it_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "ran"
            binary = Path(directory) / "cliproxyapi"
            binary.write_text(
                f"#!/bin/sh\n: > '{marker}'\necho 'CLIProxyAPI Version: 8.0.46, Commit: fixture'\n",
                encoding="utf-8",
            )
            binary.chmod(0o755)
            digest = hashlib.sha256(binary.read_bytes()).hexdigest()
            for pin, message in (
                ("0" * 64, "SHA-256 mismatch"),
                ("sha256:" + "0" * 64, "exactly 64 hexadecimal"),
            ):
                with self.subTest(pin), self.assertRaisesRegex(RuntimeError, message):
                    doctor_module.verify_proxy_install(binary, expected_sha256=pin)
                self.assertFalse(marker.exists())
            with mock.patch.dict(os.environ, {"CLIPROXY_EXPECTED_SHA256": "0" * 64}):
                with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                    doctor_module.verify_proxy_install(binary)
            self.assertFalse(marker.exists())
            self.assertEqual(
                doctor_module.verify_proxy_install(binary, expected_sha256=digest.upper()),
                ("8.0.46", digest),
            )
            self.assertTrue(marker.exists())
            # A blank pin in the environment is no pin.
            with mock.patch.dict(os.environ, {"CLIPROXY_EXPECTED_SHA256": " "}):
                self.assertEqual(doctor_module.verify_proxy_install(binary), ("8.0.46", digest))

    def test_doctor_warns_only_above_the_last_tested_release(self):
        last_tested = runner.REGISTRY["cliproxy_version_policy"]["last_tested"]
        major, minor, patch = (int(part) for part in last_tested.split("."))
        for version, warned in ((last_tested, False), (f"{major}.{minor}.{patch + 1}", True)):
            with self.subTest(version):
                install = (version, "0" * 64)
                with self.offline_doctor({"nolima-claude-haiku-4.5"}, install) as (_, output):
                    doctor_module.doctor(
                        ["claude_haiku_4.5"], ["full_regular"], {"full_regular": (250, 1000)}
                    )
                self.assertIn(f"OK CLIProxy binary {version}", output.getvalue())
                self.assertEqual("WARNING CLIProxyAPI" in output.getvalue(), warned)

    def test_model_listing_refuses_a_redirect_or_an_error_status(self):
        real_client = httpx.Client
        for status in (302, 500):
            calls = []

            def handler(request, status=status, calls=calls):
                calls.append(str(request.url))
                return httpx.Response(
                    status,
                    headers={"location": "http://127.0.0.1:9/v1/models"},
                    json={"data": [{"id": "nolima-claude-haiku-4.5"}]},
                )

            def client(handler=handler, **kwargs):
                return real_client(transport=httpx.MockTransport(handler), **kwargs)

            with (
                self.subTest(status),
                mock.patch.object(doctor_module.httpx, "Client", side_effect=client),
                self.assertRaises(httpx.HTTPStatusError),
            ):
                doctor_module.proxy_model_ids("http://127.0.0.1:8317", "local-key")
            self.assertEqual(calls, ["http://127.0.0.1:8317/v1/models"])

    def test_doctor_looks_for_the_api_route_under_its_request_name(self):
        config = {
            "config-version": 8,
            "server": {"host": "127.0.0.1"},
            "routing": {"retry": {"max-retry-credentials": 1}},
            "oauth": {"model-alias": doctor_module.expected_alias_section()},
            "api-keys": {
                "claude": [
                    {
                        "name": "haiku-api",
                        "prefix": "haiku-api",
                        "request-retry": 0,
                        "models": [
                            {
                                "name": "claude-haiku-4-5-20251001",
                                "alias": "nolima-claude-haiku-4.5-api",
                            }
                        ],
                        "keys": [{"api-key": "fixture-secret", "cloak": {"mode": "never"}}],
                    }
                ]
            },
        }
        request_model = "haiku-api/nolima-claude-haiku-4.5-api"

        def run(available):
            with self.offline_doctor(available) as (directory, output):
                path = directory / "config.yaml"
                path.write_text(yaml.safe_dump(config), encoding="utf-8")
                result = doctor_module.doctor(
                    ["claude_haiku_4.5"],
                    ["full_regular"],
                    {"full_regular": (250, 1000)},
                    cliproxy_config=path,
                    route="api",
                    cloak="off",
                )
            self.assertNotIn("fixture-secret", output.getvalue())
            self.assertNotIn("WARNING", output.getvalue())
            return result

        binding = run({request_model})["route_attestation"]["bindings"][0]
        self.assertEqual(binding["request_model"], request_model)
        # The subscription alias and the bare API alias are other routes.
        with self.assertRaisesRegex(
            RuntimeError, f"aliases missing from /v1/models: {request_model}"
        ):
            run({"nolima-claude-haiku-4.5", "nolima-claude-haiku-4.5-api"})

    def test_aliases_no_selected_model_uses_do_not_stop_a_run(self):
        alias = runner.MODEL_VARIANTS["claude_haiku_4.5"]["model"]

        def sections():
            return doctor_module.expected_alias_section()

        accepted = {
            "unrelated alias in two channels": lambda s: (
                s["codex"].append({"name": "g", "alias": "g3"}),
                s["claude"].append({"name": "g", "alias": "g3"}),
            ),
            "malformed entries in an unused channel": lambda s: s.update(
                {"gemini-cli": ["invalid", {"alias": 5}, {"name": "only-a-name"}]}
            ),
            "unused channel that is not a list": lambda s: s.update({"gemini-cli": "invalid"}),
            "another model's alias repeated": lambda s: s["codex"].append(dict(s["codex"][0])),
        }
        expected = self.attest_config({"oauth-model-alias": sections()}, ["claude_haiku_4.5"])
        for name, mutate in accepted.items():
            with self.subTest(name):
                changed = sections()
                mutate(changed)
                self.assertEqual(
                    self.attest_config({"oauth-model-alias": changed}, ["claude_haiku_4.5"]),
                    expected,
                )

        def own(section):
            return next(entry for entry in section["claude"] if entry["alias"] == alias)

        refused = {
            "target changed": (lambda s: own(s).update(name="claude-other"), "resolves to claude/"),
            "moved to another channel": (
                lambda s: (s["codex"].append(own(s)), s["claude"].remove(own(s))),
                "resolves to codex/",
            ),
            "missing": (lambda s: s["claude"].remove(own(s)), "missing alias"),
            "written in another case only": (
                lambda s: own(s).update(alias=alias.upper()),
                "missing alias",
            ),
            "repeated in its channel": (
                lambda s: s["claude"].append(dict(own(s))),
                "more than once",
            ),
            "repeated in another case elsewhere": (
                lambda s: s["codex"].append({"name": "g", "alias": alias.upper()}),
                "more than once",
            ),
            "repeated with a trailing space elsewhere": (
                lambda s: s["codex"].append({"name": "g", "alias": alias + " "}),
                "more than once",
            ),
        }
        for name, (mutate, message) in refused.items():
            with self.subTest(name):
                changed = sections()
                mutate(changed)
                with self.assertRaisesRegex(RuntimeError, message):
                    self.attest_config({"oauth-model-alias": changed}, ["claude_haiku_4.5"])

    def test_ipv6_wildcard_host_bool_request_retry_and_tokenizer_cache(self):
        self.assertEqual(
            doctor_module.cliproxy_client_url({"server": {"host": "[::]", "port": 8317}}),
            "http://127.0.0.1:8317",
        )
        config = {
            "config-version": 8,
            "api-keys": {
                "claude": [
                    {
                        "name": "haiku-api",
                        "prefix": "haiku-api",
                        "request-retry": False,
                        "models": [
                            {
                                "name": "claude-haiku-4-5-20251001",
                                "alias": "nolima-claude-haiku-4.5-api",
                            }
                        ],
                        "keys": [{"api-key": "fixture-secret", "cloak": {"mode": "never"}}],
                    }
                ]
            },
        }
        with self.assertRaisesRegex(RuntimeError, "request-retry=0"):
            self.attest_config(config, ["claude_haiku_4.5"], route="api", cloak="off")

        # Two models sharing o200k_base tokenize the 5 haystacks only once.
        token_calls = 0

        class CountingEncoding:
            def encode(self, text, **kwargs):
                nonlocal token_calls
                token_calls += 1
                return [0] * 2000

        with (
            self.offline_doctor({"nolima-codex-gpt-5.6-sol", "nolima-codex-gpt-5.6-terra"}),
            mock.patch("tiktoken.get_encoding", return_value=CountingEncoding()),
        ):
            doctor_module.doctor(
                ["gpt_5.6_sol", "gpt_5.6_terra"],
                ["full_regular"],
                {"full_regular": (250, 1000)},
            )
        self.assertEqual(token_calls, 5)


if __name__ == "__main__":
    unittest.main()
