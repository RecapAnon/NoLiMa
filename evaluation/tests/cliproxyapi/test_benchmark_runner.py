"""Offline regression tests for the clean NoLiMa benchmark runner."""

from __future__ import annotations

import argparse
import collections
import contextlib
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import yaml

from cliproxyapi import cliproxy_doctor as doctor_module
from cliproxyapi import cliproxy_evaluate
from cliproxyapi import run_benchmark as runner
from cliproxyapi.benchmark_common import atomic_write_json, public_model_config, refusal_category, refusal_record_issue
from cliproxyapi.cliproxy_evaluate import ResumableTester
from cliproxyapi.run_telemetry import RunTelemetry, failure_fields, sanitize_string, sanitize_value

REGULAR_PROMPT = (
    "You will answer a question based on the following book snippet:\n\n"
    "{haystack}\n\n"
    "Use the information provided in the book snippet to answer the question. "
    "Your answer should be short and based on either explicitly stated facts or strong, "
    "logical inferences.\n\n"
    "Question: {question}\n\n"
    " Return only the final answer with no additional explanation or reasoning."
)
COT_PROMPT = (
    "You will answer a question based on the following book snippet:\n\n"
    "{haystack}\n\n"
    "Use the information provided in the book snippet to answer the question. "
    "Be aware that some details may not be stated directly, and you may need to INFER "
    "the answer based on the given information. Begin with a brief explanation of your "
    "reasoning in NO MORE THAN THREE (3) sentences. Then, return the final answer on a "
    "new line.\n\n"
    "Question: {question}"
)

# A runner whose doctor, workload and job files are stubbed, and which launches the worker
# script given as argv[2] in place of cliproxy_evaluate.py. With RELEASE_LAUNCH set, it stays
# inside Popen, after the worker has started, until that file exists; SHUTDOWN_SECONDS sets
# the worker's grace period.
STUB_RUNNER = """
import collections, os, signal, subprocess, sys, time
signal.signal(signal.SIGINT, signal.default_int_handler)
from pathlib import Path
from cliproxyapi import cliproxy_doctor
from cliproxyapi import run_benchmark as rb

cliproxy_doctor.export_cliproxy_client_settings = lambda path: None
cliproxy_doctor.doctor = lambda *args: {"proxy_install": None, "route_attestation": None}
rb.print_workload = lambda jobs, *args: {"pending_jobs": jobs, "promotable_jobs": [], "counts": collections.Counter(), "remaining_calls": 1, "pending_calls": 1, "refused_calls": 0}
rb.materialize_job = lambda *args, **kwargs: Path("job.json")
rb.WORKER_ARGS = [sys.argv[2]]
if "SHUTDOWN_SECONDS" in os.environ:
    rb.WORKER_SHUTDOWN_SECONDS = float(os.environ["SHUTDOWN_SECONDS"])
if "RELEASE_LAUNCH" in os.environ:
    start_child = subprocess.Popen
    def held_launch(*args, **kwargs):
        child = start_child(*args, **kwargs)
        while not Path(os.environ["RELEASE_LAUNCH"]).exists():
            time.sleep(0.01)
        return child
    subprocess.Popen = held_launch
rb.main([
    "run", "--models", "gpt_5.6_sol", "--suites", "full_regular", "--lengths", "250",
    "--cliproxy-config", "unused.yaml", "--results-root", sys.argv[1], "--yes",
])
"""
# Reports its PID and waits.
WAITING_WORKER = "import os, time; print(os.getpid(), flush=True); time.sleep(60)\n"
# Like cliproxy_evaluate.py on SIGINT: takes a second to save its replies, then records how
# many SIGINTs it received.
SAVING_WORKER = """
import os, signal, sys, time
from pathlib import Path
received = []
signal.signal(signal.SIGINT, lambda *args: received.append(1))
print(os.getpid(), flush=True)
while not received:
    time.sleep(0.01)
if "ALLOW_SAVE" in os.environ:
    release = Path(os.environ["ALLOW_SAVE"])
    release.with_suffix(".saving").touch()
    while not release.exists():
        time.sleep(0.01)
else:
    time.sleep(1.0)
Path(os.environ["SAVED_MARKER"]).write_text(str(len(received)))
sys.exit(130)
"""


def start_stub_runner(
    directory: str, worker_code: str, stderr=subprocess.PIPE, **env
) -> tuple[subprocess.Popen, int]:
    """Start STUB_RUNNER in a process group of its own, and return it with its worker's PID."""
    script = Path(directory) / "worker.py"
    script.write_text(worker_code, encoding="utf-8")
    parent = subprocess.Popen(
        [sys.executable, "-c", STUB_RUNNER, directory, str(script)],
        cwd=runner.EVALUATION_DIR,
        env={**os.environ, "PYTHONPATH": str(runner.EVALUATION_DIR), **env},
        stdout=subprocess.PIPE,
        stderr=stderr,
        text=True,
        start_new_session=True,
    )
    deadline = time.monotonic() + 30
    pending = b""
    while (remaining := deadline - time.monotonic()) > 0:
        if not select.select([parent.stdout], [], [], remaining)[0]:
            break
        chunk = os.read(parent.stdout.fileno(), 4096)
        if not chunk:
            break
        *lines, pending = (pending + chunk).split(b"\n")
        for line in lines:
            if line.strip().isdigit():
                return parent, int(line)
    parent.terminate()
    try:
        output = parent.communicate(timeout=5)[1]
    except subprocess.TimeoutExpired:
        parent.kill()
        parent.wait(timeout=5)
        output = "startup timed out"
    raise AssertionError(f"the stub runner never started its worker: {(output or '')[-500:]}")


def wait_for_marker(marker):
    deadline = time.monotonic() + 10
    while not marker.exists():
        if time.monotonic() >= deadline:
            raise AssertionError(f"Worker never created {marker.name}")
        time.sleep(0.01)


def writer_is_active(root, model):
    try:
        with runner.writer_lock_path(root, model).open("rb") as lock:
            runner.fcntl.flock(lock, runner.fcntl.LOCK_SH | runner.fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


def drain(fd: int) -> None:
    """Read a pipe until every writer has closed it."""
    while os.read(fd, 1 << 16):
        pass


class BenchmarkRunnerTests(unittest.TestCase):
    maxDiff = None

    def selection(self, models, suites, lengths):
        return argparse.Namespace(models=models, suites=suites, lengths=lengths)

    def test_exact_suite_shapes_prompts_and_metrics(self):
        regular = runner.suite_dataset("full_regular")
        hard = runner.suite_dataset("hard_regular")
        cot = runner.suite_dataset("hard_cot")
        self.assertEqual(len(runner.expanded_case_names(regular)), 58)
        self.assertEqual(len(runner.expanded_case_names(hard)), 10)
        self.assertEqual(len(runner.expanded_case_names(cot)), 10)
        self.assertEqual(
            set(runner.expanded_case_names(hard)),
            set(runner.expanded_case_names(cot)),
        )
        self.assertEqual(regular[0]["task_template"], REGULAR_PROMPT)
        self.assertEqual(cot[0]["task_template"], COT_PROMPT)
        self.assertEqual(runner.SUITES["full_regular"]["metric"], "contains")
        self.assertEqual(runner.SUITES["hard_cot"]["metric"], "lastline_contains")
        with self.assertRaisesRegex(RuntimeError, "Unsafe experiment id"):
            runner.expanded_case_names(
                [
                    {
                        "id": "../../escape",
                        "questions": {"question": "text"},
                        "tests": {"test": {}},
                    }
                ]
            )

    def test_length_matrix_placements_and_call_totals(self):
        for model in ("claude_opus_5", "gpt_5.6_terra"):
            with self.subTest(model):
                models, suites, lengths = runner.resolve_selection(
                    self.selection([model], ["all"], ["chart"])
                )
                self.assertEqual(lengths["full_regular"], runner.FULL_LENGTHS)
                self.assertEqual(lengths["hard_cot"], runner.HARD_LENGTHS)
                jobs = runner.build_jobs(models, suites, lengths)
                self.assertEqual(sum(map(runner.expected_request_count, jobs)), 80_640)
        self.assertEqual(runner.placements_for_length(32000), 26)
        self.assertEqual(runner.placements_for_length(64000), 11)

    def test_registry_separates_family_variants_binding_and_controls(self):
        spec = runner.MODEL_VARIANTS["gemini_3.6_flash"]
        self.assertEqual(spec["canonical_id"], "gemini_3.6_flash")
        self.assertEqual(
            spec["binding_id"], "cliproxy.gemini_3.6_flash.dynamic_v1"
        )
        self.assertEqual(spec["provider_route"], "gemini-3.6-flash-high")
        self.assertEqual(spec["reasoning_policy"]["regular"]["thinking_level"], "low")
        self.assertEqual(spec["reasoning_policy"]["cot"]["thinking_level"], "high")
        path = runner.result_path(
            Path("/results"),
            "regular",
            "gemini_3.6_flash",
            250,
            "case",
            Path("book.txt"),
        )
        self.assertEqual(
            path,
            Path(
                "/results/nolima_unbounded/cliproxy/regular/"
                "gemini_3.6_flash/CL250/case/book.json"
            ),
        )

    def test_registry_names_what_a_broken_entry_lacks(self):
        raw = json.loads(runner.REGISTRY_PATH.read_text(encoding="utf-8"))

        def load(mutate):
            changed = deepcopy(raw)
            mutate(changed)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "registry.json"
                path.write_text(json.dumps(changed), encoding="utf-8")
                return runner.load_registry(path)

        def bindings(registry):
            return registry["transport_bindings"][runner.TRANSPORT]

        self.assertEqual(load(lambda r: None), (runner.REGISTRY, runner.MODEL_VARIANTS))
        cases = {
            "section": (lambda r: r.pop("control_profiles"), "Registry lacks control_profiles"),
            "transport": (
                lambda r: r["transport_bindings"].clear(),
                f"Registry transport_bindings lacks {runner.TRANSPORT}",
            ),
            "version policy": (
                lambda r: r["cliproxy_version_policy"].pop("minimum"),
                "Registry cliproxy_version_policy lacks minimum",
            ),
            "family keys": (
                lambda r: [
                    r["model_families"]["claude_haiku_4.5"].pop(key)
                    for key in ("context_window", "tokenizer_model")
                ],
                "Registry model family claude_haiku_4.5 lacks context_window, tokenizer_model",
            ),
            "family not a mapping": (
                lambda r: r["model_families"].update({"claude_haiku_4.5": []}),
                "Registry model family claude_haiku_4.5 must be a mapping",
            ),
            "template key": (
                lambda r: r["transport_templates"]["cliproxy_openai"].pop("provider_channel"),
                "Registry transport template cliproxy_openai lacks provider_channel",
            ),
            "binding key": (
                lambda r: bindings(r)["gpt_5.6_luna"].pop("client_alias"),
                "Registry binding gpt_5.6_luna lacks client_alias",
            ),
            "manual thinking without an output maximum": (
                lambda r: r["model_families"]["claude_haiku_4.5"].pop("max_output_tokens"),
                "Registry model family claude_haiku_4.5 lacks max_output_tokens",
            ),
            "two bindings share an alias": (
                lambda r: bindings(r)["gpt_5.6_terra"].update(
                    client_alias=bindings(r)["gpt_5.6_luna"]["client_alias"]
                ),
                "client_alias nolima-codex-gpt-5.6-luna is used by more than one binding",
            ),
            "two bindings share an id": (
                lambda r: bindings(r)["gpt_5.6_terra"].update(
                    binding_id=bindings(r)["gpt_5.6_luna"]["binding_id"]
                ),
                "binding_id .* is used by more than one binding",
            ),
        }
        for name, (mutate, message) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(RuntimeError, message):
                load(mutate)

    def test_gpt6_routes_use_supported_minimum_and_maximum_reasoning(self):
        for model, route, window in (
            ("gpt_6_astra", "gpt-6-astra", 1_050_000),
            ("gpt_6.1_terra", "gpt-6.1-terra", 500_000),
            ("gpt_6.2_sol", "gpt-6.2-sol", 500_000),
        ):
            with self.subTest(model=model):
                spec = runner.MODEL_VARIANTS[model]
                self.assertEqual(spec["provider_route"], route)
                self.assertEqual(spec["model"], f"nolima-codex-{route}")
                self.assertEqual(spec["context_window"], window)
                self.assertIsNone(spec.get("max_output_tokens"))
                self.assertEqual(spec["reasoning_policy"]["regular"]["effort"], "low")
                self.assertFalse(spec["reasoning_policy"]["regular"]["reasoning_disable_supported"])
                self.assertEqual(spec["reasoning_policy"]["cot"]["effort"], "max")

    def test_regular_hard_subset_is_deduplicated(self):
        args = self.selection(
            ["claude_opus_5"],
            ["full_regular", "hard_regular", "hard_cot"],
            ["base"],
        )
        models, suites, lengths = runner.resolve_selection(args)
        jobs = runner.build_jobs(models, suites, lengths)
        self.assertEqual(len(jobs), 6)
        self.assertFalse(any(job["suite"] == "hard_regular" for job in jobs))

    def test_all_models_leaves_out_retired_and_explicit_only_models(self):
        explicit = ["gemini_3.6_flash", "gpt_6.1_terra", "gpt_6.2_sol"]
        models, _suites, _lengths = runner.resolve_selection(
            self.selection(["all"], ["full_regular"], ["250"])
        )
        self.assertEqual(set(models), set(runner.MODEL_VARIANTS) - set(explicit))
        models, _suites, _lengths = runner.resolve_selection(
            self.selection(explicit, ["full_regular"], ["250"])
        )
        self.assertEqual(models, explicit)

    def test_opus_5_uses_its_cliproxy_alias(self):
        opus = runner.MODEL_VARIANTS["claude_opus_5"]
        self.assertEqual(opus["transport"], "cliproxy")
        self.assertEqual(opus["model"], "nolima-claude-opus-5")
        self.assertEqual(opus["provider_route"], "claude-opus-5")
        self.assertIn(
            {"name": "claude-opus-5", "alias": "nolima-claude-opus-5"},
            doctor_module.expected_alias_section()["claude"],
        )

    def test_length_keywords_are_trimmed_to_each_model_window(self):
        models, suites, lengths = runner.resolve_selection(
            self.selection(["claude_haiku_4.5", "gpt_5.6_sol"], ["all"], ["chart"])
        )
        for jobs in (
            runner.build_jobs(models, suites, lengths),
            list(runner.selected_jobs_for_views(models, suites, lengths)),
        ):
            longest = collections.defaultdict(int)
            for job in jobs:
                longest[job["model"]] = max(longest[job["model"]], job["length"])
            self.assertEqual(longest, {"claude_haiku_4.5": 128000, "gpt_5.6_sol": 256000})
        models, _suites, _lengths = runner.resolve_selection(
            self.selection(["all"], ["all"], ["chart"])
        )
        self.assertIn("claude_haiku_4.5", models)
        # A length named explicitly still has to fit.
        with self.assertRaisesRegex(ValueError, "claude_haiku_4.5 context window"):
            runner.resolve_selection(
                self.selection(["claude_haiku_4.5"], ["full_regular"], ["chart", "256k"])
            )

    def test_invalid_combinations_fail_before_execution(self):
        model = "claude_opus_5"
        with self.assertRaisesRegex(ValueError, "hard_regular does not support 2k"):
            runner.resolve_selection(
                self.selection([model], ["hard_regular"], ["2k"])
            )
        with self.assertRaisesRegex(ValueError, "context window"):
            runner.resolve_selection(
                self.selection(
                    ["claude_haiku_4.5"],
                    ["full_regular"],
                    ["256k"],
                )
            )
        with self.assertRaisesRegex(ValueError, "unknown model variant"):
            runner.resolve_selection(
                self.selection(["claude_opus_4.8"], ["full_regular"], ["base"])
            )
        models, suites, lengths = runner.resolve_selection(
            self.selection(["gpt_5.6_sol"], ["full_regular"], ["base"])
        )
        self.assertEqual(models, ["gpt_5.6_sol"])
        self.assertEqual(suites, ["full_regular"])
        self.assertEqual(lengths["full_regular"], runner.BASE_LENGTHS)

    def test_suite_aware_output_and_reasoning_policies(self):
        status = Path("/tmp/status-is-never-persisted.json")
        build = lambda model, suite, **kwargs: runner.build_model_config(
            model, suite, status, **kwargs
        )

        gpt_regular = build("gpt_5.6_sol", "full_regular")
        self.assertIsNone(gpt_regular["max_tokens"])
        self.assertEqual(gpt_regular["timeout"], runner.REQUEST_TIMEOUT_SECONDS)
        self.assertEqual(gpt_regular["effort"], "none")
        self.assertTrue(gpt_regular["cliproxy_payload_override"])
        self.assertEqual(gpt_regular["protocol"], "nolima_unbounded")
        gpt_cot = build("gpt_5.6_sol", "hard_cot")
        self.assertIsNone(gpt_cot["max_tokens"])
        self.assertEqual(gpt_cot["effort"], "max")

        opus_regular = build("claude_opus_5", "full_regular")
        self.assertEqual(opus_regular["max_tokens"], 128_000)
        self.assertEqual(opus_regular["thinking_mode"], "disabled")
        opus_cot = build("claude_opus_5", "hard_cot")
        self.assertEqual(opus_cot["thinking_mode"], "adaptive")
        self.assertEqual(opus_cot["effort"], "max")

        fable_regular = build("claude_fable_5", "full_regular")
        self.assertEqual(fable_regular["thinking_mode"], "always")
        self.assertEqual(fable_regular["effort"], "low")
        self.assertEqual(fable_regular["max_tokens"], 128_000)
        fable = runner.MODEL_VARIANTS["claude_fable_5"]
        self.assertEqual(fable["token_count_scale_factor"], 1.30)
        self.assertEqual(runner.MODEL_VARIANTS["claude_opus_5"]["token_count_scale_factor"], 1.30)

        haiku_regular = build("claude_haiku_4.5", "full_regular")
        self.assertEqual(haiku_regular["max_tokens"], 64_000)
        self.assertEqual(haiku_regular["thinking_mode"], "disabled")
        haiku_cot = build("claude_haiku_4.5", "hard_cot")
        self.assertEqual(haiku_cot["max_tokens"], 64_000)
        self.assertEqual(haiku_cot["thinking_mode"], "manual")
        self.assertEqual(haiku_cot["thinking_budget"], 63_808)

        flash_regular = build(
            "gemini_3.6_flash", "full_regular", proxy_install=("7.2.94", "a" * 64)
        )
        self.assertEqual(flash_regular["thinking_level"], "low")
        self.assertEqual(flash_regular["client_proxy_release"], "v7.2.94")
        self.assertEqual(flash_regular["client_proxy_sha256"], "a" * 64)
        self.assertEqual(runner.proxy_version_policy_label(), ">=7.2.84")
        self.assertIsNone(flash_regular["max_tokens"])
        flash_cot = build("gemini_3.6_flash", "hard_cot")
        self.assertEqual(flash_cot["thinking_level"], "high")
        self.assertIsNone(flash_cot["max_tokens"])

        # Only Haiku's regular runs send sampling settings, so only they record them.
        self.assertEqual((haiku_regular["temperature"], haiku_regular["top_p"]), (0.0, 1.0))
        for config in (
            gpt_regular, gpt_cot, opus_regular, opus_cot, fable_regular,
            haiku_cot, flash_regular, flash_cot,
        ):
            self.assertIsNone(config["temperature"])
            self.assertIsNone(config["top_p"])

        for removed in (
            "protocol_disposition",
            "output_limit_policy",
            "output_limit_token_field",
            "combined_generation_limit_enforced",
        ):
            self.assertNotIn(removed, gpt_regular)

        self.assertEqual(cliproxy_evaluate.scaled_placement_length(128000, 1.30), 98461)
        clean_config = public_model_config(
            {
                **gpt_cot,
                "event_log_file": "/home/private-user/events.jsonl",
                "run_id": "run-1",
            }
        )
        for operational_key in (
            "status_file",
            "event_log_file",
            "run_id",
            "benchmark_model_id",
            "context_window",
        ):
            self.assertNotIn(operational_key, clean_config)

    def test_result_metadata_holding_a_home_directory_is_found(self):
        for private in ("/home/alice/run", "/Users/alice/run", "C:\\Users\\alice\\run", "c:/Users/alice"):
            with self.subTest(private):
                data = {"client_version": private, "results": [{"response": "/Users/bob is in the answer"}]}
                self.assertTrue(runner._has_private_metadata(data))
        public = {"haystack_path": "data/haystack/rand_shuffle/rand_book_1.txt", "note": "users at home"}
        self.assertFalse(runner._has_private_metadata(public))

    def test_materialized_regular_and_cot_jobs_use_isolated_model_configs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch.object(runner, "suite_dataset", return_value=[]):
                regular_path = runner.materialize_job(
                    {
                        "model": "gpt_5.6_sol",
                        "suite": "full_regular",
                        "length": 250,
                    },
                    root / "temporary",
                    root / "results",
                    "suite-policy-test",
                )
                cot_path = runner.materialize_job(
                    {
                        "model": "gpt_5.6_sol",
                        "suite": "hard_cot",
                        "length": 250,
                    },
                    root / "temporary",
                    root / "results",
                    "suite-policy-test",
                )
                hard_regular_path = runner.materialize_job(
                    {
                        "model": "gpt_5.6_sol",
                        "suite": "hard_regular",
                        "length": 250,
                    },
                    root / "temporary",
                    root / "results",
                    "suite-policy-test",
                )
            regular_job = json.loads(regular_path.read_text(encoding="utf-8"))
            cot_job = json.loads(cot_path.read_text(encoding="utf-8"))
            self.assertNotEqual(
                regular_job["model_configs_dir"],
                cot_job["model_configs_dir"],
            )
            regular_config = json.loads(
                (
                    Path(regular_job["model_configs_dir"])
                    / "gpt_5.6_sol.json"
                ).read_text(encoding="utf-8")
            )
            cot_config = json.loads(
                (
                    Path(cot_job["model_configs_dir"])
                    / "gpt_5.6_sol.json"
                ).read_text(encoding="utf-8")
            )
            hard_regular_job = json.loads(
                hard_regular_path.read_text(encoding="utf-8")
            )
            hard_regular_config = json.loads(
                (
                    Path(hard_regular_job["model_configs_dir"])
                    / "gpt_5.6_sol.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(regular_config["effort"], "none")
            self.assertEqual(cot_config["effort"], "max")
            self.assertIsNone(regular_config["max_tokens"])
            self.assertIsNone(cot_config["max_tokens"])
            self.assertTrue(regular_config["cliproxy_payload_override"])
            self.assertTrue(cot_config["cliproxy_payload_override"])
            self.assertEqual(regular_config, hard_regular_config)

    def test_doctor_and_run_read_the_proxy_config_before_checking_the_proxy(self):
        arguments = [
            "--models", "gpt_5.6_sol",
            "--suites", "full_regular",
            "--lengths", "base",
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(
                yaml.safe_dump({"access": {"api-keys": ["from-config"]}}), encoding="utf-8"
            )
            seen = []

            def record(*args, **kwargs):
                seen.append(os.environ["CLIPROXY_API_KEY"])
                return {"proxy_install": None, "route_attestation": None}

            for command, extra in (("doctor", []), ("run", ["--results-root", directory])):
                with (
                    mock.patch.dict(os.environ, {}, clear=True),
                    mock.patch.object(doctor_module, "doctor", side_effect=record),
                    mock.patch.object(
                        runner,
                        "print_workload",
                        return_value={"counts": collections.Counter(), "remaining_calls": 0, "pending_calls": 0, "refused_calls": 0,
                                      "promotable_files": 0},
                    ),
                ):
                    runner.main(
                        [command, *arguments, "--cliproxy-config", str(path), *extra]
                    )
            self.assertEqual(seen, ["from-config", "from-config"])

    def test_second_run_of_a_model_is_refused_and_other_models_are_not(self):
        job = {"model": "claude_opus_5"}
        other = {"model": "claude_haiku_4.5"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with runner.hold_writer_locks([job, job], root):
                with (
                    self.assertRaisesRegex(RuntimeError, "already writing .*claude_opus_5"),
                    runner.hold_writer_locks([other, job], root),
                ):
                    pass
                with runner.hold_writer_locks([other], root):
                    pass
            with runner.hold_writer_locks([job], root):
                pass

    def test_writer_locks_leave_existing_content_intact(self):
        job = {"model": "claude_haiku_4.5"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lock = runner.writer_lock_path(root, job["model"])
            lock.parent.mkdir(parents=True)
            lock.write_bytes(b"existing content")
            with runner.hold_writer_locks([job], root):
                self.assertEqual(lock.read_bytes(), b"existing content")

            lock.unlink()
            linked = root / "linked.txt"
            linked.write_bytes(b"unrelated file")
            try:
                lock.symlink_to(linked)
            except OSError as error:
                self.skipTest(f"Cannot create a test symlink: {error}")
            with self.assertRaises(OSError), runner.hold_writer_locks([job], root):
                self.fail("accepted a linked writer lock")
            with self.assertRaises(OSError), runner.hold_off_writers(root, [job["model"]]):
                self.fail("accepted a linked export probe")
            self.assertEqual(linked.read_bytes(), b"unrelated file")

    def test_shared_needle_file_can_be_a_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            link = Path(directory) / "needles.json"
            target = runner.official_needle_path("needle_set_hard.json")
            link.symlink_to(target.resolve())
            with mock.patch.object(runner, "official_needle_path", return_value=link):
                self.assertEqual(runner.suite_dataset("hard_regular"), json.loads(target.read_bytes()))

    def test_result_and_telemetry_refuse_special_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            os.mkfifo(path)
            self.assertEqual(runner.inspect_result(path, {})[0], "erroneous")
            options = dict(run_id="test", model="model", provider="provider")
            with self.assertRaises(OSError):
                RunTelemetry(status_file=path, event_log_file=None, **options)
            link = path.with_suffix(".events")
            target = path.with_suffix(".other")
            link.symlink_to(target)
            telemetry = RunTelemetry(status_file=None, event_log_file=link, **options)
            with self.assertRaises(OSError):
                telemetry.event("starting")
            self.assertFalse(target.exists())

    def test_an_export_probe_does_not_refuse_a_starting_run(self):
        job = {"model": "claude_haiku_4.5"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = runner.writer_lock_path(root, job["model"])
            path.parent.mkdir(parents=True)
            path.touch()
            # writer_is_active holds a shared lock for an instant, which a starting run waits out.
            probe = path.open("rb")
            runner.fcntl.flock(probe, runner.fcntl.LOCK_SH | runner.fcntl.LOCK_NB)
            with (
                mock.patch.object(runner.time, "sleep", side_effect=lambda _seconds: probe.close()) as sleep,
                runner.hold_writer_locks([job], root),
            ):
                self.assertTrue(writer_is_active(root, job["model"]))
            sleep.assert_called_once()

            # A run holds its lock throughout, so a second run is still refused after the wait.
            with (
                runner.hold_writer_locks([job], root),
                mock.patch.object(runner.time, "sleep") as sleep,
                self.assertRaisesRegex(RuntimeError, "already writing"),
                runner.hold_writer_locks([job], root),
            ):
                pass
            sleep.assert_called_once()

    def test_run_holds_the_writer_lock_while_its_jobs_run(self):
        arguments = [
            "run",
            "--models", "gpt_5.6_sol",
            "--suites", "full_regular",
            "--lengths", "base",
            "--yes",
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(
                yaml.safe_dump({"access": {"api-keys": ["key"]}}), encoding="utf-8"
            )
            root = Path(directory) / "results"
            arguments += ["--cliproxy-config", str(path), "--results-root", str(root)]

            def second_run(jobs, results_root, *args, **kwargs):
                with (
                    self.assertRaisesRegex(RuntimeError, "already writing"),
                    runner.hold_writer_locks(jobs, results_root),
                ):
                    pass

            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(
                    doctor_module,
                    "doctor",
                    return_value={"proxy_install": None, "route_attestation": None},
                ),
                mock.patch.object(
                    runner,
                    "print_workload",
                    side_effect=lambda jobs, *_: {"counts": collections.Counter(), "remaining_calls": 1, "pending_calls": 1,
                                                  "refused_calls": 0, "pending_jobs": jobs, "promotable_jobs": []},
                ),
                mock.patch.object(runner, "run_jobs", side_effect=second_run) as run_jobs,
            ):
                runner.main(arguments)
            run_jobs.assert_called_once()

    def test_the_worker_starts_from_its_package(self):
        # run starts the worker as a module of this package from evaluation/, and the worker
        # imports upstream's evaluator and connector; PYTHONSAFEPATH keeps that cwd off sys.path.
        environ = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        completed = subprocess.run(
            [sys.executable, "-u", *runner.WORKER_ARGS, "--help"],
            cwd=runner.EVALUATION_DIR,
            env=runner.worker_environment({**environ, "PYTHONSAFEPATH": "1"}),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])
        self.assertIn("--config", completed.stdout)

    def test_worker_keeps_the_writer_lock_when_the_runner_dies(self):
        model = "gpt_5.6_sol"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent, worker = start_stub_runner(directory, WAITING_WORKER)
            try:
                self.assertTrue(writer_is_active(root, model))
                parent.kill()
                parent.wait()
                self.assertTrue(runner.process_is_alive(worker))
                self.assertTrue(writer_is_active(root, model))
            finally:
                parent.kill()
                parent.wait()
                parent.stdout.close()
                parent.stderr.close()
                with contextlib.suppress(ProcessLookupError):
                    os.kill(worker, signal.SIGKILL)
            deadline = time.monotonic() + 10
            while writer_is_active(root, model) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(writer_is_active(root, model))

    def test_ctrl_c_lets_the_worker_save_the_replies_it_has(self):
        # A terminal's Ctrl-C signals the whole foreground group; a SIGINT can also reach the
        # runner alone. Either way the worker gets one SIGINT and time to save, under the lock.
        model = "gpt_5.6_sol"
        for target in ("process group", signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            with self.subTest(target), tempfile.TemporaryDirectory() as directory:
                root, marker = Path(directory), Path(directory) / "saved"
                release = root / "release"
                parent, worker = start_stub_runner(
                    directory, SAVING_WORKER, SAVED_MARKER=str(marker), ALLOW_SAVE=str(release)
                )
                try:
                    if target == "process group":
                        os.killpg(parent.pid, signal.SIGINT)
                    else:
                        os.kill(parent.pid, target)
                    wait_for_marker(release.with_suffix(".saving"))
                    self.assertTrue(writer_is_active(root, model))
                    release.touch()
                    self.assertEqual(parent.wait(timeout=30), -signal.SIGINT)
                    self.assertEqual(marker.read_text(encoding="utf-8"), "1")
                    self.assertIn("waiting up to", parent.stderr.read())
                finally:
                    parent.kill()
                    parent.wait()
                    parent.stdout.close()
                    parent.stderr.close()
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(worker, signal.SIGKILL)
                self.assertFalse(runner.process_is_alive(worker))
                self.assertFalse(writer_is_active(root, model))

    def test_a_second_ctrl_c_stops_the_worker_at_once(self):
        # However soon it follows the first: Popen.wait() alone would spend a quarter second
        # after the first waiting for the worker, and a second press inside it would count
        # as the first.
        for gap in (0.1, 0.5):
            with self.subTest(gap=gap), tempfile.TemporaryDirectory() as directory:
                marker = Path(directory) / "saved"
                release = Path(directory) / "release"
                parent, worker = start_stub_runner(
                    directory, SAVING_WORKER, SAVED_MARKER=str(marker), ALLOW_SAVE=str(release)
                )
                try:
                    os.kill(parent.pid, signal.SIGINT)
                    wait_for_marker(release.with_suffix(".saving"))
                    time.sleep(gap)
                    os.kill(parent.pid, signal.SIGINT)
                    self.assertEqual(parent.wait(timeout=10), -signal.SIGINT)
                    self.assertFalse(marker.exists())
                finally:
                    parent.kill()
                    parent.wait()
                    parent.stdout.close()
                    parent.stderr.close()
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(worker, signal.SIGKILL)
                self.assertFalse(runner.process_is_alive(worker))

    def test_a_full_stderr_holds_up_neither_stop(self):
        # With nobody reading stderr, the stop notice must not keep the grace deadline or a
        # second Ctrl-C from reaping the worker and releasing the lock.
        model = "gpt_5.6_sol"
        for case in ("grace expires", "second Ctrl-C"):
            with self.subTest(case), tempfile.TemporaryDirectory() as directory:
                root, marker = Path(directory), Path(directory) / "saved"
                read_end, write_end = os.pipe()
                parent, worker = start_stub_runner(
                    directory,
                    SAVING_WORKER,
                    stderr=write_end,
                    SAVED_MARKER=str(marker),
                    SHUTDOWN_SECONDS="0.3" if case == "grace expires" else "30",
                )
                # One blocking write fills the pipe and keeps it full.
                filler = threading.Thread(target=os.write, args=(write_end, b"x" * (1 << 20)))
                filler.start()
                try:
                    while select.select([], [write_end], [], 0)[1]:
                        time.sleep(0.01)
                    os.kill(parent.pid, signal.SIGINT)
                    if case == "second Ctrl-C":
                        time.sleep(0.2)
                        os.kill(parent.pid, signal.SIGINT)
                    deadline = time.monotonic() + 10
                    while time.monotonic() < deadline and (
                        runner.process_is_alive(worker) or writer_is_active(root, model)
                    ):
                        time.sleep(0.05)
                    self.assertFalse(runner.process_is_alive(worker))
                    self.assertFalse(writer_is_active(root, model))
                    self.assertFalse(marker.exists())
                finally:
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(worker, signal.SIGKILL)
                    parent.kill()
                    reader = threading.Thread(target=drain, args=(read_end,))
                    reader.start()
                    filler.join()
                    os.close(write_end)
                    parent.wait()
                    reader.join()
                    os.close(read_end)
                    parent.stdout.close()

    def test_ctrl_c_while_the_worker_starts_still_waits_for_it(self):
        # An interrupt inside Popen, once the worker exists, would otherwise leave it running
        # with the lock and no runner.
        model = "gpt_5.6_sol"
        with tempfile.TemporaryDirectory() as directory:
            root, marker, release = Path(directory), Path(directory) / "saved", Path(directory) / "release"
            parent, worker = start_stub_runner(
                directory, SAVING_WORKER, SAVED_MARKER=str(marker), RELEASE_LAUNCH=str(release)
            )
            try:
                os.killpg(parent.pid, signal.SIGINT)
                time.sleep(0.5)
                release.touch()
                self.assertEqual(parent.wait(timeout=30), -signal.SIGINT)
                self.assertEqual(marker.read_text(encoding="utf-8"), "1")
                self.assertIn("waiting up to", parent.stderr.read())
            finally:
                parent.kill()
                parent.wait()
                parent.stdout.close()
                parent.stderr.close()
                with contextlib.suppress(ProcessLookupError):
                    os.kill(worker, signal.SIGKILL)
            self.assertFalse(runner.process_is_alive(worker))
            self.assertFalse(writer_is_active(root, model))

    def test_stopping_the_sample_unit_signals_the_worker_once(self):
        # systemd.kill(5): the default KillMode=control-group sends KillSignal to every process
        # in the unit, so the worker would also get the runner's SIGINT while it saves; mixed
        # and process send it to the main process alone.
        guide = (runner.PACKAGE_DIR / "README.md").read_text(encoding="utf-8")
        unit = re.search(r"```ini\n(.*?)```", guide, re.DOTALL).group(1)
        settings = dict(re.findall(r"^(\w+)=(.*)$", unit, re.MULTILINE))
        kill_signal = signal.Signals[settings.get("KillSignal", "SIGTERM")]
        main_only = settings.get("KillMode", "control-group") in {"mixed", "process"}
        model = "gpt_5.6_sol"
        with tempfile.TemporaryDirectory() as directory:
            root, marker = Path(directory), Path(directory) / "saved"
            parent, worker = start_stub_runner(directory, SAVING_WORKER, SAVED_MARKER=str(marker))
            try:
                for pid in [parent.pid] if main_only else [parent.pid, worker]:
                    os.kill(pid, kill_signal)
                self.assertEqual(parent.wait(timeout=30), -signal.SIGINT)
                self.assertEqual(marker.read_text(encoding="utf-8"), "1")
            finally:
                parent.kill()
                parent.wait()
                parent.stdout.close()
                parent.stderr.close()
                with contextlib.suppress(ProcessLookupError):
                    os.kill(worker, signal.SIGKILL)
            self.assertFalse(runner.process_is_alive(worker))
            self.assertFalse(writer_is_active(root, model))

    def test_status_takes_no_concurrency(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()) as error,
            self.assertRaises(SystemExit),
        ):
            runner.main(
                [
                    "status",
                    "--models", "gpt_5.6_sol",
                    "--suites", "full_regular",
                    "--lengths", "base",
                    "--results-root", directory,
                    "--concurrency", "2",
                ]
            )
        self.assertIn("unrecognized arguments: --concurrency 2", error.getvalue())

    def test_guide_marks_every_model_that_requires_reasoning(self):
        guide = (runner.PACKAGE_DIR / "README.md").read_text(encoding="utf-8")
        required = {
            model_id for model_id in runner.MODEL_VARIANTS if runner.requires_reasoning(model_id)
        }
        self.assertTrue({"gpt_6_astra", "claude_fable_5", "gemini_3.6_flash"} <= required)
        for model_id in required:
            display_name = runner.MODEL_VARIANTS[model_id]["display_name"]
            if display_name in guide:
                self.assertIn(f"{display_name} †", guide)

    def test_context_windows_match_the_published_model_cards(self):
        # OpenAI, Anthropic and Google model pages, checked 2026-10-31. A login or a proxy
        # catalog can list less, but the chart's Claimed Length is the provider's figure.
        expected = {
            "gpt_5.6_sol": 1_050_000,
            "gpt_5.6_terra": 1_050_000,
            "gpt_5.6_luna": 1_050_000,
            "gpt_6_astra": 1_050_000,
            "claude_fable_5": 1_000_000,
            "claude_opus_5": 1_000_000,
            "claude_haiku_4.5": 200_000,
            "gemini_3.6_flash": 1_048_576,
        }
        for model, window in expected.items():
            self.assertEqual(runner.MODEL_VARIANTS[model]["context_window"], window)

    def test_cloak_default_reaches_claude_configs_only(self):
        attestation = {
            "sha256": "a" * 64,
            "cloak_default": "off",
            "bindings": [
                {"model_id": "claude_opus_5"},
                {"model_id": "gpt_5.6_sol"},
            ],
        }
        claude = runner.build_model_config(
            "claude_opus_5",
            "full_regular",
            Path("status.json"),
            route_attestation=attestation,
        )
        gpt = runner.build_model_config(
            "gpt_5.6_sol",
            "full_regular",
            Path("status.json"),
            route_attestation=attestation,
        )
        self.assertEqual(claude["client_cloak_default"], "off")
        self.assertNotIn("client_cloak_default", gpt)

    def test_a_filtered_summary_cannot_infer_effective_length(self):
        with mock.patch.object(runner, "case_tier_score", return_value=1.0):
            table = runner.compute_suite_table(Path("."), "gpt_5.6_terra", "full_regular", [32000])
        self.assertEqual(table["effective_length"], "n/a")
        self.assertEqual(table["per_length"], {32000: 1.0})

    def test_manual_budget_tracks_the_recorded_cap(self):
        current = {"max_tokens": 64000, "thinking_budget": 63808}
        self.assertIsNone(runner.output_cap_issue({"max_tokens": 32768, "thinking_budget": 32576}, current, []))
        self.assertIsNotNone(runner.output_cap_issue({**current, "thinking_budget": 1024}, current, []))

    def test_base_score_and_effective_length_match_readme_formula(self):
        case_scores = {
            "a": {250: 1.0, 500: 0.0, 1000: 0.0},
            "b": {250: 0.0, 500: 1.0, 1000: 0.0},
        }
        self.assertEqual(
            runner.calculate_base_score(case_scores, runner.BASE_LENGTHS), 1.0
        )
        self.assertEqual(
            runner.calculate_effective_length(
                {1000: 0.9, 2000: 0.84, 4000: 0.86, 8000: 0.80},
                1.0,
            ),
            "4K",
        )

    TEN_HARD_CASES = {
        "0401Inv_T15_C02_twohop",
        "0408_T01_C02_twohop",
        "0408_T04_C02_twohop",
        "0408_T05_C02_twohop",
        "0408Inv_T04_C02_twohop",
        "0408Inv_T05_C02_twohop",
        "0408Inv_T04_C02_twohop2",
        "0408Inv_T05_C02_twohop2",
        "0409Inv_T10_C02_onehop",
        "0409Inv_T04_C02_onehop",
    }

    def test_hard_regular_case_names_are_the_ten_known_cases(self):
        names = runner.expanded_case_names(runner.suite_dataset("hard_regular"))
        self.assertEqual(len(names), 10)
        self.assertEqual(set(names), self.TEN_HARD_CASES)
        # Every hard case name is a genuine full_regular case (exact subset).
        regular = set(runner.expanded_case_names(runner.suite_dataset("full_regular")))
        self.assertTrue(self.TEN_HARD_CASES <= regular)

    def test_hard_subset_invariant_passes_on_real_sets_and_fails_on_drift(self):
        self.assertEqual(runner.hard_subset_invariant(), {"ok": True, "mismatches": []})
        doctored = deepcopy(runner.suite_dataset("hard_regular"))
        test_id = next(iter(doctored[0]["tests"]))
        doctored[0]["tests"][test_id]["input_args"][0] = "DRIFT"
        real_regular = runner.suite_dataset("full_regular")

        def fake_dataset(name):
            return doctored if name == "hard_regular" else real_regular

        with mock.patch.object(runner, "suite_dataset", side_effect=fake_dataset):
            result = runner.hard_subset_invariant()
        self.assertFalse(result["ok"])
        self.assertTrue(
            any(f"{doctored[0]['id']}:{test_id}" in message for message in result["mismatches"])
        )

    def test_hard_length_coverage_skips_missing_and_raises_on_corruption(self):
        fake_books = [Path("rand_book_1"), Path("rand_book_2")]

        def coverage(path, job):
            return ("missing", [], 0) if job["length"] == 1000 else ("canonical", [], 26)

        with mock.patch.object(runner, "haystack_files", return_value=fake_books), \
                mock.patch.object(runner, "classify_result", side_effect=coverage):
            covered, skipped = runner.hard_length_coverage(
                Path("/tmp/x"), "claude_opus_5", "hard_regular", [250, 500, 1000, 4000]
            )
        self.assertEqual(covered, [250, 500, 4000])
        self.assertEqual(skipped, [1000])

        def corrupt(path, job):
            if path.stem == "rand_book_1":
                return "missing", [], 0
            return "erroneous", ["boom"], 0

        with mock.patch.object(runner, "haystack_files", return_value=fake_books), \
                mock.patch.object(runner, "classify_result", side_effect=corrupt):
            with self.assertRaisesRegex(RuntimeError, "Cannot summarize"):
                runner.hard_length_coverage(
                    Path("/tmp/x"), "claude_opus_5", "hard_regular", [250]
                )

    def test_hard_baseline_is_independent_of_display_columns(self):
        def coverage(root, model, suite, lengths, cloak, *, scores_out):
            for length in lengths:
                scores_out[length] = {"case": 1.0 if length == 250 else 0.5}
            return list(lengths), []

        with (
            mock.patch.object(runner, "hard_length_coverage", side_effect=coverage),
            mock.patch.object(runner, "expanded_case_names", return_value=["case"]),
        ):
            table = runner.compute_suite_table(Path("."), "m", "hard_regular", [1000, 4000])
        self.assertEqual(table["base_score"], 1.0)
        self.assertEqual(table["covered_lengths"], [1000, 4000])

    def test_compute_suite_table_hard_restricts_to_available_coverage(self):
        with mock.patch.object(
            runner, "hard_length_coverage", return_value=([250, 500, 4000], [1000, 8000])
        ), mock.patch.object(runner, "case_tier_score", return_value=0.5):
            table = runner.compute_suite_table(
                Path("/tmp"), "m", "hard_regular",
                [250, 500, 1000, 4000, 8000],
            )
        self.assertEqual(table["covered_lengths"], [250, 500, 4000])
        self.assertEqual(table["skipped_lengths"], [1000, 8000])
        self.assertEqual(table["base_lengths_used"], [])
        self.assertEqual(set(table["per_length"]), {250, 500, 4000})
        self.assertIsNone(table["base_score"])
        self.assertIsNone(table["threshold"])
        self.assertEqual(table["effective_length"], "n/a")

    def test_run_statuses_are_isolated_and_checkpoint_states_are_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            results_root = Path(directory)
            profile_root = results_root / "nolima_unbounded"
            run_id = "run-1"
            terra = "gpt_5.6_terra"
            haiku = "claude_haiku_4.5"
            gemini = "gemini_3.6_flash"
            terra_active = (
                profile_root
                / "regular"
                / terra
                / "CL250"
                / "case-a"
                / "book.json"
            )
            terra_queued = terra_active.with_name("book-queued.json")
            gemini_orphaned = (
                profile_root
                / "regular"
                / gemini
                / "CL250"
                / "case-a"
                / "book.json"
            )
            for path in (terra_active, terra_queued, gemini_orphaned):
                partial = runner.partial_path(path)
                partial.parent.mkdir(parents=True, exist_ok=True)
                partial.write_text("{}\n", encoding="utf-8")

            for model, current_result in (
                (terra, terra_active.relative_to(profile_root).as_posix()),
                (haiku, None),
            ):
                status_file, event_file = runner.run_metadata_paths(
                    results_root,
                    run_id,
                    model,
                )
                telemetry = RunTelemetry(
                    status_file=status_file,
                    event_log_file=event_file,
                    run_id=run_id,
                    model=model,
                    provider="fake",
                    profile="nolima_unbounded",
                )
                telemetry.update(
                    state="running",
                    worker_pid=os.getpid(),
                    current_result=current_result,
                    selected_jobs=[
                        {"suite": "full_regular", "length": 250}
                    ],
                )

            statuses = runner.read_statuses(
                results_root,
                [terra, haiku],
                run_id,
            )
            self.assertEqual({item["model"] for item in statuses}, {terra, haiku})
            self.assertTrue(all(runner.status_is_active(item) for item in statuses))
            stale = {**statuses[0], "updated_unix": 0}
            self.assertFalse(runner.status_is_active(stale))
            jobs = [
                {
                    "model": terra,
                    "suite": "full_regular",
                    "length": 250,
                },
                {
                    "model": gemini,
                    "suite": "full_regular",
                    "length": 250,
                },
            ]

            def expected_files(job, _results_root):
                if job["model"] == terra:
                    return [terra_active, terra_queued]
                return [gemini_orphaned]

            with (
                mock.patch.object(
                    runner,
                    "expected_files",
                    side_effect=expected_files,
                ),
                mock.patch.object(
                    runner,
                    "inspect_result",
                    return_value=("partial", [], 1, 0),
                ),
            ):
                states = runner.checkpoint_states(
                    jobs,
                    results_root,
                    statuses,
                )
            self.assertEqual(states, {"active": 1, "queued": 1, "orphaned": 1})

    def test_telemetry_redacts_paths_urls_usernames_and_secrets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            status_file = root / "status.json"
            event_file = root / "events.jsonl"
            telemetry = RunTelemetry(
                status_file=status_file,
                event_log_file=event_file,
                run_id="safe-run",
                model="safe-model",
                provider="safe-provider",
                profile="nolima_unbounded",
            )
            telemetry.update(
                state="failed",
                current_result="regular/safe-model/CL250/case/book.json",
                error="/home/private-user/project failed at http://127.0.0.1:8317/v1",
                api_key="do-not-log",
            )
            telemetry.event(
                "provider_failed",
                error="/tmp/private/config at https://example.invalid/path",
                refresh_token="also-secret",
            )
            payload = status_file.read_text(encoding="utf-8")
            events = event_file.read_text(encoding="utf-8")
            combined = payload + events
            self.assertNotIn("private-user", combined)
            self.assertNotIn("/home/", combined)
            self.assertNotIn("/tmp/", combined)
            self.assertNotIn("127.0.0.1", combined)
            self.assertNotIn("example.invalid", combined)
            self.assertNotIn("do-not-log", combined)
            self.assertNotIn("also-secret", combined)
            self.assertEqual(status_file.stat().st_mode & 0o777, 0o600)
            self.assertEqual(event_file.stat().st_mode & 0o777, 0o600)

    def test_telemetry_redacts_a_secret_set_after_import_before_it_reads_paths(self):
        # The runner exports the client key after this module is imported, and a base64 secret
        # holds "+/", which the path pattern would otherwise cut in two.
        plain, encoded = "lateFAKEkey0123456789", "AAAAbbbbCCCC+/ddddEEEE/ffffGGGG=="
        with mock.patch.dict(os.environ, {"NOLIMA_LATE_API_KEY": plain, "NOLIMA_ENCODED_TOKEN": encoded}):
            for secret in (plain, encoded):
                for template in ("{}", "Bearer {}", "key {} read from /home/someone/key.txt"):
                    with self.subTest(secret=secret[:4], template=template):
                        text = sanitize_string(template.format(secret))
                        self.assertIn("<redacted-secret>", text)
                        for piece in (secret[:8], secret[-8:]):
                            self.assertNotIn(piece, text)
        self.assertEqual(sanitize_string(f"key {plain}"), f"key {plain}")

    def test_keyboard_setting_does_not_redact_a_model(self):
        with mock.patch.dict(os.environ, {"KEYBOARD_LAYOUT": "gpt_5.6_sol", "CREDENTIALS": "private-value"}):
            self.assertEqual(sanitize_value("gpt_5.6_sol"), "gpt_5.6_sol")
            self.assertEqual(sanitize_value("private-value"), "<redacted-secret>")

    def test_telemetry_redacts_header_and_password_fields_but_not_token_counts(self):
        fields = {
            "x-goog-api-key": "v1",
            "X-Api-Key": "v2",
            "password": "v3",
            "Set-Cookie": "v4",
            "credential": "v5",
            "nested": [{"proxy_password": "v6"}],
            "prompt_tokens": 7,
            "completion_tokens": 3,
        }
        redacted = sanitize_value(fields)
        self.assertEqual(
            redacted,
            {
                "x-goog-api-key": "<redacted>",
                "X-Api-Key": "<redacted>",
                "password": "<redacted>",
                "Set-Cookie": "<redacted>",
                "credential": "<redacted>",
                "nested": [{"proxy_password": "<redacted>"}],
                "prompt_tokens": 7,
                "completion_tokens": 3,
            },
        )

    def test_telemetry_writes_no_number_that_is_not_json(self):
        def refuse(token):
            raise AssertionError(f"{token} is not JSON")

        with tempfile.TemporaryDirectory() as directory:
            status_file, event_file = Path(directory) / "status.json", Path(directory) / "events.jsonl"
            telemetry = RunTelemetry(
                status_file=status_file, event_log_file=event_file, run_id="run", model="model", provider="provider"
            )
            telemetry.update(state="quota_cooldown", retry_after_seconds=float("inf"), waited_seconds=1.5)
            telemetry.event("quota_cooldown", retry_after_seconds=float("nan"), nested=[float("-inf")])
            status = json.loads(status_file.read_text(encoding="utf-8"), parse_constant=refuse)
            event = json.loads(event_file.read_text(encoding="utf-8"), parse_constant=refuse)
        self.assertIsNone(status["retry_after_seconds"])
        self.assertEqual(status["waited_seconds"], 1.5)
        self.assertIsNone(event["retry_after_seconds"])
        self.assertEqual(event["nested"], [None])

    def test_an_unreadable_status_file_neither_stops_a_run_nor_a_status_read(self):
        model, run_id = "gpt_5.6_terra", "run-1"
        # Not UTF-8, an integer past Python's digit limit, and nesting past its recursion limit.
        for raw in (b"\xff\xfe", b"9" * 5000, b"[" * 100_000):
            with self.subTest(raw[:2]), tempfile.TemporaryDirectory() as directory:
                results_root = Path(directory)
                status_file, event_file = runner.run_metadata_paths(results_root, run_id, model)
                status_file.parent.mkdir(parents=True)
                status_file.write_bytes(raw)
                statuses = runner.read_statuses(results_root, [model], run_id)
                self.assertEqual([item["state"] for item in statuses], ["unreadable"])
                telemetry = RunTelemetry(
                    status_file=status_file, event_log_file=event_file, run_id=run_id, model=model, provider="fake"
                )
                status_file.write_bytes(raw)
                telemetry.update(state="running")
                self.assertEqual(json.loads(status_file.read_text(encoding="utf-8"))["state"], "running")

    def test_a_reply_with_half_a_surrogate_pair_is_saved(self):
        payload = {"results": [{"response": "Yuki \ud83d"}], "needle": "café"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            atomic_write_json(path, payload)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), payload)
            self.assertEqual([item.name for item in Path(directory).iterdir()], ["result.json"])
            # Any other text is still written as it is, not as escapes.
            atomic_write_json(path, {"needle": "café"})
            self.assertIn("café", path.read_text(encoding="utf-8"))

    def test_a_refusal_category_has_a_bounded_length(self):
        longest = "a" * 64
        self.assertEqual(refusal_category(longest), longest)
        self.assertEqual(refusal_category(longest + "a"), "unspecified")
        self.assertFalse(refusal_record_issue({"status_code": 400, "category": longest}))
        self.assertTrue(refusal_record_issue({"status_code": 400, "category": longest + "a"}))

    def test_failure_fields_keep_a_provider_reply_out(self):
        import anthropic
        import httpx
        import openai

        request = httpx.Request("POST", "http://127.0.0.1:8317/v1/responses")
        for error in (
            anthropic.BadRequestError("quoting PROMPT-MARKER", response=httpx.Response(400, request=request), body=None),
            openai.BadRequestError("quoting PROMPT-MARKER", response=httpx.Response(400, request=request), body=None),
        ):
            with self.subTest(type(error).__module__):
                self.assertEqual(failure_fields(error), {"error_type": "BadRequestError", "status_code": 400})
        status_error = httpx.HTTPStatusError(
            "quoting PROMPT-MARKER", request=request, response=httpx.Response(400, request=request)
        )
        self.assertEqual(failure_fields(status_error), {"error_type": "HTTPStatusError", "status_code": 400})
        # A built-in error raised while reading a reply can hold a provider's value, so no
        # message goes to the logs.
        self.assertEqual(
            failure_fields(ValueError("invalid literal for int() with base 10: 'PROMPT-MARKER'")),
            {"error_type": "ValueError"},
        )
        self.assertEqual(failure_fields(RuntimeError("Saved result conflicts with this run")), {"error_type": "RuntimeError"})

    def test_result_stored_under_another_case_or_haystack_is_not_canonical(self):
        data = {
            "test_name": "case_a",
            "haystack_path": "data/haystack/rand_shuffle/rand_book_1.txt",
            "haystack_hash": runner.expected_haystack_hash("rand_book_1"),
            "eval_name": "model_case_a_rand_book_1",
        }
        root = Path("results/CL1K")
        self.assertEqual(runner._location_issues(data, root / "case_a/rand_book_1.json"), [])
        self.assertEqual(
            runner._location_issues(data, root / "case_a/rand_book_1.partial.json"), []
        )
        moved = runner._location_issues(data, root / "case_b/rand_book_1.json")
        self.assertEqual(len(moved), 2)
        self.assertTrue(all(issue.startswith("conflicting") for issue in moved))
        renamed = runner._location_issues(data, root / "case_a/rand_book_2.json")
        self.assertEqual(len(renamed), 2)
        # Rewriting the unhashed path fields does not disguise book 1's content.
        forged = {
            **data,
            "haystack_path": "data/haystack/rand_shuffle/rand_book_2.txt",
            "eval_name": "model_case_a_rand_book_2",
        }
        self.assertEqual(
            runner._location_issues(forged, root / "case_a/rand_book_2.json"),
            ["conflicting haystack identity: content hash is not that of 'rand_book_2'"],
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case_b" / "rand_book_1.json"
            path.parent.mkdir()
            path.write_text(json.dumps({**data, "results": []}), encoding="utf-8")
            with mock.patch.object(runner, "_result_issues", return_value=[]) as issues:
                runner.classify_result(path, {})
            self.assertEqual(issues.call_args.kwargs["path"], path)

    def test_malformed_result_files_are_classified_not_crashes(self):
        job = {
            "model": "gpt_5.6_sol",
            "suite": "full_regular",
            "length": 250,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = runner.expected_files(job, Path(directory))[0]
            path.parent.mkdir(parents=True)
            # The last two are an integer past Python's digit limit and nesting past its
            # recursion limit.
            for raw in (b"[]", b"null", b"7", b'"text"', b"\xff\xfe", b"{", b"9" * 5000, b"[" * 100_000):
                with self.subTest(raw[:8]):
                    path.write_bytes(raw)
                    kind, issues, count = runner.classify_result(path, job)
                    self.assertEqual((kind, count), ("erroneous", 0))
                    self.assertTrue(issues)
            placement = {"response": "Yuki", "selected_character": "Yuki", "metric": 1, "finish_reason": "stop"}
            fields = (
                {"model_config": "text"},
                {"task_template": ["text"]},
                {"results": [None]},
                {"results": ["text"]},
                {"results": [{**placement, "resolved_model": ["list"]}]},
                {"results": [{**placement, "transport_provenance": "api_key"}]},
            )
            for field in fields:
                with self.subTest(field):
                    path.write_text(json.dumps(field), encoding="utf-8")
                    kind, issues, _count = runner.classify_result(path, job)
                    self.assertNotEqual(kind, "canonical")
                    self.assertTrue(issues)
            self.assertTrue(any("malformed transport provenance" in issue for issue in issues))

    def _stored_result(self, job, directory, placement, config_values=()):
        config = public_model_config(
            runner.build_model_config(job["model"], job["suite"], Path("status.json"))
        )
        config.update(config_values)
        path = runner.expected_files(job, Path(directory))[0]
        case, book = path.parent.name, path.stem
        data = {
            **runner.expected_identity(job, case, book, config),
            "model_config": config,
            "eval_name": f"{job['model']}_{case}_{book}",
            "results": [
                {
                    "placement_index": index,
                    "response": "Yuki",
                    "selected_character": "Yuki",
                    "metric": 1,
                    "finish_reason": "end_turn",
                    "completion_tokens": 1,
                    **placement,
                }
                for index in range(26)
            ],
        }
        data["test_hash"] = runner.result_hash(data)
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        return path, data

    def test_saved_results_count_only_for_the_experiment_this_run_would_run(self):
        job = {"model": "claude_haiku_4.5", "suite": "hard_regular", "length": 250}
        with tempfile.TemporaryDirectory() as directory:
            path, data = self._stored_result(job, directory, {}, {"client_cloak_default": "off"})
            self.assertEqual(runner.classify_result(path, {**job, "cloak": "off"})[0], "canonical")
            # Without a cloak, as in plan, the saved one is taken as given.
            self.assertEqual(runner.classify_result(path, job)[0], "canonical")
            kind, issues, _ = runner.classify_result(path, {**job, "cloak": "on"})
            self.assertEqual(kind, "conflicting")
            self.assertIn("conflicting client cloak default", issues)

            # A self-consistent file from another seed is not this experiment.
            reseeded = {**data, "seed": data["seed"] + 1}
            reseeded["test_hash"] = runner.result_hash(reseeded)
            path.write_text(json.dumps(reseeded), encoding="utf-8")
            kind, issues, _ = runner.classify_result(path, job)
            self.assertEqual((kind, issues), ("conflicting", ["conflicting experiment identity: seed"]))

            # Nor is an untouched file once the suite's needle changes.
            path.write_text(json.dumps(data), encoding="utf-8")
            case = path.parent.name
            fields = runner.expected_case_fields(job["suite"])
            changed = {**fields, case: {**fields[case], "needle": "A different needle."}}
            with mock.patch.object(runner, "expected_case_fields", return_value=changed):
                kind, issues, _ = runner.classify_result(path, job)
            self.assertEqual((kind, issues), ("conflicting", ["conflicting experiment identity: needle"]))

    def test_validate_and_summarize_count_results_only_under_the_selected_cloak(self):
        job = {"model": "claude_haiku_4.5", "suite": "hard_regular", "length": 250}
        with tempfile.TemporaryDirectory() as directory:
            self._stored_result(job, directory, {}, {"client_cloak_default": "off"})
            selection = ["--models", job["model"], "--suites", job["suite"], "--lengths", "250",
                         "--results-root", directory]
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                runner.main(["validate", *selection, "--allow-incomplete", "--cloak", "off"])
            self.assertIn("canonical=1", out.getvalue())
            out = io.StringIO()
            with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as caught:
                runner.main(["validate", *selection, "--allow-incomplete", "--cloak", "on"])
            self.assertEqual(caught.exception.code, 1)
            self.assertIn("conflicting=1", out.getvalue())
            with mock.patch.object(runner, "compute_suite_table", side_effect=RuntimeError("stop")) as table:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    runner.main(["summarize", *selection, "--cloak", "on"])
            self.assertEqual(table.call_args.args[-1], "on")

    def test_boolean_placement_index_is_invalid(self):
        job = {"model": "claude_haiku_4.5", "suite": "hard_regular", "length": 250}
        with tempfile.TemporaryDirectory() as directory:
            path, data = self._stored_result(job, directory, {})
            self.assertEqual(runner.classify_result(path, job)[0], "canonical")
            data["results"][1]["placement_index"] = True
            path.write_text(json.dumps(data), encoding="utf-8")
            kind, issues, _ = runner.classify_result(path, job)
            self.assertEqual(kind, "erroneous")
            self.assertIn("invalid placement index True", issues)

    def test_a_finished_file_with_placements_out_of_order_is_not_canonical(self):
        # The worker refuses such a file, so plan, status and validate must not count it.
        job = {"model": "claude_haiku_4.5", "suite": "hard_regular", "length": 250}
        with tempfile.TemporaryDirectory() as directory:
            path, data = self._stored_result(job, directory, {})
            data["results"].reverse()
            path.write_text(json.dumps(data), encoding="utf-8")
            kind, issues, _ = runner.classify_result(path, job)
            self.assertEqual((kind, issues), ("erroneous", ["placements are incorrectly ordered"]))
            # A checkpoint holds its placements in the order they were answered.
            partial = runner.partial_path(path)
            data["results"] = data["results"][:5]
            path.rename(partial)
            partial.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(runner.classify_result(path, job)[:2], ("partial", []))

    def test_a_saved_output_limit_that_is_not_a_number_is_an_issue_not_a_crash(self):
        job = {"model": "claude_haiku_4.5", "suite": "hard_regular", "length": 250}
        for saved in ("64000", [], {}, True, 191.5):
            with self.subTest(saved=saved), tempfile.TemporaryDirectory() as directory:
                path, _ = self._stored_result(job, directory, {}, {"max_tokens": saved})
                kind, issues, _ = runner.classify_result(path, job)
                self.assertEqual(kind, "conflicting")
                self.assertEqual(
                    issues,
                    [f"conflicting generation settings: saved max_tokens={saved!r} is not a whole number"],
                )
                partial = runner.partial_path(path)
                path.rename(partial)
                kind, issues, _ = runner.classify_result(path, job)
                self.assertEqual(kind, "conflicting")
                self.assertIn(f"max_tokens={saved!r}", issues[0])

    def test_truncated_answers_and_resumed_settings_conflict_with_a_new_cap(self):
        job = {"model": "claude_haiku_4.5", "suite": "hard_regular", "length": 250}
        with tempfile.TemporaryDirectory() as directory:
            path, data = self._stored_result(
                job, directory, {"finish_reason": "max_tokens"}, {"max_tokens": 192}
            )
            kind, issues, _ = runner.classify_result(path, job)
            self.assertEqual(kind, "conflicting")
            self.assertIn("cut off at max_tokens=192", issues[0])

            partial = runner.partial_path(path)
            data["results"] = [{**result, "finish_reason": "end_turn"} for result in data["results"][:5]]
            path.rename(partial)
            partial.write_text(json.dumps(data), encoding="utf-8")
            kind, issues, _ = runner.classify_result(path, job)
            self.assertEqual(kind, "conflicting")
            self.assertIn("checkpoint ran with max_tokens=192", issues[0])

    def test_expected_case_fields_equal_upstream_build_tests(self):
        import run_tests

        for suite in runner.SUITES:
            with self.subTest(suite=suite), tempfile.TemporaryDirectory() as directory:
                needle_set = Path(directory) / "needles.json"
                needle_set.write_text(json.dumps(runner.suite_dataset(suite)), encoding="utf-8")
                tests = run_tests.build_tests(SimpleNamespace(needle_set_path=needle_set, base_seed=42))
                fields = runner.expected_case_fields(suite)
                self.assertEqual(list(fields), [test["test_name"] for test in tests])
                for test in tests:
                    self.assertEqual(
                        fields[test["test_name"]],
                        {key: test[key] for key in fields[test["test_name"]]},
                    )
        self.assertEqual(runner.DEFAULT_TASK_TEMPLATE, run_tests.DEFAULT_TASK_TEMPLATE)

    def test_recorded_limit_and_conversion_record_are_not_conflicts(self):
        job = {
            "model": "claude_haiku_4.5",
            "suite": "hard_cot",
            "length": 250,
        }
        with tempfile.TemporaryDirectory() as directory:
            # As Haiku's stored hard_cot files record them.
            recorded = {"max_tokens": 32768, "thinking_budget": 32576, "client_cloak_default": "off"}
            path, data = self._stored_result(job, directory, {}, recorded)
            self.assertEqual(runner.classify_result(path, job), ("canonical", [], 26))

            data["conversion"] = {"source_sha256": "a" * 64}
            self.assertEqual(data["test_hash"], runner.result_hash(data))
            path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(runner.classify_result(path, job), ("canonical", [], 26))

            # A worker at today's limit and budget skips the file, so missing files can be filled.
            config = runner.build_model_config(
                job["model"], job["suite"], Path("status.json"),
                route_attestation={"sha256": "0" * 64, "bindings": [{"model_id": job["model"]}],
                                   "cloak_default": "off"},
            )
            self.assertEqual((config["max_tokens"], config["thinking_budget"]), (64000, 63808))
            tester = ResumableTester.__new__(ResumableTester)
            tester.document_depth_percent_intervals = 26
            tester.model_config = config
            requested = {**data, "model_config": public_model_config(config)}
            requested.pop("conversion")
            self.assertEqual(data["test_hash"], tester.get_hash(requested))
            saved = tester._validate_saved_result(data, tester.get_hash(requested), require_complete=True)
            self.assertEqual(len(saved), 26)

    def test_leftover_partial_beside_a_valid_result_is_not_a_conflict(self):
        job = {
            "model": "claude_haiku_4.5",
            "suite": "hard_cot",
            "length": 250,
        }
        with tempfile.TemporaryDirectory() as directory:
            path, data = self._stored_result(job, directory, {})
            runner.partial_path(path).write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(runner.classify_result(path, job), ("canonical", [], 26))
            runner.partial_path(path).write_text("{}", encoding="utf-8")
            self.assertEqual(runner.inspect_result(path, job)[0], "conflicting")
            self.assertEqual(runner.partial_path(path).read_bytes(), b"{}")
            data["results"].pop()
            path.write_text(json.dumps(data), encoding="utf-8")
            kind, issues, _count = runner.classify_result(path, job)
            self.assertEqual(kind, "conflicting")
            self.assertEqual(issues[0], "canonical and partial files both exist")

    def test_provider_refusals_are_open_work_counted_apart(self):
        job = {"model": "claude_haiku_4.5", "suite": "hard_regular", "length": 250}
        record = {"placement_index": 5, "status_code": 400, "category": "cyber", "route": "subscription"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, data = self._stored_result(job, directory, {})
            partial = runner.partial_path(path)
            checkpoint = {
                **data,
                "results": [result for result in data["results"] if result["placement_index"] != 5],
                "skipped_placements": [record],
            }
            path.rename(partial)
            partial.write_text(json.dumps(checkpoint), encoding="utf-8")
            self.assertEqual(runner.classify_result(path, job), ("partial", [], 25))
            with mock.patch.object(runner, "expected_files", lambda _job, _root: [path]):
                report = runner.workload([job], root)
                self.assertEqual(
                    (report["remaining_calls"], report["refused_calls"], report["pending_calls"]), (1, 1, 0)
                )
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    runner.status([job], root)
                # The refused placement is not complete; the job's other files are patched away.
                self.assertIn("Calls complete: 1,299/1,300", out.getvalue())
                self.assertIn("Provider refusals recorded: 1", out.getvalue())

                # With only refusals left, a run sends nothing unless asked to retry them.
                selection = ["--models", job["model"], "--suites", job["suite"], "--lengths", "250",
                             "--results-root", directory, "--cliproxy-config", "unused.yaml", "--yes"]
                state = {"proxy_install": None, "route_attestation": None}
                with (
                    mock.patch.object(doctor_module, "export_cliproxy_client_settings"),
                    mock.patch.object(doctor_module, "doctor", return_value=state),
                    mock.patch.object(runner, "run_jobs") as run_jobs,
                ):
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        runner.main(["run", *selection])
                    run_jobs.assert_not_called()
                    self.assertIn("Nothing to run", out.getvalue())
                    self.assertIn("--retry-policy-refusals", out.getvalue())
                    with contextlib.redirect_stdout(io.StringIO()):
                        runner.main(["run", *selection, "--retry-policy-refusals"])
                    self.assertIs(run_jobs.call_args.kwargs["retry_refusals"], True)

                # The worker is told to retry only when asked, and a run that ends with
                # refusals says so instead of claiming to be finished.
                for retry in (False, True):
                    with tempfile.TemporaryDirectory() as temporary:
                        config = runner.materialize_job(
                            job, Path(temporary), root, runner.generate_run_id(), retry_refusals=retry
                        )
                        self.assertIs(json.loads(config.read_text(encoding="utf-8"))["retry_refusals"], retry)
                with (
                    mock.patch.object(runner, "materialize_job", return_value=Path("job.json")),
                    mock.patch.object(runner, "run_worker", return_value=0),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    run_id = runner.run_jobs([job], root, 1, retry_refusals=True)
                status_file, event_file = runner.run_metadata_paths(root, run_id, job["model"])
                run_state = json.loads(status_file.read_text(encoding="utf-8"))
                self.assertEqual(run_state["state"], "finished_with_refusals")
                self.assertIs(run_state["retry_refusals"], True)
                self.assertIn('"run_finished_with_refusals"', event_file.read_text(encoding="utf-8"))

            # Refusal records are checked, and a finished result cannot hold an open one.
            for label, skipped in {
                "answered placement": [{**record, "placement_index": 0}],
                "duplicate": [record, record],
                "unknown status": [{**record, "status_code": 500}],
                "malformed category": [{**record, "category": "Cyber!"}],
                "no route": [{key: value for key, value in record.items() if key != "route"}],
                "not a list": record,
            }.items():
                with self.subTest(label):
                    partial.write_text(json.dumps({**checkpoint, "skipped_placements": skipped}), encoding="utf-8")
                    kind, issues, _ = runner.classify_result(path, job)
                    self.assertEqual(kind, "erroneous")
                    self.assertIn("invalid provider refusal record", issues)
            partial.unlink()
            path.write_text(json.dumps({**data, "skipped_placements": [record]}), encoding="utf-8")
            self.assertIn("result has unresolved provider refusals", runner.classify_result(path, job)[1])

            # A stored refusal is not an answer; an answer given on a retry records the refusal.
            refused = deepcopy(data)
            refused["results"][5].update(response="[PROVIDER_REFUSAL]", finish_reason="refusal", metric=0)
            path.write_text(json.dumps(refused), encoding="utf-8")
            self.assertIn("placement 5 has invalid finish_reason", runner.classify_result(path, job)[1])
            for trace, expected in (
                ({"status_code": 400, "category": "cyber"}, ("canonical", [])),
                ({"status_code": 400}, ("erroneous", ["placement 5 has an invalid provider refusal record"])),
            ):
                answered = deepcopy(data)
                answered["results"][5]["provider_refusal"] = trace
                path.write_text(json.dumps(answered), encoding="utf-8")
                self.assertEqual(runner.classify_result(path, job)[:2], expected)

    def test_counting_work_reads_each_checkpoint_once(self):
        # A worker can promote a checkpoint between two reads, so a count reads it once.
        job = {"model": "claude_haiku_4.5", "suite": "hard_regular", "length": 250}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, data = self._stored_result(job, directory, {})
            partial = runner.partial_path(path)
            path.rename(partial)
            read = runner.load_json

            def read_then_promote(candidate):
                loaded = read(candidate)
                if candidate == partial and partial.exists():
                    path.write_text(json.dumps(data), encoding="utf-8")
                    partial.unlink()
                return loaded

            with (
                mock.patch.object(runner, "expected_files", lambda _job, _root: [path]),
                mock.patch.object(runner, "load_json", side_effect=read_then_promote),
            ):
                report = runner.workload([job], root)
            self.assertEqual((report["remaining_calls"], report["refused_calls"]), (0, 0))

    def test_run_promotes_a_fully_answered_checkpoint_without_provider_calls(self):
        # A stop between the last answer and promotion leaves a checkpoint with every
        # placement, which only a worker under the writer lock turns into a result.
        job = {"model": "claude_haiku_4.5", "suite": "hard_regular", "length": 250}
        other = {"model": "claude_haiku_4.5", "suite": "hard_regular", "length": 500}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, _data = self._stored_result(job, directory, {})
            path.rename(runner.partial_path(path))
            with mock.patch.object(runner, "expected_files", lambda candidate, _root: [path] if candidate["length"] == 250 else []):
                report = runner.workload([job, other], root)
                self.assertEqual((report["pending_calls"], report["promotable_jobs"]), (0, [job]))
                selection = ["--models", job["model"], "--suites", job["suite"], "--lengths", "250", "500",
                             "--results-root", directory, "--cliproxy-config", "unused.yaml"]
                state = {"proxy_install": None, "route_attestation": None}
                with (
                    mock.patch.object(doctor_module, "export_cliproxy_client_settings"),
                    mock.patch.object(doctor_module, "doctor", return_value=state),
                    mock.patch.object(runner, "run_jobs") as run_jobs,
                ):
                    with (
                        contextlib.redirect_stdout(io.StringIO()),
                        contextlib.redirect_stderr(io.StringIO()) as errors,
                        self.assertRaises(SystemExit),
                    ):
                        runner.main(["run", *selection])
                    run_jobs.assert_not_called()
                    self.assertIn("1 fully answered checkpoint", errors.getvalue())
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        runner.main(["run", *selection, "--yes"])
                    self.assertNotIn("Nothing to run", out.getvalue())
                    self.assertIn("Fully answered checkpoints to promote: 1", out.getvalue())
                    # Only the job holding the checkpoint is dispatched.
                    self.assertEqual(
                        [(sent["model"], sent["length"]) for sent in run_jobs.call_args.args[0]],
                        [(job["model"], 250)],
                    )

    def test_a_relative_results_root_names_one_lock_and_one_tree(self):
        # The worker runs in evaluation/, so a relative root would name another tree and lock.
        job = {"model": "claude_haiku_4.5", "suite": "hard_regular", "length": 250}
        with tempfile.TemporaryDirectory() as directory:
            caller = Path(directory).resolve()
            seen = []

            @contextlib.contextmanager
            def record_locks(jobs, results_root):
                seen.append(results_root)
                yield {}

            state = {"proxy_install": None, "route_attestation": None}
            # A relative data directory resolves the same way; the link stands in for a copy.
            (caller / "relative-data").symlink_to(runner.data_dir(), target_is_directory=True)
            previous = Path.cwd()
            os.chdir(caller)
            try:
                with (
                    mock.patch.dict(os.environ, {"NOLIMA_DATA_DIR": "relative-data"}),
                    mock.patch.object(doctor_module, "export_cliproxy_client_settings"),
                    mock.patch.object(doctor_module, "doctor", return_value=state),
                    mock.patch.object(runner, "hold_writer_locks", record_locks),
                    mock.patch.object(runner, "run_jobs") as run_jobs,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    runner.main([
                        "run", "--models", job["model"], "--suites", job["suite"], "--lengths", "250",
                        "--results-root", "results", "--cliproxy-config", "unused.yaml", "--yes",
                    ])
                    self.assertEqual(runner.data_dir(), caller / "relative-data")
            finally:
                os.chdir(previous)
            self.assertEqual(seen, [caller / "results"])
            self.assertEqual(run_jobs.call_args.args[1], caller / "results")

    def test_eta_counts_the_refusals_a_run_is_retrying(self):
        job = {"model": "claude_haiku_4.5", "suite": "hard_regular", "length": 250}
        cot_job = {**job, "suite": "hard_cot"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {}
            for each in (job, cot_job):
                path, data = self._stored_result(each, directory, {})
                partial = runner.partial_path(path)
                path.rename(partial)
                partial.write_text(
                    json.dumps({
                        **data,
                        "results": [r for r in data["results"] if r["placement_index"] not in (3, 4)],
                        "skipped_placements": [
                            {"placement_index": index, "status_code": 400, "category": "cyber", "route": "subscription"}
                            for index in (3, 4)
                        ],
                    }),
                    encoding="utf-8",
                )
                paths[each["suite"]] = path
            status_file, event_file = runner.run_metadata_paths(root, "run-1", job["model"])
            telemetry = RunTelemetry(
                status_file=status_file, event_log_file=event_file, run_id="run-1",
                model=job["model"], provider="fake", profile="nolima_unbounded",
            )
            # A run that leaves refusals open has nothing left to send. One retrying them has the
            # two in its own job, not the two in the job status also shows, less every refusal
            # the run has recorded, whether a retry refused again or a first refusal.
            for retrying, refused_this_run, eta in (
                (False, 0, "ETA: 0:00:00"), (True, 0, "ETA: 0:00:02"), (True, 1, "ETA: 0:00:01"),
                (True, 3, "ETA: 0:00:00"),
            ):
                with self.subTest(retrying=retrying, refused_this_run=refused_this_run):
                    telemetry.update(
                        state="running", worker_pid=os.getpid(), recent_calls_per_second=1.0,
                        retry_refusals=retrying, refused_this_run=refused_this_run,
                        selected_jobs=[{"suite": job["suite"], "length": 250}],
                    )
                    out = io.StringIO()
                    with (
                        mock.patch.object(runner, "expected_files", lambda each, _root: [paths[each["suite"]]]),
                        contextlib.redirect_stdout(out),
                    ):
                        runner.status([job, cot_job], root)
                    self.assertIn(eta, out.getvalue())

            telemetry.update(retry_refusals=True, refused_this_run=1,
                             selected_jobs=[{"suite": each["suite"], "length": 250} for each in (job, cot_job)])
            out = io.StringIO()
            with (
                mock.patch.object(runner, "expected_files", lambda each, _root: [paths[each["suite"]]]),
                contextlib.redirect_stdout(out),
            ):
                runner.status([job], root)
            self.assertIn("ETA: unavailable for a subset", out.getvalue())

    def test_status_matches_only_work_covered_by_the_active_run(self):
        state = {"model": "gpt_5.6_sol", "selected_jobs": [{"suite": "full_regular", "length": 250}]}
        job = {"model": state["model"], "suite": "hard_regular", "length": 250}
        self.assertTrue(runner.covers_job(state, job))
        self.assertFalse(runner.covers_job(state, {**job, "suite": "hard_cot"}))
        self.assertFalse(runner.covers_job(state, {**job, "length": 500}))

    def test_terminal_worker_status_survives_parent_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            options = dict(status_file=Path(directory) / "status.json", event_log_file=None,
                           run_id="test", model="model", provider="proxy")
            parent = RunTelemetry(**options)
            worker = RunTelemetry(**options)
            worker.update("quota_wait_exceeded", error_type="QuotaWaitExceededError")
            state = parent.update("failed", error_type="RuntimeError")
            self.assertEqual(state["state"], "quota_wait_exceeded")
            self.assertEqual(state["error_type"], "QuotaWaitExceededError")

    def test_status_says_why_it_shows_no_eta(self):
        job = {"model": "claude_haiku_4.5", "suite": "hard_regular", "length": 250}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, data = self._stored_result(job, directory, {})
            partial = runner.partial_path(path)

            def shown():
                out = io.StringIO()
                with (
                    mock.patch.object(runner, "expected_files", lambda _job, _root: [path]),
                    contextlib.redirect_stdout(out),
                ):
                    runner.status([job], root)
                return out.getvalue()

            self.assertIn("ETA: nothing left to send", shown())

            # A checkpoint that lacks only open refusals waits for a retry; it is not abandoned.
            path.rename(partial)
            partial.write_text(
                json.dumps({
                    **data,
                    "results": [r for r in data["results"] if r["placement_index"] != 3],
                    "skipped_placements": [
                        {"placement_index": 3, "status_code": 400, "category": "cyber", "route": "subscription"}
                    ],
                }),
                encoding="utf-8",
            )
            text = shown()
            self.assertIn("Checkpoint files: {'refusals only': 1}", text)
            self.assertIn("ETA: nothing left to send", text)

            partial.write_text(json.dumps({**data, "results": data["results"][:-1]}), encoding="utf-8")
            text = shown()
            self.assertIn("Checkpoint files: {'orphaned': 1}", text)
            self.assertIn("ETA: no active run", text)

            status_file, event_file = runner.run_metadata_paths(root, "run-1", job["model"])
            RunTelemetry(
                status_file=status_file, event_log_file=event_file, run_id="run-1",
                model=job["model"], provider="fake", profile="nolima_unbounded",
            ).update(
                state="running", worker_pid=os.getpid(),
                selected_jobs=[{"suite": job["suite"], "length": 250}],
            )
            text = shown()
            self.assertIn("Checkpoint files: {'queued': 1}", text)
            self.assertIn("ETA: unavailable until the runner records a recent completion rate", text)

    def test_plan_states_the_output_limit_each_model_sends(self):
        def shown(models):
            jobs = [{"model": model, "suite": "hard_regular", "length": 250} for model in models]
            out = io.StringIO()
            with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(out):
                runner.print_workload(jobs, Path(directory), 1)
            return [line for line in out.getvalue().splitlines() if line.startswith("Output limit")]

        self.assertEqual(
            shown(["gpt_5.6_sol", "gemini_3.6_flash"]),
            ["Output limit: none, so generated tokens are unbounded"],
        )
        # Anthropic requires a limit in each request, so a Claude model sends its maximum.
        self.assertEqual(
            shown(["claude_haiku_4.5"]),
            ["Output limit: 64,000 tokens for claude_haiku_4.5, its maximum"],
        )
        self.assertEqual(
            shown(["gpt_5.6_sol", "claude_haiku_4.5"]),
            [
                "Output limit: none for gpt_5.6_sol, so its generated tokens are unbounded",
                "Output limit: 64,000 tokens for claude_haiku_4.5, its maximum",
            ],
        )
        self.assertEqual(
            shown(["gpt_5.6_sol", "gpt_5.6_luna", "claude_haiku_4.5"])[0],
            "Output limit: none for gpt_5.6_sol, gpt_5.6_luna, so their generated tokens are unbounded",
        )

    def test_a_checkpoint_promoted_while_it_is_opened_reads_as_canonical(self):
        # A worker can publish the result and remove its checkpoint after the runner has chosen
        # the checkpoint but before it opens it.
        job = {"model": "claude_haiku_4.5", "suite": "hard_regular", "length": 250}
        with tempfile.TemporaryDirectory() as directory:
            path, data = self._stored_result(job, directory, {})
            partial = runner.partial_path(path)
            path.rename(partial)
            read = runner.load_json

            def promote_then_read(candidate):
                if candidate == partial and partial.exists():
                    path.write_text(json.dumps(data), encoding="utf-8")
                    partial.unlink()
                return read(candidate)

            with mock.patch.object(runner, "load_json", side_effect=promote_then_read):
                self.assertEqual(runner.inspect_result(path, job), ("canonical", [], 26, 0))

    def test_a_checkpoint_promoted_between_the_existence_checks_reads_as_canonical(self):
        # The result can appear after the runner found no result and before it looks for the
        # checkpoint, which is gone by then.
        job = {"model": "claude_haiku_4.5", "suite": "hard_regular", "length": 250}
        with tempfile.TemporaryDirectory() as directory:
            path, data = self._stored_result(job, directory, {})
            partial = runner.partial_path(path)
            path.rename(partial)
            checkpoint_path = runner.partial_path

            def promote_then_name(result):
                if partial.exists():
                    path.write_text(json.dumps(data), encoding="utf-8")
                    partial.unlink()
                return checkpoint_path(result)

            with mock.patch.object(runner, "partial_path", side_effect=promote_then_name):
                self.assertEqual(runner.inspect_result(path, job), ("canonical", [], 26, 0))

    def test_a_finished_result_that_mixes_routes_conflicts(self):
        # A checkpoint resumes only on its own route, so no run writes a result that holds
        # answers from both. One merged by hand is refused whichever route is chosen.
        job = {"model": "claude_haiku_4.5", "suite": "hard_regular", "length": 250}
        api_key = {"transport_provenance": {"authentication": "api_key"}}
        with tempfile.TemporaryDirectory() as directory:
            path, data = self._stored_result(job, directory, {}, {"client_cloak_default": "off"})
            through_the_key = [{**result, **api_key} for result in data["results"]]
            for results, expected in (
                (data["results"], "canonical"),
                (through_the_key, "canonical"),
                ([through_the_key[0], *data["results"][1:]], "conflicting"),
            ):
                path.write_text(json.dumps({**data, "results": results}), encoding="utf-8")
                for route in (None, "subscription", "api"):
                    with self.subTest(expected=expected, route=route):
                        kind, issues, _ = runner.classify_result(path, {**job, "route": route})
                        self.assertEqual(kind, expected)
                        self.assertEqual(
                            issues,
                            ["conflicting route: placements mix the api/subscription routes"]
                            if expected == "conflicting"
                            else [],
                        )

    def test_run_checks_each_checkpoint_route_before_sending(self):
        # A checkpoint continues only on the route that started it, so run refuses one from the
        # other route before its first request; a finished result counts on either route.
        model = "claude_haiku_4.5"
        job = {"model": model, "suite": "hard_regular", "length": 250}
        with tempfile.TemporaryDirectory() as directory:
            path, data = self._stored_result(job, directory, {}, {"client_cloak_default": "off"})
            partial = runner.partial_path(path)
            refusal = {"placement_index": 0, "status_code": 400, "category": "cyber", "route": "subscription"}
            checkpoint = {**data, "results": data["results"][1:], "skipped_placements": [refusal]}
            path.rename(partial)
            partial.write_text(json.dumps(checkpoint), encoding="utf-8")
            self.assertEqual(runner.classify_result(path, {**job, "route": "subscription"}), ("partial", [], 25))
            kind, issues, _ = runner.classify_result(path, {**job, "route": "api"})
            self.assertEqual(kind, "conflicting")
            self.assertIn("conflicting route: checkpoint ran through the subscription route; this run uses api", issues)

            # Without a chosen route, as in plan and validate, a checkpoint no route can resume
            # still conflicts.
            api_answer = {**data["results"][1], "transport_provenance": {"authentication": "api_key"}}
            partial.write_text(json.dumps({**checkpoint, "results": [api_answer, *data["results"][2:]]}), encoding="utf-8")
            kind, issues, _ = runner.classify_result(path, job)
            self.assertEqual(kind, "conflicting")
            self.assertIn("conflicting route: placements mix the api/subscription routes", issues)
            partial.write_text(json.dumps(checkpoint), encoding="utf-8")

            selection = ["--models", model, "--suites", job["suite"], "--lengths", "250", "--results-root", directory,
                         "--cliproxy-config", "unused.yaml", "--cloak", "off", "--retry-policy-refusals", "--yes"]
            for route, authentication in (("subscription", "subscription"), ("api", "api_key")):
                state = {"proxy_install": None, "route_attestation": {
                    "sha256": "a" * 64, "cloak_default": "off",
                    "bindings": [{"model_id": model, "authentication": authentication, "request_model": "alias"}],
                }}
                with (
                    self.subTest(route=route),
                    mock.patch.object(doctor_module, "export_cliproxy_client_settings"),
                    mock.patch.object(doctor_module, "doctor", return_value=state),
                    mock.patch.object(runner, "run_jobs") as run_jobs,
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()) as errors,
                ):
                    if route == "subscription":
                        runner.main(["run", *selection, "--route", route])
                        run_jobs.assert_called_once()
                    else:
                        with self.assertRaises(SystemExit):
                            runner.main(["run", *selection, "--route", route])
                        run_jobs.assert_not_called()
                        self.assertIn("this run uses api", errors.getvalue())

            # A finished result is reused on either route.
            partial.unlink()
            path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(runner.classify_result(path, {**job, "route": "api"}), ("canonical", [], 26))

    def test_run_checks_the_files_under_its_writer_lock(self):
        # Another run can leave a checkpoint after a scan and before the lock is taken, so a
        # confirmed run scans the files while it holds the lock it dispatches under.
        model = "claude_haiku_4.5"
        job = {"model": model, "suite": "hard_regular", "length": 250}
        with tempfile.TemporaryDirectory() as directory:
            path, data = self._stored_result(job, directory, {}, {"client_cloak_default": "off"})
            path.unlink()
            refusal = {"placement_index": 0, "status_code": 400, "category": "cyber", "route": "subscription"}
            checkpoint = {**data, "results": data["results"][1:], "skipped_placements": [refusal]}
            hold_writer_locks = runner.hold_writer_locks

            @contextlib.contextmanager
            def previous_writer_saves_then_releases(jobs, results_root):
                runner.partial_path(path).write_text(json.dumps(checkpoint), encoding="utf-8")
                with hold_writer_locks(jobs, results_root) as locks:
                    yield locks

            state = {"proxy_install": None, "route_attestation": {
                "sha256": "a" * 64, "cloak_default": "off",
                "bindings": [{"model_id": model, "authentication": "api_key", "request_model": "alias"}],
            }}
            with (
                mock.patch.object(doctor_module, "export_cliproxy_client_settings"),
                mock.patch.object(doctor_module, "doctor", return_value=state),
                mock.patch.object(runner, "hold_writer_locks", previous_writer_saves_then_releases),
                mock.patch.object(runner, "run_jobs") as run_jobs,
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()) as errors,
                self.assertRaises(SystemExit),
            ):
                runner.main([
                    "run", "--models", model, "--suites", job["suite"], "--lengths", "250",
                    "--results-root", directory, "--cliproxy-config", "unused.yaml", "--route", "api",
                    "--cloak", "off", "--retry-policy-refusals", "--yes",
                ])
            run_jobs.assert_not_called()
            self.assertIn("checkpoint ran through the subscription route; this run uses api", errors.getvalue())

    def test_result_at_another_token_scale_is_a_conflict(self):
        job = {
            "model": "claude_opus_5",
            "suite": "full_regular",
            "length": 250,
        }
        with tempfile.TemporaryDirectory() as directory:
            recorded = {"max_tokens": 192, "token_count_scale_factor": 1.0}
            path, _ = self._stored_result(job, directory, {}, recorded)
            kind, issues, _ = runner.classify_result(path, job)
            self.assertNotEqual(kind, "canonical")
            self.assertIn("conflicting token count scale factor", issues)

    def test_stored_gemini_result_needs_consistent_usage(self):
        job = {
            "model": "gemini_3.6_flash",
            "suite": "hard_cot",
            "length": 250,
        }
        usage = {"answer_tokens": 4, "reasoning_tokens": 3, "completion_tokens": 7}
        with tempfile.TemporaryDirectory() as directory:
            path, data = self._stored_result(job, directory, usage)
            self.assertEqual(runner.classify_result(path, job), ("canonical", [], 26))

            data["results"][5]["completion_tokens"] = 6
            path.write_text(json.dumps(data), encoding="utf-8")
            kind, issues, _ = runner.classify_result(path, job)
            self.assertNotEqual(kind, "canonical")
            self.assertTrue(any("placement 5" in issue for issue in issues), issues)

    def test_non_string_resolved_model_is_rejected(self):
        job = {
            "model": "claude_haiku_4.5",
            "suite": "hard_regular",
            "length": 250,
        }
        config = public_model_config(
            runner.build_model_config(job["model"], job["suite"], Path("status.json"))
        )
        tester = ResumableTester.__new__(ResumableTester)
        tester.document_depth_percent_intervals = 26
        tester.model_config = config
        with tempfile.TemporaryDirectory() as directory:
            path = runner.expected_files(job, Path(directory))[0]
            case, book = path.parent.name, path.stem
            data = {
                **runner.expected_identity(job, case, book, config),
                "eval_name": f"{job['model']}_{case}_{book}",
                "results": [
                    {
                        "placement_index": index,
                        "response": "Yuki",
                        "metric": 1,
                        "finish_reason": "stop",
                        "completion_tokens": 1,
                        "selected_character": "Yuki",
                        "resolved_model": "claude-haiku",
                    }
                    for index in range(26)
                ],
            }
            data["test_hash"] = runner.result_hash(data)
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(runner.classify_result(path, job), ("canonical", [], 26))
            self.assertEqual(
                len(tester._validate_saved_placements(data["results"], require_complete=True)),
                26,
            )

            for malformed in ([], {}, ["model"], {"id": "model"}, 7, False):
                with self.subTest(malformed=malformed):
                    changed = deepcopy(data)
                    for placement in changed["results"]:
                        placement["resolved_model"] = malformed
                    path.write_text(json.dumps(changed), encoding="utf-8")
                    kind, issues, _count = runner.classify_result(path, job)
                    self.assertEqual(kind, "erroneous")
                    self.assertTrue(any("resolved model" in issue for issue in issues))
                    with self.assertRaisesRegex(ValueError, "resolved model"):
                        tester._validate_saved_placements(
                            changed["results"], require_complete=True
                        )

    def test_result_hash_leaves_out_names_answers_clients_and_recorded_limits_only(self):
        payload = {
            "eval_name": "one",
            "model_name": "model",
            "model_config": {
                "model": "alias",
                "client_proxy_release": "v8.0.46",
                "client_proxy_sha256": "a" * 64,
                "max_tokens": 192,
                "thinking_budget": 1000,
                "client_cloak_default": "off",
            },
            "resolved_model": "provider-a",
            "client_version": "1",
            "context_length": 250,
            "results": [],
        }
        original = runner.result_hash(payload)
        payload.update(eval_name="two", resolved_model="provider-b", client_version="2")
        payload.update(results=[{"response": "Yuki"}], conversion={"source_sha256": "b" * 64})
        payload["model_config"].update(
            client_proxy_release="v8.0.47", client_proxy_sha256="c" * 64,
            max_tokens=64000, thinking_budget=63808,
        )
        self.assertEqual(runner.result_hash(payload), original)
        for key, value in (("context_length", 500), ("model_name", "other")):
            with self.subTest(key=key):
                self.assertNotEqual(runner.result_hash({**payload, key: value}), original)
        for key, value in (("client_cloak_default", "on"), ("model", "other")):
            with self.subTest(key=key):
                changed = {**payload, "model_config": {**payload["model_config"], key: value}}
                self.assertNotEqual(runner.result_hash(changed), original)

    def test_unhashable_json_and_boolean_scalars_are_rejected_cleanly(self):
        self.assertFalse(runner.process_is_alive(True))
        self.assertFalse(
            runner.status_is_active(
                {"state": ["running"], "updated_unix": time.time(), "runner_pid": os.getpid()}
            )
        )
        self.assertFalse(
            runner.status_is_active(
                {"state": "running", "updated_unix": True, "runner_pid": os.getpid()}
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            results_root = Path(directory)
            job = {"model": "gpt_5.6_terra", "suite": "full_regular", "length": 250}
            path = runner.expected_files(job, results_root)[0]
            case, book = path.parent.name, path.stem
            data = {
                "eval_name": f"gpt_5.6_terra_{case}_{book}",
                **runner.expected_identity(job, case, book, {}),
                "results": [
                    {"placement_index": i, "response": "Yuki", "selected_character": "Yuki", "metric": 1, "finish_reason": "stop"}
                    for i in range(26)
                ],
            }
            data["test_hash"] = runner.result_hash(data)
            path.parent.mkdir(parents=True)
            for field, bad_value, expected_text in (
                ("finish_reason", [], "invalid finish_reason"),
                ("finish_reason", {"stop": True}, "invalid finish_reason"),
                ("metric", True, "invalid metric"),
            ):
                with self.subTest(field=field, bad_value=bad_value):
                    mutated = deepcopy(data)
                    mutated["results"][0][field] = bad_value
                    path.write_text(json.dumps(mutated), encoding="utf-8")
                    kind, issues, _ = runner.classify_result(path, job)
                    self.assertEqual(kind, "erroneous")
                    self.assertTrue(any(expected_text in issue for issue in issues), issues)
            # Escaped lone surrogates in metadata must classify cleanly without UnicodeEncodeError.
            raw = json.dumps(data)
            surrogate_raw = raw[:-1] + ', "extra_note": "\\ud800"}'
            path.write_text(surrogate_raw, encoding="utf-8")
            kind, issues, _ = runner.classify_result(path, job)
            self.assertEqual(kind, "erroneous")
            self.assertTrue(any("surrogate" in issue for issue in issues), issues)
            # Corrupted status entries with null selected_jobs or non-numeric updated_unix do not crash.
            self.assertEqual(
                runner.checkpoint_states(
                    [job],
                    results_root,
                    [{"model": "gpt_5.6_terra", "selected_jobs": None}],
                    partial_info={path: (1, 0)},
                ),
                {"orphaned": 1},
            )
            status_path, _ = runner.run_metadata_paths(results_root, "bad-status", "gpt_5.6_terra")
            status_path.parent.mkdir(parents=True, exist_ok=True)
            status_path.write_text(
                json.dumps({"model": "gpt_5.6_terra", "state": "failed", "updated_unix": "bad"}),
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                runner.status([job], results_root, run_id="bad-status")

    def test_private_metadata_detects_paths_and_skips_prompt_fields(self):
        samples = [
            {"clean": "value", "nums": [1, 2.5, True, None]},
            {"response": "/home/alice/secret.txt", "needle": "C:\\Users\\bob\\x"},
            {"nested": [{"api_key": "x"}]},
            {"meta": {"path": "/home/alice/file.json"}},
            {"meta": {"mac": "/Users/alice/file.json"}},
            {"meta": {"win": "C:\\Users\\alice\\file.json"}},
            {"meta": {"safe_slash": "a/b/c", "safe_rel": "data/haystack/book.txt"}},
        ]
        for sample, expected in zip(samples, [False, False, True, True, True, True, False], strict=True):
            with self.subTest(sample=sample):
                self.assertEqual(runner._has_private_metadata(sample), expected)

    def test_run_telemetry_survives_missing_user_and_preserves_structured_fields(self):
        from cliproxyapi import run_telemetry

        with (
            mock.patch.object(run_telemetry.getpass, "getuser", side_effect=OSError("no passwd")),
            mock.patch.object(run_telemetry.Path, "home", side_effect=RuntimeError("no home")),
            mock.patch.dict(os.environ, {}, clear=True),
        ):
            self.assertEqual(run_telemetry._private_tokens(), ())

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(
                run_telemetry, "PRIVATE_TOKENS_RE", re.compile(r"sol|run", re.IGNORECASE)
            ),
        ):
            status_file = Path(directory) / "status.json"
            event_file = Path(directory) / "events.jsonl"
            telemetry = RunTelemetry(
                status_file=status_file,
                event_log_file=event_file,
                run_id="run-1",
                model="gpt_5.6_sol",
                provider="cliproxy-openai-responses",
                profile="nolima_unbounded",
            )
            telemetry.update(
                state="running",
                current_suite="full_regular",
                note="user sol ran a job at /home/sol/file",
            )
            saved = json.loads(status_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["model"], "gpt_5.6_sol")
            self.assertEqual(saved["state"], "running")
            self.assertEqual(saved["run_id"], "run-1")
            self.assertNotIn("sol", saved["note"])
            self.assertNotIn("/home/", saved["note"])

    def test_run_failed_event_uses_failure_fields_without_raw_message(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job = {"model": "gpt_5.6_terra", "suite": "full_regular", "length": 250}
            with (
                mock.patch.object(
                    runner, "run_worker", side_effect=RuntimeError("SECRET_PROVIDER_BODY")
                ),
                self.assertRaisesRegex(RuntimeError, "SECRET_PROVIDER_BODY"),
            ):
                runner.run_jobs([job, {**job, "model": "gpt_5.6_sol"}], root, concurrency=1, run_id="fail-test")
            unstarted, _ = runner.run_metadata_paths(root, "fail-test", "gpt_5.6_sol")
            self.assertFalse(unstarted.exists())
            _status, event_log = runner.run_metadata_paths(root, "fail-test", "gpt_5.6_terra")
            events = [json.loads(line) for line in event_log.read_text(encoding="utf-8").splitlines()]
            failed = [event for event in events if event["event"] == "run_failed"][0]
            self.assertEqual(failed["error_type"], "RuntimeError")
            self.assertNotIn("error", failed)
            self.assertNotIn("SECRET_PROVIDER_BODY", event_log.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
