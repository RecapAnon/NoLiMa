# Copyright 2022 Adobe
# All Rights Reserved.

# NOTICE: Adobe permits you to use, modify, and distribute this file in
# accordance with the terms of the Adobe license agreement accompanying
# it.

"""Resumable NoLiMa evaluation through CLIProxy, and the worker that run_benchmark.py launches.

ResumableTester takes every placement from NoLiMa_Tester._placements(), so prompts and
random draws are upstream's. It checkpoints each placement and resumes a partial result.
A placement the provider refuses stays open in the checkpoint and is requested again only
when asked (retry_refusals), so a refusal never becomes a scored answer.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
from pathlib import Path

import yaml
from async_evaluate import NoLiMa_Tester
from run_tests import build_tests

from .benchmark_common import (
    TRANSPORT,
    atomic_write_json,
    checkpoint_route_issue,
    context_label,
    gemini_usage_issue,
    is_binary_metric,
    open_refusals,
    output_cap_issue,
    placement_issues,
    public_model_config,
    remove_stale_temporaries,
    resolved_models_in,
    result_hash,
    resume_config_issue,
)
from .cliproxy_api_connector import CLIProxyConnector, ProviderRefusalError
from .run_telemetry import failure_fields


def relative_haystack_id(path: str) -> str:
    return f"data/haystack/rand_shuffle/{Path(path).name}"


def provider_model_name(resolved: str | None, model_config: dict) -> str | None:
    """Name the provider's model, because a proxy alias can replace it in a response."""
    if resolved == model_config["model"]:
        return model_config.get("provider_route", resolved)
    return resolved


def scaled_placement_length(context_length: int, scale_factor: float) -> int:
    return max(1, int(context_length / scale_factor))


class ResumableTester(NoLiMa_Tester):
    """NoLiMa_Tester that saves each placement as it completes and resumes a partial result."""

    def __init__(
        self,
        model_name: str,
        model_configs_dir: str,
        *args,
        api_connector: CLIProxyConnector | None = None,
        model_config: dict | None = None,
        result_id: str | None = None,
        haystack=None,
        retry_refusals: bool = False,
        **kwargs,
    ) -> None:
        """haystack: a BookHaystack of the same book to reuse, so its encoding is kept.

        retry_refusals: request the placements a provider refused before, instead of
        leaving them open.
        """
        self.retry_refusals = retry_refusals
        self._owns_api_connector = api_connector is None
        if api_connector is None:
            if model_config is None:
                with open(os.path.join(model_configs_dir, model_name + ".json"), encoding="utf-8") as file:
                    model_config = json.load(file)
            api_connector = CLIProxyConnector(**model_config)
        super().__init__(model_name, model_configs_dir, *args, api_connector=api_connector, **kwargs)
        if model_config is not None:
            self.model_config = dict(model_config)
        if haystack is not None:
            self.haystack = haystack

        self.public_model_config = public_model_config(self.model_config)
        self.book_name = Path(self.haystack_path).stem
        self.result_id = result_id or f"{self.test_name}/{self.book_name}.json"
        self.eval_name = (
            f"{model_name}_{self.test_name}_{self.book_name}"
            if self.test_name
            else f"{model_name}_{self.book_name}"
        )
        # Some provider tokenizers systematically count more tokens than the public
        # approximation used for placement. Keep the requested context in
        # provider-token units by shrinking the raw placement; results record the
        # declared length.
        self.declared_context_length = self.context_length
        self.context_length = scaled_placement_length(
            self.context_length,
            self.api_connector.token_count_scale_factor,
        )

    def get_hash(self, test_config: dict) -> str:
        return result_hash(test_config)

    def _validate_placement(self, response: dict, placement_index: int) -> None:
        issues = placement_issues(response, check_metric=False, include_finish_reason=True)
        if issues:
            raise ValueError(f"Placement {placement_index} {issues[0]}")

    def _saved_refusals(self, data: dict) -> dict[int, dict]:
        """Return a checkpoint's open refusals by placement."""
        results = data.get("results") or []
        answered = {
            result.get("placement_index", index)
            for index, result in enumerate(results)
            if isinstance(result, dict)
        }
        try:
            return open_refusals(data, self.document_depth_percent_intervals, answered)
        except ValueError:
            raise RuntimeError("Saved checkpoint has an invalid provider refusal record") from None

    def _validate_saved_result(
        self,
        data: dict,
        expected_hash: str,
        *,
        require_complete: bool,
    ) -> dict[int, dict]:
        # The cloak is part of test_hash; checking it first names the difference.
        config = data.get("model_config")
        saved_cloak = config.get("client_cloak_default") if isinstance(config, dict) else None
        current_cloak = self.model_config.get("client_cloak_default")
        if saved_cloak != current_cloak:
            raise RuntimeError(
                f"Saved result ran with cloak default {saved_cloak}; the proxy's "
                f"default is now {current_cloak}"
            )
        if data.get("test_hash") != expected_hash or self.get_hash(data) != expected_hash:
            raise RuntimeError("Saved result conflicts with the requested semantic identity")
        if require_complete and "skipped_placements" in data:
            raise RuntimeError("Saved result has unresolved provider refusals")
        results = data.get("results")
        if not isinstance(results, list):
            raise RuntimeError("Saved result has no results list")
        saved = self._validate_saved_placements(results, require_complete=require_complete)
        saved_config = config if isinstance(config, dict) else {}
        issue = (
            output_cap_issue(saved_config, self.model_config, results)
            if require_complete
            else resume_config_issue(saved_config, self.model_config)
        )
        if issue:
            raise RuntimeError(f"Saved result conflicts with this run: {issue}")
        # A checkpoint resumes only on this run's route. A finished result counts on either, but
        # never holds answers from both.
        if route_issue := checkpoint_route_issue(
            saved.values(),
            self._saved_refusals(data).values(),
            None if require_complete else self.route,
        ):
            raise RuntimeError(f"Saved result conflicts with this run: {route_issue}")
        return saved

    @property
    def route(self) -> str:
        """Name the route this run sends requests through."""
        return "api" if self.model_config.get("client_authentication") == "api_key" else "subscription"

    def _validate_saved_placements(
        self,
        results: list,
        *,
        require_complete: bool,
    ) -> dict[int, dict]:
        by_index = {}
        gemini = self.model_config.get("api_provider") == "cliproxy-gemini"
        for fallback_index, result in enumerate(results):
            if not isinstance(result, dict):
                raise RuntimeError(f"Saved placement {fallback_index} is not an object")
            index = result.get("placement_index", fallback_index)
            if type(index) is not int or not 0 <= index < self.document_depth_percent_intervals:
                raise RuntimeError(f"Saved result has invalid placement index {index!r}")
            if index in by_index:
                raise RuntimeError(f"Saved result has duplicate placement index {index}")
            if require_complete and index != fallback_index:
                raise RuntimeError("Saved canonical placements are incorrectly ordered")
            self._validate_placement(result, index)
            # The Gemini adapter sums these counts itself, so only a saved file can disagree.
            if gemini and (issue := gemini_usage_issue(result)):
                raise ValueError(f"Saved placement {index} {issue}")
            if not is_binary_metric(result.get("metric")):
                raise RuntimeError(f"Saved placement {index} has invalid metric")
            by_index[index] = result
        resolved_models = resolved_models_in(by_index.values())
        if len(resolved_models) > 1:
            raise RuntimeError(
                f"Saved result has conflicting resolved model identities: {sorted(resolved_models)}"
            )
        if require_complete and set(by_index) != set(range(self.document_depth_percent_intervals)):
            raise RuntimeError("Saved canonical result is incomplete or incorrectly ordered")
        return by_index

    def _base_output(self) -> dict:
        return {
            "eval_name": self.eval_name,
            "test_name": self.test_name,
            "model_name": self.model_name,
            "model_config": self.public_model_config,
            "resolved_model": provider_model_name(self.model_config["model"], self.model_config),
            "client_version": self.api_connector.client_version,
            "retrieval_question": self.retrieval_question,
            "needle": self.needle,
            "gold_answers": self.gold_answers,
            "system_prompt": (
                self.api_connector.SYSTEM_PROMPT
                if self.use_default_system_prompt
                else self.system_prompt
            ),
            "use_default_system_prompt": self.use_default_system_prompt,
            "task_template": self.task_template,
            "haystack_path": relative_haystack_id(self.haystack_path),
            "haystack_hash": self.haystack.get_hash(),
            "context_length": self.declared_context_length,
            "character_set": self.character_set,
            "document_depth_percent_min": self.document_depth_percent_min,
            "document_depth_percent_max": self.document_depth_percent_max,
            "document_depth_percent_intervals": self.document_depth_percent_intervals,
            "shift": self.shift,
            "static_depth": self.static_depth,
            "metric": self.metric,
            "seed": self.seed,
            "results": [],
        }

    @property
    def telemetry(self):
        return self.api_connector.telemetry

    def _telemetry_update(self, state: str | None = None, **fields) -> None:
        if self.telemetry:
            self.telemetry.update(state=state, **fields)

    def _telemetry_event(self, event: str, **fields) -> None:
        if self.telemetry:
            self.telemetry.event(event, **fields)

    def _checkpoint_fields(self, completed, refused=(), *, current_result=None, missing=None) -> dict:
        fields = {
            "current_result": current_result,
            "checkpoint_completed": len(completed),
            "checkpoint_expected": self.document_depth_percent_intervals,
            "missing_placements": self._missing_placements(completed, refused) if missing is None else missing,
        }
        if refused or current_result is not None:
            fields["checkpoint_refused"] = len(refused)
        return fields

    def _missing_placements(self, completed, refused=()) -> list[int]:
        return sorted(set(range(self.document_depth_percent_intervals)) - set(completed) - set(refused))

    def _prepare_placements(self) -> list[dict]:
        return [
            {
                "index": index,
                "output": {
                    "placement_index": index,
                    "depth_percent": float(depth_percent),
                    **api_output,
                },
                "prompt": prompt,
                "depth_percent": depth_percent,
            }
            for index, (depth_percent, api_output, prompt) in enumerate(self._placements())
        ]

    async def _run_missing(
        self,
        base_output: dict,
        placements: list[dict],
        completed: dict[int, dict],
        partial: Path,
        refused: dict[int, dict] | None = None,
        retrying: dict[int, dict] | None = None,
    ) -> dict[int, dict]:
        """Request every placement not yet answered or refused, checkpointing each outcome.

        refused: open refusals by placement, updated in place; their placements are not sent.
        retrying: earlier refusals being requested again; an answer records its refusal.
        """
        refused = {} if refused is None else refused
        retrying = retrying or {}

        async def request(placement: dict):
            try:
                response = await self.api_connector.generate_response(
                    system_prompt=self.system_prompt,
                    user_prompt=placement["prompt"],
                    max_tokens=self.model_config["max_tokens"],
                    temperature=self.model_config["temperature"],
                    top_p=self.model_config["top_p"],
                    add_default_system_prompt=self.use_default_system_prompt,
                )
            except ProviderRefusalError as refusal:
                return placement, None, refusal
            return placement, response, None

        # A SIGINT cancels this task only at its next await, so let one that came while the
        # placements were prepared stop the run before any request is scheduled.
        await asyncio.sleep(0)
        tasks = [
            asyncio.create_task(request(placement))
            for placement in placements
            if placement["index"] not in completed and placement["index"] not in refused
        ]

        def save() -> None:
            checkpoint = dict(base_output)
            checkpoint["results"] = [completed[key] for key in sorted(completed)]
            checkpoint.pop("skipped_placements", None)
            # An earlier refusal stays recorded until its retry is answered or refused again,
            # so an interrupted retry never turns it into an ordinary missing placement.
            still_open = {
                **{key: record for key, record in retrying.items() if key not in completed},
                **refused,
            }
            if still_open:
                checkpoint["skipped_placements"] = [still_open[key] for key in sorted(still_open)]
            resolved = resolved_models_in(checkpoint["results"])
            if len(resolved) == 1:
                checkpoint["resolved_model"] = next(iter(resolved))
            atomic_write_json(partial, checkpoint)

        def progress(event: str, index: int, status_extra: dict | None = None, **fields) -> None:
            """Report a settled placement; status_extra also goes into the run's status."""
            status_fields = {
                **self._checkpoint_fields(completed, refused, current_result=self.result_id),
                "quota_cooldown_until": None,
                "retry_after_seconds": None,
                "status_code": None,
                "error_type": None,
                "failure_stage": None,
            }
            recent_rate = self.api_connector.recent_calls_per_second()
            if recent_rate is not None:
                status_fields["recent_calls_per_second"] = recent_rate
            status_fields.update(status_extra or {})
            self._telemetry_update("running", **status_fields)
            self._telemetry_event(
                event,
                result_id=self.result_id,
                placement_index=index,
                checkpoint_completed=len(completed),
                checkpoint_refused=len(refused),
                checkpoint_expected=self.document_depth_percent_intervals,
                **fields,
                **(status_extra or {}),
            )

        def refuse(placement: dict, refusal: ProviderRefusalError) -> None:
            index = placement["index"]
            refused[index] = {
                "placement_index": index,
                "status_code": refusal.status_code,
                "category": refusal.category,
                "route": self.route,
            }
            save()
            status_extra = {}
            if self.retry_refusals and self.telemetry:
                # A run retrying refusals sends none of the placements refused during it again,
                # whether refused for the first time or once more. Its status counts them, so its
                # ETA leaves them out.
                status_extra["refused_this_run"] = (self.telemetry.state.get("refused_this_run") or 0) + 1
            progress(
                "placement_refused", index, status_extra,
                status_code=refusal.status_code, category=refusal.category,
            )

        def record(placement: dict, response: dict) -> None:
            index = placement["index"]
            self._validate_placement(response, index)
            result = dict(placement["output"])
            result.update(response)
            result["resolved_model"] = provider_model_name(
                response.get("resolved_model"), self.model_config
            )
            if self.route == "api":
                result["transport_provenance"] = {
                    "authentication": "api_key",
                    "requested_model": self.model_config["client_request_model"],
                    "provider_route": self.model_config["provider_route"],
                    "route_attestation_sha256": self.model_config["route_attestation_sha256"],
                }
            gold_answers = (
                [result["selected_character"]]
                if "{CHAR}" in self.needle
                else self.gold_answers
            )
            result["metric"] = self._evaluate_response(
                response["response"], gold_answers=gold_answers
            )
            resolved_models = resolved_models_in(completed.values())
            if result.get("resolved_model"):
                resolved_models.add(result["resolved_model"])
            if len(resolved_models) > 1:
                # Only a reply names the model, so this cannot be known before a request.
                earlier = sorted(resolved_models - {result["resolved_model"]})
                raise RuntimeError(
                    f"Provider returned conflicting resolved model identities: the checkpoint "
                    f"{partial.name} holds answers from {', '.join(earlier)} and the provider now "
                    f"answers as {result['resolved_model']}. Nothing was added to it. Delete the "
                    f"checkpoint to run the whole file under the model now served, or run again "
                    f"once the provider serves the earlier one."
                )
            if index in retrying:
                earlier = retrying[index]
                result["provider_refusal"] = {
                    "status_code": earlier["status_code"],
                    "category": earlier["category"],
                }
            completed[index] = result
            save()
            progress("checkpoint_saved", index)

        def settle(placement: dict, response: dict | None, refusal: ProviderRefusalError | None) -> None:
            if refusal is None:
                record(placement, response)
            else:
                refuse(placement, refusal)

        try:
            for future in asyncio.as_completed(tasks):
                settle(*await future)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            # Replies that returned before the failure are paid for; keep the valid answers
            # and the refusals.
            for task in tasks:
                if task.cancelled() or task.exception() is not None:
                    continue
                placement, response, refusal = task.result()
                if placement["index"] not in completed and placement["index"] not in refused:
                    # An answer that fails validation stays missing; the first failure is raised.
                    with contextlib.suppress(Exception):
                        settle(placement, response, refusal)
            raise
        return completed

    async def evaluate_async(self) -> None:
        outputs = self._base_output()
        if self.distractor is not None:
            outputs["distractor"] = self.distractor
        outputs["test_hash"] = self.get_hash(outputs)
        results_path = Path(self.results_dir) / f"{self.book_name}.json"
        partial = results_path.with_suffix(".partial.json")
        # The runner holds this model's writer lock, so this worker is the only writer of both files.
        remove_stale_temporaries(results_path)
        remove_stale_temporaries(partial)
        self._telemetry_update(
            "running",
            current_result=self.result_id,
            checkpoint_completed=0,
            checkpoint_expected=self.document_depth_percent_intervals,
            missing_placements=list(range(self.document_depth_percent_intervals)),
        )
        self._telemetry_event(
            "result_started",
            result_id=self.result_id,
            checkpoint_expected=self.document_depth_percent_intervals,
        )

        try:
            if results_path.exists():
                with results_path.open(encoding="utf-8") as file:
                    existing = json.load(file)
                self._validate_saved_result(
                    existing,
                    outputs["test_hash"],
                    require_complete=True,
                )
                if partial.exists():
                    # Left by a stop between saving the result and removing its checkpoint.
                    partial.unlink()
                    self._telemetry_event("leftover_partial_removed", result_id=self.result_id)
                    print(f"Removed {partial.name}, a checkpoint of the valid result beside it")
                self._telemetry_event("result_skipped", result_id=self.result_id)
                print(f"Valid matching result already exists at {results_path}; skipping")
                return

            completed = {}
            refused = {}
            retrying = {}
            checkpoint_envelope = outputs
            if partial.exists():
                with partial.open(encoding="utf-8") as file:
                    checkpoint = json.load(file)
                completed = self._validate_saved_result(
                    checkpoint,
                    outputs["test_hash"],
                    require_complete=False,
                )
                if self.retry_refusals:
                    retrying = self._saved_refusals(checkpoint)
                else:
                    refused = self._saved_refusals(checkpoint)
                # Keep writing the saved envelope, so a resume never rewrites the
                # metadata a checkpoint was started with.
                checkpoint_envelope = checkpoint
                missing = self._missing_placements(completed, refused)
                self._telemetry_update(
                    "running",
                    **self._checkpoint_fields(completed, refused, current_result=self.result_id, missing=missing),
                )
                self._telemetry_event(
                    "checkpoint_loaded",
                    result_id=self.result_id,
                    checkpoint_completed=len(completed),
                    checkpoint_refused=len(refused),
                    checkpoint_expected=self.document_depth_percent_intervals,
                    missing_placements=missing,
                )
                print(
                    f"Resuming {results_path.name}: "
                    f"{len(completed)}/{self.document_depth_percent_intervals} placements complete"
                    + (f", {len(refused)} refused by the provider and left open" if refused else "")
                    + (f", retrying {len(retrying)} refused by the provider" if retrying else "")
                )

            if self._missing_placements(completed, refused) or self.log_placements:
                placements = self._prepare_placements()
                completed = await self._run_missing(
                    checkpoint_envelope, placements, completed, partial, refused, retrying
                )
            else:
                # Let a SIGINT arriving during load stop before promoting or moving on.
                await asyncio.sleep(0)
            expected = set(range(self.document_depth_percent_intervals))
            if set(completed) != expected:
                if refused and set(completed) | set(refused) == expected:
                    # Only refused placements are left: keep them open in the checkpoint
                    # and go on, instead of failing the run or scoring them.
                    self._telemetry_update("running", **self._checkpoint_fields(completed, refused, missing=[]))
                    self._telemetry_event(
                        "result_left_open",
                        result_id=self.result_id,
                        checkpoint_completed=len(completed),
                        checkpoint_refused=len(refused),
                        checkpoint_expected=self.document_depth_percent_intervals,
                    )
                    print(
                        f"Left {partial.name} incomplete: "
                        f"{len(completed)}/{self.document_depth_percent_intervals} answered, "
                        f"{len(refused)} refused by the provider"
                    )
                    return
                raise RuntimeError(
                    f"Refusing to promote incomplete result: "
                    f"{len(completed)}/{self.document_depth_percent_intervals}"
                )
            checkpoint_envelope.pop("skipped_placements", None)
            checkpoint_envelope["results"] = [
                completed[index] for index in range(self.document_depth_percent_intervals)
            ]
            resolved = resolved_models_in(checkpoint_envelope["results"])
            if len(resolved) == 1:
                checkpoint_envelope["resolved_model"] = next(iter(resolved))
            self._validate_saved_result(checkpoint_envelope, outputs["test_hash"], require_complete=True)
            atomic_write_json(results_path, checkpoint_envelope)
            partial.unlink(missing_ok=True)
            self._telemetry_update("running", **self._checkpoint_fields(completed, missing=[]))
            self._telemetry_event(
                "checkpoint_promoted",
                result_id=self.result_id,
                checkpoint_completed=self.document_depth_percent_intervals,
                checkpoint_expected=self.document_depth_percent_intervals,
            )
            print(f"Results saved at {results_path}")
        except BaseException as error:
            self._telemetry_update(
                "failed",
                current_result=self.result_id,
                error_type=type(error).__name__,
            )
            self._telemetry_event("result_failed", result_id=self.result_id, **failure_fields(error))
            raise

    def evaluate(self) -> None:
        """Compatibility wrapper for callers that own a single connector."""
        if not self._owns_api_connector:
            raise RuntimeError(
                "A shared APIConnector requires awaiting evaluate_async() "
                "inside its owning event loop"
            )

        async def run_owned() -> None:
            try:
                await self.evaluate_async()
            finally:
                await self.api_connector.aclose()

        asyncio.run(run_owned())


def parse_args():
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, help="Path to config file")
    pre_args, remaining_argv = pre_parser.parse_known_args()

    parser = argparse.ArgumentParser(description="NoLiMa Multi-setup Tester")
    parser.add_argument("--config", type=str, help="Path to config file")
    parser.add_argument("--model_name", type=str, help="Name of the model to test")
    parser.add_argument("--model_configs_dir", type=str, help="Directory containing model configurations")
    parser.add_argument("--needle_set_path", type=str, help="Path to a file containing the needle tests configuration")
    parser.add_argument("--haystack_dir", type=str, help="Directory containing the haystack files")
    parser.add_argument("--task_template", type=str, help="Task template for evaluation")
    parser.add_argument(
        "--use_default_system_prompt",
        action=argparse.BooleanOptionalAction,
        help="Use default system prompt",
    )
    parser.add_argument("--parent_results_dir", type=str, help="Parent directory to save results")
    parser.add_argument("--context_length", type=int, help="Context length for the needle placement")
    parser.add_argument("--document_depth_percent_min", type=float, default=0, help="Minimum document depth percentage")
    parser.add_argument("--document_depth_percent_max", type=float, default=100, help="Maximum document depth percentage")
    parser.add_argument("--document_depth_percent_intervals", type=int, default=35, help="Number of intervals between min and max depth")
    parser.add_argument("--shift", type=int, default=0, help="Shift applied to the beginning of the haystack")
    parser.add_argument("--static_depth", type=float, default=-1, help="Static depth for needle placement")
    parser.add_argument("--metric", type=str, default="EM", help="Evaluation metric")
    parser.add_argument("--log_placements_dir", type=str, default="", help="Directory to save needle placements for debugging")
    parser.add_argument("--base_seed", type=int, default=42, help="Base seed for random character selection")
    parser.add_argument("--suite", type=str, default="unknown", help="Benchmark suite name")
    parser.add_argument("--prompt_mode", type=str, default="regular", help="Prompt mode (regular or cot)")
    parser.add_argument(
        "--retry_refusals",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Request placements a provider refused before, instead of leaving them open",
    )

    if pre_args.config:
        with open(pre_args.config, encoding="utf-8") as file:
            config_data = yaml.safe_load(file) or {}
            parser.set_defaults(**config_data)
    return parser.parse_args(remaining_argv)


async def run_all(args, tests: list[dict], haystacks: list[str]) -> None:
    model_config_path = Path(args.model_configs_dir) / f"{args.model_name}.json"
    with model_config_path.open(encoding="utf-8") as file:
        model_config = json.load(file)

    connector = CLIProxyConnector(**model_config)
    telemetry = connector.telemetry
    try:
        if telemetry:
            telemetry.update(
                state="running",
                worker_pid=os.getpid(),
                current_suite=args.suite,
                current_length=args.context_length,
                current_result=None,
                checkpoint_completed=0,
                checkpoint_expected=args.document_depth_percent_intervals,
                missing_placements=[],
                error_type=None,
                failure_stage=None,
            )
            telemetry.event(
                "job_started",
                worker_pid=os.getpid(),
                suite=args.suite,
                context_length=args.context_length,
            )
        for haystack_no, haystack in enumerate(haystacks):
            haystack_path = os.path.join(args.haystack_dir, haystack)
            haystack_name = Path(haystack).stem
            # Every test of this book reuses the first tester's haystack, which
            # tokenizes the book once.
            book = None
            for test in tests:
                result_id = (
                    f"{TRANSPORT}/{args.prompt_mode}/{args.model_name}/"
                    f"{context_label(args.context_length)}/"
                    f"{test['test_name']}/{haystack_name}.json"
                )
                tester = ResumableTester(
                    model_name=args.model_name,
                    model_configs_dir=args.model_configs_dir,
                    needle=test["needle"],
                    haystack_path=haystack_path,
                    results_dir=os.path.join(args.parent_results_dir, test["test_name"]),
                    retrieval_question=test["retrieval_question"],
                    gold_answers=json.dumps(test["gold_answers"]) if test["gold_answers"] != "" else "",
                    character_set=json.dumps(test["character_set"]) if test["character_set"] != "" else "",
                    system_prompt=test["system_prompt"],
                    use_default_system_prompt=args.use_default_system_prompt,
                    task_template=test["task_template"],
                    context_length=args.context_length,
                    document_depth_percent_min=args.document_depth_percent_min,
                    document_depth_percent_max=args.document_depth_percent_max,
                    document_depth_percent_intervals=args.document_depth_percent_intervals,
                    shift=args.shift,
                    static_depth=args.static_depth,
                    metric=args.metric,
                    log_placements_dir=args.log_placements_dir,
                    test_name=test["test_name"],
                    seed=test["seed"] + haystack_no,
                    distractor=test["distractor"],
                    api_connector=connector,
                    model_config=model_config,
                    result_id=result_id,
                    haystack=book,
                    retry_refusals=args.retry_refusals,
                )
                book = tester.haystack
                await tester.evaluate_async()
    except BaseException as error:
        try:
            if telemetry:
                telemetry.update(
                    state="failed",
                    worker_pid=os.getpid(),
                    error_type=type(error).__name__,
                )
                telemetry.event(
                    "job_failed",
                    worker_pid=os.getpid(),
                    suite=args.suite,
                    context_length=args.context_length,
                    **failure_fields(error),
                )
        except BaseException as telemetry_error:
            error.add_note(
                f"Telemetry failure also occurred: {type(telemetry_error).__name__}"
            )
        try:
            await connector.aclose()
        except BaseException as close_error:
            error.add_note(
                f"Connector cleanup also failed: {type(close_error).__name__}"
            )
        raise
    else:
        await connector.aclose()
        if telemetry:
            telemetry.update(
                state="job_finished",
                worker_pid=os.getpid(),
                current_result=None,
                missing_placements=[],
                error_type=None,
                failure_stage=None,
            )
            telemetry.event(
                "job_finished",
                worker_pid=os.getpid(),
                suite=args.suite,
                context_length=args.context_length,
            )


def main() -> None:
    args = parse_args()
    tests = build_tests(args)
    haystacks = sorted(
        path.name
        for path in Path(args.haystack_dir).iterdir()
        if path.is_file() and not path.name.startswith(".")
    )
    asyncio.run(run_all(args, tests, haystacks))


if __name__ == "__main__":
    main()
