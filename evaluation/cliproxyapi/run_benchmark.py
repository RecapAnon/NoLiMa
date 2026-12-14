"""Plan, run, validate, and summarize NoLiMa benchmark results."""

from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import datetime as dt
import fcntl
import functools
import hashlib
import json
import os
import re
import select
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Iterable
from pathlib import Path

from .benchmark_common import (
    EFFECTIVE_LENGTH_RATIO,
    INVALID_KINDS,
    PROFILE,
    RESULT_HASH_EXCLUDED_CONFIG_KEYS,
    RESULT_HASH_EXCLUDED_KEYS,
    ROUTES,
    TRANSPORT,
    atomic_write_json,
    calculate_base_score,
    calculate_effective_length,
    checkpoint_matches,
    checkpoint_route_issue,
    open_regular,
    read_regular,
    context_label,
    context_token,
    fits_context_window,
    is_secret_key,
    open_refusals,
    output_cap_issue,
    metric_issue,
    placement_issues,
    public_model_config,
    result_hash,
    resume_config_issue,
)
from .run_telemetry import RunTelemetry, failure_fields

PACKAGE_DIR = Path(__file__).resolve().parent
EVALUATION_DIR = PACKAGE_DIR.parent
REPO_DIR = EVALUATION_DIR.parent
REGISTRY_PATH = PACKAGE_DIR / "benchmark_models.json"
DEFAULT_DATA_DIR = (REPO_DIR / "data").resolve()


def _default_results_root() -> Path:
    if env_root := os.environ.get("NOLIMA_RESULTS_ROOT"):
        return Path(env_root)
    try:
        return Path.home() / "evaluation_results" / "nolima"
    except (OSError, RuntimeError):
        return REPO_DIR / "evaluation_results" / "nolima"


DEFAULT_RESULTS_ROOT = _default_results_root()
RUN_METADATA_DIR = ".nolima-runs"
RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant"
# run_tests.py's DEFAULT_TASK_TEMPLATE and --base_seed default, which the worker uses.
DEFAULT_TASK_TEMPLATE = (
    "You will answer a question based on the following book snippet:\n\n{haystack}\n\n"
    "Use the information provided in the book snippet to answer the question. Your answer "
    "should be short and based on either explicitly stated facts or strong, logical "
    "inferences.\n\nQuestion: {question}\n\n Return only the final answer with no "
    "additional explanation or reasoning."
)
BASE_SEED = 42
BASE_LENGTHS = (250, 500, 1000)
STANDARD_FULL_LENGTHS = (250, 500, 1000, 2000, 4000, 8000, 16000, 32000)
STANDARD_HARD_LENGTHS = (250, 500, 1000, 4000, 8000, 16000, 32000)
FULL_LENGTHS = (*STANDARD_FULL_LENGTHS, 64000, 128000, 256000)
HARD_LENGTHS = (*STANDARD_HARD_LENGTHS, 64000, 128000, 256000)
REQUEST_TIMEOUT_SECONDS = 1800
STANDARD_PLACEMENTS = 26
LONG_PLACEMENTS = 11
# A home directory on Linux, macOS or Windows. Other absolute paths cannot be told from text.
ABSOLUTE_HOME_RE = re.compile(r"/(?:home|Users)/[^/\s\"']|[A-Za-z]:[\\/]Users[\\/]")

SUITES = {
    "full_regular": {
        "prompt_mode": "regular",
        "needle_file": "needle_set.json",
        "metric": "contains",
        "is_hard": False,
        "cases": 58,
    },
    "hard_regular": {
        "prompt_mode": "regular",
        "needle_file": "needle_set_hard.json",
        "metric": "contains",
        "is_hard": True,
        "cases": 10,
    },
    "hard_cot": {
        "prompt_mode": "cot",
        "needle_file": "needle_set_hard_cot.generated.json",
        "metric": "lastline_contains",
        "is_hard": True,
        "cases": 10,
    },
}


def load_json(path: Path):
    return json.loads(read_regular(path))


def load_input(path: Path):
    # Shared corpus files and registry inputs can be symlinks. Run outputs cannot.
    return load_json(path.resolve())


def require_keys(entry, keys: Iterable[str], label: str) -> None:
    """Refuse a registry entry by name, so a missing key is not a bare KeyError mid-run."""
    if not isinstance(entry, dict):
        raise RuntimeError(f"{label} must be a mapping")
    missing = [key for key in keys if key not in entry]
    if missing:
        raise RuntimeError(f"{label} lacks {', '.join(missing)}")


def load_registry(path: Path = REGISTRY_PATH) -> tuple[dict, dict[str, dict]]:
    raw = load_input(path)
    require_keys(
        raw,
        ("cliproxy_version_policy", "transport_templates", "control_profiles", "model_families", "transport_bindings"),
        "Registry",
    )
    require_keys(raw["cliproxy_version_policy"], ("minimum", "last_tested"), "Registry cliproxy_version_policy")
    require_keys(raw["transport_bindings"], (TRANSPORT,), "Registry transport_bindings")
    families, transport_templates, controls = raw["model_families"], raw["transport_templates"], raw["control_profiles"]
    models: dict[str, dict] = {}
    owners: dict[tuple[str, str], str] = {}

    for model_id, binding in raw["transport_bindings"][TRANSPORT].items():
        require_keys(binding, ("binding_id", "client_alias", "provider_route"), f"Registry binding {model_id}")
        for key in ("binding_id", "client_alias"):
            if owners.setdefault((key, binding[key]), model_id) != model_id:
                raise RuntimeError(f"Registry {key} {binding[key]} is used by more than one binding")
        family = families.get(model_id)
        if family is None:
            raise RuntimeError(f"{TRANSPORT}/{model_id} references unknown model family")
        template_name = binding.get("transport_template")
        template = transport_templates.get(template_name)
        if template is None:
            raise RuntimeError(f"{TRANSPORT}/{model_id} references unknown transport template {template_name!r}")
        control_name = binding.get("control_profile")
        control = controls.get(control_name)
        if control is None:
            raise RuntimeError(f"{TRANSPORT}/{model_id} references unknown control profile {control_name!r}")
        family_keys = [
            "context_window", "display_name", "tokenizer_type", "tokenizer_model", "token_count_scale_factor",
        ]
        if isinstance(control, dict) and any(
            isinstance(mode, dict) and mode.get("thinking_mode") == "manual" for mode in control.values()
        ):
            # A manual thinking budget is taken from the model's output maximum.
            family_keys.append("max_output_tokens")
        require_keys(family, family_keys, f"Registry model family {model_id}")
        require_keys(template, ("api_provider", "provider_channel"), f"Registry transport template {template_name}")
        merged = {
            **copy.deepcopy(template),
            **copy.deepcopy(family),
            **{
                key: copy.deepcopy(value)
                for key, value in binding.items()
                if key not in {"transport_template", "control_profile", "client_alias"}
            },
            "id": model_id,
            "canonical_id": model_id,
            "model": binding["client_alias"],
            "requested_model": binding["client_alias"],
            "upstream_model": binding["provider_route"],
            "provider_route": binding["provider_route"],
            "reasoning_policy": copy.deepcopy(control),
            "control_profile": control_name,
        }
        models[model_id] = merged

    return raw, models


REGISTRY, MODEL_VARIANTS = load_registry()


def data_dir() -> Path:
    # Absolute, because the worker runs in evaluation/ rather than the caller's directory.
    raw = os.environ.get("NOLIMA_DATA_DIR")
    return DEFAULT_DATA_DIR if raw is None else Path(raw).expanduser().absolute()


def official_needle_path(filename: str) -> Path:
    return data_dir() / "needlesets" / filename


def safe_result_component(value: object, label: str) -> str:
    component = str(value)
    if (
        not component
        or component in {".", ".."}
        or "/" in component
        or "\\" in component
        or "\x00" in component
    ):
        raise RuntimeError(f"Unsafe {label} in benchmark suite: {component!r}")
    return component


def expanded_case_names(needle_set: list[dict]) -> list[str]:
    return [
        (
            f"{safe_result_component(entry['id'], 'experiment id')}_"
            f"{safe_result_component(test_id, 'test id')}_"
            f"{safe_result_component(question_type, 'question type')}"
        )
        for entry in needle_set
        for question_type in entry["questions"]
        for test_id in entry["tests"]
    ]


def _suite_sigs(name: str) -> tuple[tuple[Path, int, int], ...]:
    paths = (
        (official_needle_path("needle_set_hard.json"), official_needle_path("needle_set_w_CoT.json"))
        if name == "hard_cot"
        else (official_needle_path(SUITES[name]["needle_file"]),)
    )
    return tuple(_file_sig(path) for path in paths)


@functools.cache
def _cached_case_fields(suite: str, sigs: tuple[tuple[Path, int, int], ...]) -> dict[str, dict]:
    fields = {}
    for entry in _cached_suite_dataset(suite, sigs):
        for question_type, question in entry["questions"].items():
            for test_id, test in entry["tests"].items():
                needle, full_question, distractor = entry["needle"], question, None
                for number, argument in enumerate(test["input_args"], 1):
                    placeholder = "{" + str(number) + "}"
                    if placeholder in question:
                        full_question = question.replace(placeholder, argument)
                    needle = needle.replace(placeholder, argument)
                    distractors = entry.get("distractors", {})
                    if distractors and placeholder in distractors[question_type]:
                        distractor = distractors[question_type].replace(placeholder, argument)
                fields[f"{entry['id']}_{test_id}_{question_type}"] = {
                    "needle": needle,
                    "retrieval_question": full_question,
                    "gold_answers": test.get("gold_answers", ""),
                    "character_set": entry.get("character_set", ""),
                    "task_template": entry.get("task_template", DEFAULT_TASK_TEMPLATE),
                    "seed": BASE_SEED + int(entry["id"][:4]),
                    "distractor": distractor,
                }
    return fields


def expected_case_fields(suite: str) -> dict[str, dict]:
    """Return each case's recorded fields as run_tests.build_tests expands them.

    The worker builds its tests with build_tests; importing it here would load every
    provider SDK, so a test keeps this copy equal to it.
    """
    return _cached_case_fields(suite, _suite_sigs(suite))


@functools.cache
def _cached_suite_templates(suite: str, sigs: tuple[tuple[Path, int, int], ...]) -> frozenset[str]:
    return frozenset(
        entry.get("task_template", DEFAULT_TASK_TEMPLATE)
        for entry in _cached_suite_dataset(suite, sigs)
    )


def suite_templates(suite: str) -> frozenset[str]:
    return _cached_suite_templates(suite, _suite_sigs(suite))


def build_hard_cot() -> list[dict]:
    hard = load_input(official_needle_path("needle_set_hard.json"))
    cot_by_id = {
        entry["id"]: entry
        for entry in load_input(official_needle_path("needle_set_w_CoT.json"))
    }
    generated = []
    for entry in hard:
        cot_entry = cot_by_id.get(entry["id"])
        if cot_entry is None or cot_entry["needle"] != entry["needle"]:
            raise RuntimeError(f"Hard/CoT needle mismatch for {entry['id']}")
        for field in ("questions", "tests"):
            for key, value in entry[field].items():
                if cot_entry[field].get(key) != value:
                    raise RuntimeError(f"Hard/CoT {field} mismatch for {entry['id']}:{key}")
        derived = copy.deepcopy(entry)
        derived["system_prompt"] = cot_entry.get("system_prompt", "")
        derived["task_template"] = cot_entry["task_template"]
        generated.append(derived)
    expected = SUITES["hard_cot"]["cases"]
    if len(expanded_case_names(generated)) != expected:
        raise RuntimeError(f"Derived Hard CoT suite must contain exactly {expected} cases")
    return generated


def _file_sig(path: Path) -> tuple[Path, int, int]:
    st = path.stat()
    return path, st.st_mtime_ns, st.st_size


@functools.cache
def _cached_suite_dataset(
    name: str, sigs: tuple[tuple[Path, int, int], ...]
) -> tuple[dict, ...]:
    return tuple(build_hard_cot() if name == "hard_cot" else load_input(sigs[0][0]))


def suite_dataset(name: str) -> list[dict]:
    return list(_cached_suite_dataset(name, _suite_sigs(name)))


@functools.cache
def _cached_haystack_files(root: Path, mtime_ns: int) -> tuple[Path, ...]:
    books = tuple(
        sorted(path for path in root.iterdir() if path.is_file() and not path.name.startswith("."))
    )
    if len(books) != 5:
        raise RuntimeError(f"Expected 5 shuffled haystacks, found {len(books)}")
    return books


def haystack_files() -> list[Path]:
    root = data_dir() / "haystack" / "rand_shuffle"
    if not root.is_dir():
        raise RuntimeError(f"Missing haystack directory: {root}")
    return list(_cached_haystack_files(root, root.stat().st_mtime_ns))


@functools.cache
def _haystack_hash(path: Path) -> str:
    # The same text-mode read and hash as BookHaystack.get_hash.
    return hashlib.sha256(path.read_text().encode()).hexdigest()


def expected_haystack_hash(book: str) -> str | None:
    """Return the content hash of the corpus book with this stem, or None if there is none."""
    path = next((item for item in haystack_files() if item.stem == book), None)
    return _haystack_hash(path) if path is not None else None


LENGTH_TOKENS = {context_token(length): length for length in FULL_LENGTHS}


def normalize_length(value: str) -> int | None:
    return LENGTH_TOKENS.get(value.strip().lower())


def placements_for_length(length: int) -> int:
    return LONG_PLACEMENTS if length >= 64000 else STANDARD_PLACEMENTS


def suite_lengths(suite: str) -> tuple[int, ...]:
    return HARD_LENGTHS if SUITES[suite]["is_hard"] else FULL_LENGTHS


def _raw_reasoning_policy(model: dict, suite: str) -> dict:
    prompt_mode = SUITES[suite]["prompt_mode"]
    policies = model["reasoning_policy"]
    if prompt_mode not in policies:
        raise RuntimeError(
            f"{model['id']} has no reasoning policy for prompt mode {prompt_mode!r}"
        )
    policy = policies[prompt_mode]
    required = {
        "reasoning_state",
        "reasoning_class",
        "reasoning_control",
        "reasoning_disable_supported",
        "effort_label",
    }
    missing = sorted(required - set(policy))
    if missing:
        raise RuntimeError(
            f"{model['id']} {prompt_mode} reasoning policy is missing: "
            f"{', '.join(missing)}"
        )
    return policy


def requires_reasoning(model_id: str) -> bool:
    """Return whether a model has no setting that turns reasoning off."""
    policy = _raw_reasoning_policy(MODEL_VARIANTS[model_id], "full_regular")
    return policy["reasoning_disable_supported"] is False


def suite_reasoning_config(model: dict, suite: str) -> dict:
    policy = _raw_reasoning_policy(model, suite)
    config = {"reasoning_class": policy["reasoning_class"]}
    for key in (
        "effort",
        "thinking_level",
        "thinking_mode",
        "sampling_controls",
    ):
        if policy.get(key) is not None:
            config[key] = policy[key]
    if policy.get("thinking_mode") == "manual":
        reserve = int(policy.get("thinking_budget_reserve", 0))
        cap = model["max_output_tokens"]
        budget = cap - reserve
        if reserve < 1 or budget < 1024 or budget >= cap:
            raise RuntimeError(
                f"{model['id']} manual thinking policy must reserve answer tokens "
                f"and leave a thinking budget in [1024, max_tokens)"
            )
        config["thinking_budget"] = budget
    return config


def generate_run_id() -> str:
    timestamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{os.getpid()}-{uuid.uuid4().hex[:8]}"


def validate_run_id(run_id: str) -> str:
    if not RUN_ID_RE.fullmatch(run_id) or run_id in {".", ".."}:
        raise ValueError(f"Invalid run id: {run_id!r}")
    return run_id


def run_metadata_paths(results_root: Path, run_id: str, model: str) -> tuple[Path, Path]:
    validate_run_id(run_id)
    safe_result_component(model, "model id")
    root = results_root / PROFILE / RUN_METADATA_DIR / run_id
    return root / f"{model}.status.json", root / f"{model}.events.jsonl"


def model_results_dir(results_root: Path, prompt_mode: str, model: str, length: int) -> Path:
    if model not in MODEL_VARIANTS:
        raise RuntimeError(f"Unknown model identity for result path: {model!r}")
    return results_root / PROFILE / TRANSPORT / prompt_mode / model / context_label(length)


def result_path(
    results_root: Path,
    prompt_mode: str,
    model: str,
    length: int,
    case: str,
    book: Path,
) -> Path:
    return model_results_dir(results_root, prompt_mode, model, length) / case / f"{book.stem}.json"


def partial_path(path: Path) -> Path:
    return path.with_suffix(".partial.json")


def resolve_selection(args) -> tuple[list[str], list[str], dict[str, tuple[int, ...]]]:
    errors = []
    models = (
        [
            name for name, spec in MODEL_VARIANTS.items()
            if not spec.get("retired") and spec.get("default_selectable", True)
        ]
        if args.models == ["all"]
        else list(dict.fromkeys(args.models))
    )
    suites = list(SUITES) if args.suites == ["all"] else list(dict.fromkeys(args.suites))
    invalid_models = [name for name in models if name not in MODEL_VARIANTS]
    invalid_suites = [name for name in suites if name not in SUITES]
    if invalid_models:
        errors.append(f"unknown model variant(s): {', '.join(invalid_models)}")
    if invalid_suites:
        errors.append(f"unknown suite(s): {', '.join(invalid_suites)}")

    lengths_by_suite = {}
    # Lengths named one by one; a keyword's lengths are trimmed to each model instead.
    named = set()
    for suite in (name for name in suites if name in SUITES):
        supported = suite_lengths(suite)
        selected = set()
        for value in args.lengths:
            token = value.lower()
            if token == "base":
                selected.update(BASE_LENGTHS)
            elif token == "standard_chart":
                selected.update(length for length in supported if length <= 32000)
            elif token == "chart":
                selected.update(supported)
            else:
                length = normalize_length(token)
                if length is None:
                    errors.append(f"unknown context length: {value}")
                elif length not in supported:
                    errors.append(f"{suite} does not support {context_token(length)}")
                else:
                    selected.add(length)
                    named.add(length)
        lengths_by_suite[suite] = tuple(sorted(selected))

    for model_name in (name for name in models if name in MODEL_VARIANTS):
        model = MODEL_VARIANTS[model_name]
        errors.extend(
            f"{model_name} context window {model['context_window']:,} cannot fit "
            f"{context_token(length)} input + {model.get('max_output_tokens', 0):,} output tokens"
            for length in sorted(named)
            if not fits_context_window(model, length)
        )
    if errors:
        raise ValueError("; ".join(dict.fromkeys(errors)))
    return models, suites, lengths_by_suite


def fitting_lengths(model: str, lengths: Iterable[int]) -> tuple[int, ...]:
    """Keep the lengths a model's context window holds, as a keyword selection is trimmed."""
    spec = MODEL_VARIANTS[model]
    return tuple(length for length in lengths if fits_context_window(spec, length))


def make_job(model: str, suite: str, length: int, cloak: str | None = None) -> dict:
    """Return one job; a Claude job carries the cloak its results must record, if known."""
    job = {"model": model, "suite": suite, "length": length}
    if cloak is not None and MODEL_VARIANTS[model]["api_provider"] == "cliproxy-anthropic":
        job["cloak"] = cloak
    return job


def build_jobs(
    models: list[str],
    suites: list[str],
    lengths_by_suite: dict[str, tuple[int, ...]],
    cloak: str | None = None,
    *,
    dedupe_hard: bool = True,
) -> list[dict]:
    """List the selected (model, suite, length) jobs; Claude jobs carry the cloak, if known."""
    jobs = []
    full_selected = dedupe_hard and "full_regular" in suites
    for model in models:
        for suite in suites:
            # The Hard regular cases are an exact subset of full_regular and use the
            # same prompt, score, paths, seeds, and placements.
            if suite == "hard_regular" and full_selected:
                continue
            for length in fitting_lengths(model, lengths_by_suite[suite]):
                jobs.append(make_job(model, suite, length, cloak))
    return jobs


def expected_files(job: dict, results_root: Path) -> list[Path]:
    base = model_results_dir(
        results_root, SUITES[job["suite"]]["prompt_mode"], job["model"], job["length"]
    )
    books = [f"{book.stem}.json" for book in haystack_files()]
    return [
        base / case / filename
        for case in expanded_case_names(suite_dataset(job["suite"]))
        for filename in books
    ]


def expected_request_count(job: dict) -> int:
    return (
        len(expanded_case_names(suite_dataset(job["suite"])))
        * len(haystack_files())
        * placements_for_length(job["length"])
    )


_PRIVATE_METADATA_SKIP_KEYS = frozenset(
    {"response", "needle", "retrieval_question", "task_template"}
)


_SCALAR_TYPES = frozenset({int, float, bool, type(None)})


@functools.cache
def _private_key_kind(key: str) -> int:
    """Return 2 for secret keys, 1 for skipped prompt/response keys, 0 otherwise."""
    if is_secret_key(key):
        return 2
    return 1 if key.lower() in _PRIVATE_METADATA_SKIP_KEYS else 0


def _has_private_metadata(value) -> bool:
    """Check for secret keys and private paths outside answer and prompt fields."""
    stack = [value]
    while stack:
        current = stack.pop()
        t_cur = type(current)
        if t_cur is dict or isinstance(current, dict):
            for key, child in current.items():
                kind = _private_key_kind(key)
                if kind == 2:
                    return True
                if kind == 1 or type(child) in _SCALAR_TYPES:
                    continue
                if type(child) is str:
                    if ("/" in child or "\\" in child) and ABSOLUTE_HOME_RE.search(child):
                        return True
                else:
                    stack.append(child)
        elif t_cur is list or isinstance(current, list):
            stack.extend(child for child in current if type(child) not in _SCALAR_TYPES)
        elif (
            (t_cur is str or isinstance(current, str))
            and ("/" in current or "\\" in current)
            and ABSOLUTE_HOME_RE.search(current)
        ):
            return True
    return False


_UNSET = object()


def _location_issues(data: dict, path: Path, book_hash: object = _UNSET) -> list[str]:
    """Check that a result names the case directory and haystack file it is stored as."""
    case = path.parent.name
    book = path.stem.removesuffix(".partial")
    issues = []
    if data.get("test_name") != case:
        issues.append(f"conflicting case identity: {data.get('test_name')!r} stored under {case!r}")
    haystack = data.get("haystack_path")
    if not isinstance(haystack, str) or Path(haystack).stem != book:
        issues.append(f"conflicting haystack identity: {haystack!r} stored as {book!r}")
    else:
        expected_hash = expected_haystack_hash(book) if book_hash is _UNSET else book_hash
        if data.get("haystack_hash") != expected_hash:
            issues.append(f"conflicting haystack identity: content hash is not that of {book!r}")
    eval_name = data.get("eval_name")
    if not isinstance(eval_name, str) or not eval_name.endswith(f"_{case}_{book}"):
        issues.append(f"conflicting eval name: {eval_name!r} stored as {case}/{book}")
    return issues


def expected_public_config(job: dict, saved_config: dict) -> dict:
    """Return the model settings a result of this job records.

    A Claude job's cloak comes from job["cloak"]; without one, as in plan, the saved
    cloak is taken as given.
    """
    config = public_model_config(build_model_config(job["model"], job["suite"], Path("status.json")))
    if MODEL_VARIANTS[job["model"]]["api_provider"] == "cliproxy-anthropic":
        cloak = job.get("cloak", saved_config.get("client_cloak_default"))
        if cloak is not None:
            config["client_cloak_default"] = cloak
    return config


def expected_identity(
    job: dict, case: str, book: str, saved_config: dict, *,
    expected_config: dict | None = None, books: list[str] | None = None,
    book_hash: object = _UNSET, case_fields: dict | None = None,
) -> dict:
    """Return the fields of the result the worker would write for this job, case and book."""
    if books is None:
        books = [path.stem for path in haystack_files()]
    fields = dict(expected_case_fields(job["suite"])[case] if case_fields is None else case_fields)
    distractor = fields.pop("distractor")
    identity = {
        "test_name": case,
        "model_name": job["model"],
        "model_config": expected_public_config(job, saved_config) if expected_config is None else expected_config,
        **fields,
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "use_default_system_prompt": True,
        "haystack_path": f"data/haystack/rand_shuffle/{book}.txt",
        "haystack_hash": expected_haystack_hash(book) if book_hash is _UNSET else book_hash,
        "context_length": job["length"],
        "document_depth_percent_min": 0,
        "document_depth_percent_max": 100,
        "document_depth_percent_intervals": placements_for_length(job["length"]),
        "shift": 0,
        "static_depth": -1,
        "metric": SUITES[job["suite"]]["metric"],
        "seed": fields["seed"] + books.index(book),
    }
    if distractor is not None:
        identity["distractor"] = distractor
    return identity


def _identity_issues(
    data: dict, job: dict, path: Path, saved_config: dict, *,
    expected_config: dict | None = None, books: list[str] | None = None, book_hash: object = _UNSET,
) -> list[str]:
    """Compare a result's test_hash with the experiment this job would run now."""
    case, book = path.parent.name, path.stem.removesuffix(".partial")
    resolved_hash = expected_haystack_hash(book) if book_hash is _UNSET else book_hash
    suite_cases = expected_case_fields(job["suite"])
    if case not in suite_cases or resolved_hash is None:
        return []  # _location_issues names these
    expected = expected_identity(
        job, case, book, saved_config,
        expected_config=expected_config, books=books, book_hash=resolved_hash,
        case_fields=suite_cases[case],
    )
    expected_hash = result_hash(expected)
    if data.get("test_hash") == expected_hash:
        return []
    differing = sorted(
        key for key in {*expected, *data}
        if key not in RESULT_HASH_EXCLUDED_KEYS and key != "model_config"
        and data.get(key) != expected.get(key)
    )
    try:
        saved_identity = result_hash({**expected, "model_config": saved_config})
    except UnicodeEncodeError:
        saved_identity = None
    if saved_identity != expected_hash:
        differing.append("model_config")
    return [f"conflicting experiment identity: {', '.join(differing) or 'test_hash'}"]


def portable_protocol_issue(
    data: dict,
    *,
    suite: str,
    case: str,
    book: str,
    expected_placements: int,
    books: list[str] | None = None,
) -> str | None:
    """Verify the benchmark protocol fields of a portable payload, independent of source paths."""
    if not isinstance(data.get("model_config"), dict):
        return "payload model_config is not an object"
    if data.get("use_default_system_prompt") is not True:
        return "payload did not enable the benchmark default system prompt"
    if data.get("system_prompt") != DEFAULT_SYSTEM_PROMPT:
        return "payload system_prompt does not match the benchmark protocol"
    for field, expected in (
        ("document_depth_percent_min", 0),
        ("document_depth_percent_max", 100),
        ("document_depth_percent_intervals", expected_placements),
        ("shift", 0),
        ("static_depth", -1),
    ):
        value = data.get(field)
        if type(value) is not int or value != expected:
            return "payload placement parameters do not match the benchmark protocol"
    if suite in SUITES:
        suite_cases = expected_case_fields(suite)
        if case in suite_cases:
            expected_fields = suite_cases[case]
            for field in (
                "needle",
                "retrieval_question",
                "gold_answers",
                "character_set",
                "task_template",
            ):
                if data.get(field) != expected_fields[field]:
                    return f"payload {field} does not match benchmark suite {suite!r}"
            if data.get("distractor") != expected_fields["distractor"]:
                return f"payload distractor does not match benchmark suite {suite!r}"
            book_list = [path.stem for path in haystack_files()] if books is None else books
            if book in book_list:
                seed = data.get("seed")
                if type(seed) is not int or seed != expected_fields["seed"] + book_list.index(book):
                    return f"payload seed does not match benchmark suite {suite!r}"
    try:
        computed_hash = result_hash(data)
    except UnicodeEncodeError:
        return "payload contains invalid UTF-8 surrogate characters"
    if data.get("test_hash") != computed_hash:
        return "payload semantic hash does not match its recorded settings"
    if _has_private_metadata(data):
        return "payload contains private path or secret metadata"
    return None


def _result_issues(data: dict, *, job: dict, partial: bool, path: Path | None = None) -> list[str]:
    if path is not None:
        books = [book.stem for book in haystack_files()]
        book_hash = expected_haystack_hash(path.stem.removesuffix(".partial"))
        issues = _location_issues(data, path, book_hash)
    else:
        books, book_hash, issues = None, _UNSET, []
    model = MODEL_VARIANTS[job["model"]]
    expected_count = placements_for_length(job["length"])
    config = data.get("model_config") or {}
    if not isinstance(config, dict):
        return [*issues, "conflicting model configuration"]
    try:
        computed_hash = result_hash(data)
    except UnicodeEncodeError:
        issues.append("payload contains invalid UTF-8 surrogate characters")
    else:
        if data.get("test_hash") != computed_hash:
            issues.append("conflicting semantic hash")
    stored_model = data.get("model_name")
    if stored_model != job["model"]:
        issues.append("conflicting model identity")
    if data.get("context_length") != job["length"]:
        issues.append("conflicting context length")
    # The recorded settings that identify a test must be the ones the runner sends today.
    expected_config = expected_public_config(job, config)
    issues.extend(
        f"conflicting {key.replace('_', ' ')}"
        for key, expected in expected_config.items()
        if key not in RESULT_HASH_EXCLUDED_CONFIG_KEYS and config.get(key) != expected
    )
    if data.get("metric") != SUITES[job["suite"]]["metric"]:
        issues.append("conflicting score metric")
    template = data.get("task_template")
    if not isinstance(template, str) or template not in suite_templates(job["suite"]):
        issues.append("conflicting benchmark prompt")
    if data.get("use_default_system_prompt") is not True:
        issues.append("benchmark default system prompt was not enabled")
    if data.get("system_prompt") != DEFAULT_SYSTEM_PROMPT:
        issues.append("conflicting system prompt")
    if data.get("document_depth_percent_intervals") != expected_count:
        issues.append("conflicting placement count")
    results = data.get("results")
    if not isinstance(results, list):
        return [*issues, "missing results list"]
    if not partial and len(results) != expected_count:
        issues.append(f"incomplete placements ({len(results)}/{expected_count})")
    if partial and len(results) > expected_count:
        issues.append(f"too many partial placements ({len(results)}/{expected_count})")
    seen = set()
    out_of_order = False
    all_dicts = True
    resolved_models = set()
    is_gemini = model["api_provider"] == "cliproxy-gemini"
    for index, result in enumerate(results):
        if not isinstance(result, dict):
            all_dicts = False
            issues.append(f"placement {index} is not an object")
            continue
        if partial and len(results) < expected_count and "placement_index" not in result:
            issues.append("sparse checkpoint is missing a placement index")
            continue
        placement_index = result.get("placement_index", index)
        if type(placement_index) is not int or not 0 <= placement_index < expected_count:
            issues.append(f"invalid placement index {placement_index!r}")
            continue
        if placement_index in seen:
            issues.append(f"duplicate placement index {placement_index}")
            continue
        seen.add(placement_index)
        out_of_order = out_of_order or placement_index != index
        if issue := metric_issue(data, result):
            issues.append(f"placement {placement_index} {issue}")
        for issue in placement_issues(result, gemini=is_gemini):
            issues.append(f"placement {placement_index} {issue}")
        resolved_model = result.get("resolved_model")
        if isinstance(resolved_model, str) and resolved_model:
            resolved_models.add(resolved_model)
    if len(resolved_models) > 1:
        issues.append(f"conflicting resolved model identities: {sorted(resolved_models)}")
    refusals = {}
    if "skipped_placements" in data:
        if not partial:
            issues.append("result has unresolved provider refusals")
        try:
            refusals = open_refusals(data, expected_count, seen)
        except ValueError as error:
            issues.append(str(error))
    dict_results = results if all_dicts else [result for result in results if isinstance(result, dict)]
    # A checkpoint resumes only on its own route, the job's when run has chosen one; a finished
    # result counts on either, but never holds answers from both.
    if route_issue := checkpoint_route_issue(
        dict_results,
        refusals.values(),
        job.get("route") if partial else None,
    ):
        issues.append(f"conflicting route: {route_issue}")
    if not partial and seen != set(range(expected_count)):
        issues.append("placements are missing or incorrectly ordered")
    elif not partial and out_of_order:
        # The worker refuses such a file, and the tables read placements by position.
        issues.append("placements are incorrectly ordered")
    cap_issue = (
        resume_config_issue(config, expected_config)
        if partial
        else output_cap_issue(config, expected_config, dict_results)
    )
    if cap_issue:
        issues.append(f"conflicting generation settings: {cap_issue}")
    if path is not None:
        issues.extend(
            _identity_issues(
                data, job, path, config,
                expected_config=expected_config, books=books, book_hash=book_hash,
            )
        )
    if _has_private_metadata(data):
        issues.append("result contains private path or secret metadata")
    return issues


def classify_result(path: Path, job: dict) -> tuple[str, list[str], int]:
    return inspect_result(path, job)[:3]


def inspect_result(path: Path, job: dict) -> tuple[str, list[str], int, int]:
    """Classify a result file from one read, which a worker cannot change halfway.

    Returns its kind, issues, answered placements and, for a valid checkpoint, open refusals.
    """
    return _read_and_classify(path, job)[:4]


def _read_and_classify(path: Path, job: dict) -> tuple[str, list[str], int, int, dict | None]:
    # A worker writes the result before it removes the checkpoint, so when neither the result
    # nor the checkpoint opens, the result is read again in case it was promoted in between.
    for candidate in (path, partial_path(path), path):
        try:
            data = load_json(candidate)
        except FileNotFoundError:
            continue
        except (OSError, ValueError, RecursionError) as error:
            return "erroneous", [str(error)], 0, 0, None
        break
    else:
        return "missing", [], 0, 0, None
    return classify_data(path, job, data, is_partial=candidate != path)


def classify_data(path: Path, job: dict, data, *, is_partial: bool = False):
    """Classify the already decoded bytes that will be scored or exported."""
    if not isinstance(data, dict):
        return "erroneous", ["result is not a JSON object"], 0, 0, None
    issues = _result_issues(data, job=job, partial=is_partial, path=path)
    if not is_partial and os.path.lexists(partial := partial_path(path)):
        try:
            if issues or not checkpoint_matches(path, partial):
                return "conflicting", ["canonical and partial files both exist", *issues], 0, 0, data
        except OSError as error:
            return "erroneous", [str(error)], 0, 0, data
    if issues:
        if any("empty response" in issue for issue in issues):
            kind = "empty"
        elif any("conflicting" in issue for issue in issues):
            kind = "conflicting"
        else:
            kind = "erroneous"
        return kind, issues, len(data.get("results", [])) if isinstance(data.get("results"), list) else 0, 0, data
    if is_partial:
        return "partial", [], len(data["results"]), len(data.get("skipped_placements", [])), data
    return "canonical", [], len(data["results"]), 0, data


def workload(jobs: list[dict], results_root: Path) -> dict:
    """Count the calls the selection needs. Refused placements are remaining but not
    pending: a run sends them only when asked to retry refusals."""
    counts = collections.Counter()
    refused_by_path = {}
    partials: dict[Path, tuple[int, int]] = {}
    invalid = []
    total_calls = remaining_calls = refused_calls = target_input = 0
    details = []
    promotable = collections.Counter()
    pending_jobs = []
    retry_jobs = []
    for job in jobs:
        expected_placements = placements_for_length(job["length"])
        calls = expected_request_count(job)
        job_remaining = job_refused = 0
        for path in expected_files(job, results_root):
            kind, issues, placements, refused = inspect_result(path, job)
            counts[kind] += 1
            if kind in INVALID_KINDS and not invalid:
                invalid = [path, issues]
            if kind == "canonical":
                continue
            if kind == "partial":
                partials[path] = (placements, refused)
                if placements == expected_placements:
                    # Every placement is answered; only a worker's promotion is left.
                    promotable[len(details)] += 1
            job_remaining += expected_placements - placements if kind == "partial" else expected_placements
            job_refused += refused
            if refused:
                refused_by_path[path] = refused
        if job_remaining > job_refused:
            pending_jobs.append(job)
        if job_refused:
            retry_jobs.append(job)
        refused_calls += job_refused
        total_calls += calls
        remaining_calls += job_remaining
        target_input += job_remaining * job["length"]
        details.append((job, calls, job_remaining))
    return {
        "counts": counts,
        "total_calls": total_calls,
        "remaining_calls": remaining_calls,
        "refused_calls": refused_calls,
        "refused_by_path": refused_by_path,
        "partials": partials,
        "first_invalid": invalid,
        "pending_calls": remaining_calls - refused_calls,
        "target_input": target_input,
        "details": details,
        "pending_jobs": pending_jobs,
        "retry_jobs": retry_jobs,
        "promotable_files": sum(promotable.values()),
        "promotable_jobs": [jobs[index] for index in sorted(promotable)],
    }


REFUSAL_HINT = "left open; a run sends them again only with --retry-policy-refusals"


def print_workload(jobs: list[dict], results_root: Path, concurrency: int) -> dict:
    report = workload(jobs, results_root)
    print(f"Result root: {results_root / PROFILE}")
    print(f"Jobs: {len(jobs):,}")
    print(f"Provider calls: {report['total_calls']:,} total; {report['remaining_calls']:,} remaining")
    if report["refused_calls"]:
        print(f"Provider refusals recorded: {report['refused_calls']:,} of the remaining calls, {REFUSAL_HINT}")
    print(f"Target input tokens remaining: {report['target_input']:,}")
    if report["promotable_files"]:
        print(f"Fully answered checkpoints to promote: {report['promotable_files']:,}, with no provider calls")
    limits = {
        model: MODEL_VARIANTS[model].get("max_output_tokens")
        for model in dict.fromkeys(job["model"] for job in jobs)
    }
    unlimited = [model for model, limit in limits.items() if limit is None]
    if unlimited and len(unlimited) == len(limits):
        print("Output limit: none, so generated tokens are unbounded")
    elif unlimited:
        whose = "its" if len(unlimited) == 1 else "their"
        print(f"Output limit: none for {', '.join(unlimited)}, so {whose} generated tokens are unbounded")
    for model, limit in limits.items():
        if limit is not None:
            # Anthropic requires a limit in every request, so a Claude model sends its maximum.
            print(f"Output limit: {limit:,} tokens for {model}, its maximum")
    print(f"Process-wide provider concurrency: {concurrency}")
    print(f"Result state: {dict(report['counts'])}")
    for job, calls, remaining in report["details"]:
        model = MODEL_VARIANTS[job["model"]]
        policy = _raw_reasoning_policy(model, job["suite"])
        print(
            f"  {job['model']:42} {job['suite']:13} {context_token(job['length']):>4} "
            f"{calls:>5,} calls ({remaining:>5,} remaining); "
            f"reasoning={policy['reasoning_state']}/{policy['effort_label']}"
        )
    return report


def proxy_version_policy_label() -> str:
    policy = REGISTRY["cliproxy_version_policy"]
    return f">={policy['minimum']}"


def build_model_config(
    model_name: str,
    suite: str,
    status_file: Path,
    event_log_file: Path | None = None,
    run_id: str | None = None,
    proxy_install: tuple[str, str] | None = None,
    route_attestation: dict | None = None,
) -> dict:
    spec = MODEL_VARIANTS[model_name]
    reasoning_config = suite_reasoning_config(spec, suite)
    # Record the requested settings. The proxy may transform them downstream.
    sampling = reasoning_config.get("sampling_controls") is True
    config = {
        "model": spec["model"],
        "benchmark_model_id": model_name,
        "provider_route": spec["provider_route"],
        "api_provider": spec["api_provider"],
        "api_key": "",
        "api_url": "",
        "api_key_env": "CLIPROXY_API_KEY",
        "api_url_env": "CLIPROXY_BASE_URL",
        "max_tokens": spec.get("max_output_tokens"),
        "temperature": 0.0 if sampling else None,
        "top_p": 1.0 if sampling else None,
        "timeout": REQUEST_TIMEOUT_SECONDS,
        "max_retries": 5,
        "empty_response_retries": 2,
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "tokenizer_type": spec["tokenizer_type"],
        "tokenizer_model": spec["tokenizer_model"],
        "token_count_scale_factor": spec["token_count_scale_factor"],
        **reasoning_config,
        "protocol": PROFILE,
        "client_proxy_release": (
            f"v{proxy_install[0]}"
            if proxy_install is not None
            else "externally_managed_unattested"
        ),
        "status_file": str(status_file),
    }
    if proxy_install is not None:
        config["client_proxy_sha256"] = proxy_install[1]
    if route_attestation is not None:
        selected = {
            entry["model_id"]: entry
            for entry in route_attestation.get("bindings", [])
        }
        if model_name not in selected:
            raise RuntimeError(f"No attested CLIProxy route for {model_name}")
        config["route_attestation_sha256"] = route_attestation["sha256"]
        route = selected[model_name]
        if route.get("authentication") == "api_key":
            # Runtime-only fields, so a route choice does not change benchmark identity.
            # Each answer records this route in transport_provenance.
            config["client_request_model"] = route["request_model"]
            config["client_authentication"] = "api_key"
        if spec["api_provider"] == "cliproxy-anthropic" and "cloak_default" in route_attestation:
            config["client_cloak_default"] = route_attestation["cloak_default"]
    if spec.get("cliproxy_payload_override"):
        config["cliproxy_payload_override"] = True
    if event_log_file is not None:
        config["event_log_file"] = str(event_log_file)
    if run_id is not None:
        config["run_id"] = validate_run_id(run_id)
    return config


def materialize_job(
    job: dict,
    temporary: Path,
    results_root: Path,
    run_id: str,
    proxy_install: tuple[str, str] | None = None,
    route_attestation: dict | None = None,
    retry_refusals: bool = False,
) -> Path:
    model_dir = temporary / "models" / job["suite"]
    model_path = model_dir / f"{job['model']}.json"
    if not model_path.exists():
        status_file, event_log_file = run_metadata_paths(results_root, run_id, job["model"])
        atomic_write_json(
            model_path,
            build_model_config(
                job["model"],
                job["suite"],
                status_file,
                event_log_file,
                run_id,
                proxy_install,
                route_attestation,
            ),
        )
    suite_path = temporary / "suites" / SUITES[job["suite"]]["needle_file"]
    if not suite_path.exists():
        atomic_write_json(suite_path, suite_dataset(job["suite"]))
    config = {
        "model_name": job["model"],
        "model_configs_dir": str(model_dir),
        "needle_set_path": str(suite_path),
        "haystack_dir": str(data_dir() / "haystack" / "rand_shuffle"),
        "parent_results_dir": str(
            model_results_dir(
                results_root, SUITES[job["suite"]]["prompt_mode"], job["model"], job["length"]
            )
        ),
        "context_length": job["length"],
        "document_depth_percent_min": 0,
        "document_depth_percent_max": 100,
        "document_depth_percent_intervals": placements_for_length(job["length"]),
        "metric": SUITES[job["suite"]]["metric"],
        "use_default_system_prompt": True,
        "suite": job["suite"],
        "prompt_mode": SUITES[job["suite"]]["prompt_mode"],
        "retry_refusals": retry_refusals,
    }
    path = temporary / "jobs" / (
        f"{job['model']}_{job['suite']}_{context_token(job['length'])}.json"
    )
    atomic_write_json(path, config)
    return path


WRITER_PROBE_WAIT_SECONDS = 0.1


def writer_lock_path(results_root: Path, model: str) -> Path:
    return results_root / PROFILE / RUN_METADATA_DIR / f"{model}.lock"


@contextlib.contextmanager
def hold_writer_locks(jobs: list[dict], results_root: Path):
    """Keep a second run off a model's result tree; other models may share the root.

    Yields each model's locked file, which run_jobs hands to that model's workers.
    """
    locks = {}
    try:
        for model in sorted({job["model"] for job in jobs}):
            path = writer_lock_path(results_root, model)
            path.parent.mkdir(parents=True, exist_ok=True)
            lock = open_regular(path, "ab")
            locks[model] = lock
            # Allow a short-lived reader to release its shared lock.
            for wait in (WRITER_PROBE_WAIT_SECONDS, None):
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if wait is None:
                        raise RuntimeError(
                            f"Another run is already writing {PROFILE}/{model}, or an export is reading it"
                        ) from None
                    time.sleep(wait)
        yield locks
    finally:
        for lock in locks.values():
            lock.close()


@contextlib.contextmanager
def hold_off_writers(results_root: Path, models: Iterable[str]):
    """Keep runs of these models from starting while an export reads their results.

    Holds a shared lock on each model's writer lock when it exists (every live run root),
    which a run's exclusive lock cannot take, and refuses if a run holds one. Because it
    never writes to results_root, an absent lock file is treated as an immutable/read-only
    snapshot; the returned callback still reports any model whose lock file appears meanwhile.
    """
    held, absent, active = [], [], []
    try:
        for model in sorted(set(models)):
            try:
                lock = open_regular(writer_lock_path(results_root, model))
            except FileNotFoundError:
                absent.append(model)
                continue
            held.append(lock)
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                active.append(model)
        if active:
            raise RuntimeError(f"Refusing to export while benchmark writers are active: {active}")
        yield lambda: [model for model in absent if writer_lock_path(results_root, model).exists()]
    finally:
        for lock in held:
            lock.close()


# The worker's arguments after the interpreter's, run from EVALUATION_DIR.
WORKER_ARGS = ["-m", f"{__package__}.cliproxy_evaluate"]


def worker_environment(environ) -> dict:
    """Return environ for a worker, with EVALUATION_DIR and REPO_DIR first on PYTHONPATH.

    The worker imports this package and upstream's modules from EVALUATION_DIR, and upstream's
    data package from REPO_DIR, even where PYTHONSAFEPATH keeps its cwd off sys.path.
    """
    env = dict(environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(EVALUATION_DIR), str(REPO_DIR), *filter(None, [env.get("PYTHONPATH")])]
    )
    return env


# How long a stopped run waits for its worker to save the replies it has already received.
WORKER_SHUTDOWN_SECONDS = 30
# How often run_worker acts on a Ctrl-C while its worker runs.
INTERRUPT_CHECK_SECONDS = 0.1


def print_if_writable(message: str) -> None:
    """Print message on stderr unless that would block, as on a pipe nobody reads.

    A stopping run must keep watching its worker rather than wait to say so.
    """
    try:
        writable = select.select([], [sys.stderr], [], 0)[1]
    except (OSError, ValueError):  # no file descriptor, as with a StringIO
        writable = True
    if writable:
        print(message, file=sys.stderr, flush=True)


def run_worker(command: list[str], env: dict, lock=None) -> int:
    """Run one worker to the end and return its exit status.

    The worker has a process group of its own, so a terminal's Ctrl-C reaches only this
    process, which counts each one rather than raise KeyboardInterrupt inside Popen: raised
    while Popen starts the worker, it would leave the worker running with no runner, and
    Popen.wait() spends a quarter second after one in which a second would count as the
    first. The first Ctrl-C passes one SIGINT on and gives the worker up to
    WORKER_SHUTDOWN_SECONDS to save the replies it has, with the writer lock still held; a
    second, however soon, stops the worker at once. KeyboardInterrupt follows once the worker
    has exited. lock: the model's writer lock, which the worker inherits.
    """
    interrupts = 0

    def count_interrupt(signum, frame):
        nonlocal interrupts
        interrupts += 1

    previous = {}
    try:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(sig) != signal.SIG_IGN:
                previous[sig] = signal.signal(sig, count_interrupt)
        worker = subprocess.Popen(
            command,
            cwd=EVALUATION_DIR,
            env=env,
            pass_fds=() if lock is None else (lock.fileno(),),
            process_group=0,
        )
        try:
            stop_by = None
            while worker.poll() is None:
                if interrupts > 1 or (stop_by is not None and time.monotonic() >= stop_by):
                    worker.kill()
                elif interrupts and stop_by is None:
                    worker.send_signal(signal.SIGINT)
                    stop_by = time.monotonic() + WORKER_SHUTDOWN_SECONDS
                    print_if_writable(
                        f"Stopping: waiting up to {WORKER_SHUTDOWN_SECONDS}s for the worker to "
                        "save the replies it has; press Ctrl-C again to stop it now"
                    )
                with contextlib.suppress(subprocess.TimeoutExpired):
                    worker.wait(timeout=INTERRUPT_CHECK_SECONDS)
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if interrupts:
        raise KeyboardInterrupt
    return worker.returncode


def run_jobs(
    jobs: list[dict],
    results_root: Path,
    concurrency: int,
    *,
    run_id: str | None = None,
    proxy_install: tuple[str, str] | None = None,
    route_attestation: dict | None = None,
    writer_locks: dict | None = None,
    retry_refusals: bool = False,
    selected_jobs: list[dict] | None = None,
) -> str:
    """Run each job in a worker process.

    writer_locks: hold_writer_locks' files. A worker inherits its model's, so the lock
    stays held while the worker runs even if this process dies.
    selected_jobs: include skipped refusal-only jobs in the final counts.
    retry_refusals: send placements a provider refused before; otherwise they stay open.
    """
    run_id = validate_run_id(run_id or generate_run_id())
    results_root.mkdir(parents=True, exist_ok=True)
    print(f"Run ID: {run_id}")

    def start_model(model):
        status_file, event_log_file = run_metadata_paths(results_root, run_id, model)
        telemetry = RunTelemetry(
            status_file=status_file,
            event_log_file=event_log_file,
            run_id=run_id,
            model=model,
            provider=MODEL_VARIANTS[model]["api_provider"],
            profile=PROFILE,
        )
        telemetry.update(
            state="starting",
            runner_pid=os.getpid(),
            concurrency=concurrency,
            retry_refusals=retry_refusals,
            selected_jobs=[
                {
                    "suite": candidate["suite"],
                    "length": candidate["length"],
                }
                for candidate in jobs
                if candidate["model"] == model
            ],
        )
        telemetry.event(
            "run_started",
            runner_pid=os.getpid(),
            concurrency=concurrency,
        )
        print(f"Event log ({model}): {event_log_file}")
        return telemetry

    def finish_model(model, telemetry):
        # A run that leaves refused placements open has not finished the benchmark.
        selection = [job for job in selected_jobs or jobs if job["model"] == model]
        refused = workload(selection, results_root)["refused_calls"]
        state = "finished_with_refusals" if refused else "finished"
        telemetry.update(
            state=state,
            runner_pid=os.getpid(),
            current_result=None,
            missing_placements=[],
            error_type=None,
            failure_stage=None,
            refused_calls=refused,
        )
        telemetry.event(f"run_{state}", runner_pid=os.getpid(), refused_calls=refused)
        if refused:
            print(f"{model}: {refused:,} provider refusals {REFUSAL_HINT}")

    with tempfile.TemporaryDirectory(prefix="nolima-benchmark-") as name:
        temporary = Path(name)
        env = worker_environment(os.environ)
        env["NOLIMA_PROVIDER_CONCURRENCY"] = str(concurrency)
        telemetry = None
        model = None
        try:
            for job in jobs:
                # build_jobs groups jobs by model. Publish only the model actually running.
                if job["model"] != model:
                    if telemetry is not None:
                        finish_model(model, telemetry)
                        telemetry = None
                    model = job["model"]
                    telemetry = start_model(model)
                telemetry.update(
                    state="dispatching",
                    runner_pid=os.getpid(),
                    current_suite=job["suite"],
                    current_length=job["length"],
                    current_result=None,
                    error_type=None,
                    failure_stage=None,
                )
                telemetry.event(
                    "job_dispatched",
                    runner_pid=os.getpid(),
                    suite=job["suite"],
                    context_length=job["length"],
                )
                config = materialize_job(
                    job,
                    temporary,
                    results_root,
                    run_id,
                    proxy_install,
                    route_attestation,
                    retry_refusals,
                )
                command = [sys.executable, "-u", *WORKER_ARGS, "--config", str(config)]
                print(
                    f">>> START {job['model']} {job['suite']} "
                    f"{context_token(job['length'])}"
                )
                returncode = run_worker(command, env, (writer_locks or {}).get(job["model"]))
                if returncode:
                    raise RuntimeError(f"Job failed with status {returncode}: {job}")
                print(
                    f">>> DONE  {job['model']} {job['suite']} "
                    f"{context_token(job['length'])}"
                )
            if telemetry is not None:
                finish_model(model, telemetry)
        except BaseException as error:
            if telemetry is not None:
                failure = failure_fields(error)
                telemetry.update(
                    state="failed",
                    runner_pid=os.getpid(),
                    error_type=failure["error_type"],
                )
                telemetry.event(
                    "run_failed",
                    runner_pid=os.getpid(),
                    **failure,
                )
            raise
    return run_id


def selected_jobs_for_views(
    models: list[str],
    suites: list[str],
    lengths_by_suite: dict[str, tuple[int, ...]],
    cloak: str | None = None,
) -> list[dict]:
    return build_jobs(models, suites, lengths_by_suite, cloak, dedupe_hard=False)


PROMPT_JUMP_TOKENS = 100


def prompt_size_jumps(source: Path | dict) -> int:
    data = source if isinstance(source, dict) else load_json(source)
    results = data.get("results") or []
    sizes = sorted(
        result["prompt_tokens"]
        for result in results
        if isinstance(result, dict) and isinstance(result.get("prompt_tokens"), int)
    )
    if not sizes:
        return 0
    median = sizes[len(sizes) // 2]
    return sum(abs(size - median) > PROMPT_JUMP_TOKENS for size in sizes)


def validate_selection(
    models: list[str],
    suites: list[str],
    lengths_by_suite: dict[str, tuple[int, ...]],
    results_root: Path,
    allow_incomplete: bool,
    cloak: str | None = None,
) -> None:
    counts = collections.Counter()
    examples = []
    seen_paths = set()
    jumps = collections.Counter()
    for job in selected_jobs_for_views(models, suites, lengths_by_suite, cloak):
        for path in expected_files(job, results_root):
            if path in seen_paths:
                continue
            seen_paths.add(path)
            kind, issues, _placements, _, data = _read_and_classify(path, job)
            counts[kind] += 1
            if kind == "canonical" and data is not None and (found := prompt_size_jumps(data)):
                jumps[job["model"]] += found
            if kind in INVALID_KINDS and len(examples) < 20:
                examples.append((path, kind, issues))
    print("Validation: " + ", ".join(f"{key}={value}" for key, value in sorted(counts.items())))
    for path, kind, issues in examples:
        print(f"{kind.upper()} {path}: {'; '.join(issues)}")
    for model, found in sorted(jumps.items()):
        print(
            f"WARNING {model}: {found} placements sit over {PROMPT_JUMP_TOKENS} prompt tokens from "
            "their file's median, which a cloak or proxy change can cause"
        )
    invalid = sum(counts[key] for key in INVALID_KINDS)
    incomplete = counts["missing"] + counts["partial"]
    if invalid or (incomplete and not allow_incomplete):
        raise SystemExit(1)


ACTIVE_RUN_STATES = {
    "starting", "dispatching", "running", "quota_cooldown", "service_cooldown", "transient_backoff",
}
STATUS_STALE_AFTER_SECONDS = 3600


def process_is_alive(pid: object) -> bool:
    if type(pid) is not int or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except (OSError, ValueError):
        return False
    return True


def read_statuses(
    results_root: Path,
    models: Iterable[str],
    run_id: str | None = None,
) -> list[dict]:
    metadata_root = results_root / PROFILE / RUN_METADATA_DIR
    if not metadata_root.is_dir():
        return []
    if run_id is not None:
        run_directories = [metadata_root / validate_run_id(run_id)]
    else:
        run_directories = sorted(
            (path for path in metadata_root.iterdir() if path.is_dir()),
            reverse=True,
        )
    selected_models = set(models)
    statuses = []
    for directory in run_directories:
        if not RUN_ID_RE.fullmatch(directory.name) or not directory.is_dir():
            continue
        for model in sorted(selected_models):
            safe_result_component(model, "model id")
            path = directory / f"{model}.status.json"
            if not path.is_file():
                continue
            try:
                data = load_json(path)
            except (OSError, ValueError, RecursionError):
                try:
                    updated_unix = path.stat().st_mtime
                except OSError:
                    updated_unix = 0
                statuses.append(
                    {
                        "schema_version": 2,
                        "run_id": directory.name,
                        "model": model,
                        "state": "unreadable",
                        "updated_unix": updated_unix,
                    }
                )
                continue
            if not isinstance(data, dict) or data.get("model") != model:
                continue
            statuses.append(data)
    return statuses


def status_is_active(run_state: dict) -> bool:
    state = run_state.get("state")
    if not isinstance(state, str) or state not in ACTIVE_RUN_STATES:
        return False
    now = time.time()
    updated = run_state.get("updated_unix")
    cooldown_until = max(
        (
            value
            for value in (
                run_state.get("quota_cooldown_until"),
                run_state.get("service_cooldown_until"),
            )
            if type(value) in (int, float)
        ),
        default=None,
    )
    fresh = (
        type(updated) in (int, float)
        and now - updated <= STATUS_STALE_AFTER_SECONDS
    )
    waiting_for_cooldown = (
        cooldown_until is not None
        and cooldown_until >= now
    )
    if not fresh and not waiting_for_cooldown:
        return False
    return (
        process_is_alive(run_state.get("worker_pid"))
        or process_is_alive(run_state.get("runner_pid"))
    )


def covers_job(state: dict, job: dict) -> bool:
    selected = state.get("selected_jobs")
    if state.get("model") != job["model"] or not isinstance(selected, list):
        return False
    suites = [job["suite"]]
    if job["suite"] == "hard_regular":
        suites.append("full_regular")
    return any({"suite": suite, "length": job["length"]} in selected for suite in suites)


def checkpoint_states(
    jobs: list[dict],
    results_root: Path,
    active_statuses: list[dict],
    *,
    partial_info: dict[Path, tuple[int, int]] | None = None,
) -> collections.Counter:
    states = collections.Counter()
    seen_paths = set()
    active_by_model = collections.defaultdict(list)
    for run_state in active_statuses:
        active_by_model[run_state.get("model")].append(run_state)
    for job in jobs:
        expected_placements = placements_for_length(job["length"])
        for path in expected_files(job, results_root):
            if path in seen_paths:
                continue
            if partial_info is not None:
                entry = partial_info.get(path)
                if entry is None:
                    continue
                seen_paths.add(path)
                placements, refused = entry
            else:
                if not partial_path(path).exists():
                    continue
                seen_paths.add(path)
                kind, _issues, placements, refused = inspect_result(path, job)
                if kind != "partial":
                    continue
            result_id = path.relative_to(results_root / PROFILE).as_posix()
            model_statuses = [
                state
                for state in active_by_model[job["model"]]
                if covers_job(state, job)
            ]
            if any(state.get("current_result") == result_id for state in model_statuses):
                states["active"] += 1
            elif model_statuses:
                states["queued"] += 1
            elif refused and placements + refused == expected_placements:
                # Nothing is left to send unless a run is asked to retry its refusals.
                states["refusals only"] += 1
            else:
                states["orphaned"] += 1
    return states


def refusals_to_retry(run_state: dict, refused_by_path: dict[Path, int], results_root: Path) -> int:
    """Count the open refusals an active run has yet to send: none unless it retries them, and
    then those in its own jobs, less every refusal it has recorded, since it sends none of
    those again."""
    if not run_state.get("retry_refusals"):
        return 0
    paths = {
        path
        for selected in run_state.get("selected_jobs") or []
        if isinstance(selected, dict) and selected.get("suite") in SUITES and type(selected.get("length")) is int
        for path in expected_files(
            {"model": run_state.get("model"), "suite": selected["suite"], "length": selected["length"]},
            results_root,
        )
    }
    recorded = run_state.get("refused_this_run")
    recorded = recorded if type(recorded) is int and recorded > 0 else 0
    return max(0, sum(refused_by_path.get(path, 0) for path in paths) - recorded)


def status(jobs: list[dict], results_root: Path, run_id: str | None = None) -> None:
    report = workload(jobs, results_root)
    completed = report["total_calls"] - report["remaining_calls"]
    print(f"Calls complete: {completed:,}/{report['total_calls']:,}")
    if report["refused_calls"]:
        print(f"Provider refusals recorded: {report['refused_calls']:,}, {REFUSAL_HINT}")
    print(f"Files: {dict(report['counts'])}")
    models = sorted({job["model"] for job in jobs})
    run_states = read_statuses(results_root, models, run_id)
    active = [
        state for state in run_states
        if status_is_active(state) and any(covers_job(state, job) for job in jobs)
    ]
    checkpoints = checkpoint_states(jobs, results_root, active, partial_info=report["partials"])
    if checkpoints:
        print(f"Checkpoint files: {dict(checkpoints)}")
    display = active
    if not display:
        latest_by_model = {}
        for run_state in sorted(
            run_states,
            key=lambda item: item["updated_unix"] if type(item.get("updated_unix")) in (int, float) else 0,
            reverse=True,
        ):
            latest_by_model.setdefault(run_state.get("model"), run_state)
        display = list(latest_by_model.values())
    for run_state in display:
        print(f"Runner: {json.dumps(run_state, sort_keys=True)}")
    rates = [
        run_state.get("recent_calls_per_second")
        for run_state in active
        if isinstance(run_state.get("recent_calls_per_second"), (int, float))
        and run_state["recent_calls_per_second"] > 0
    ]
    to_send = report["pending_calls"] + sum(
        refusals_to_retry(run_state, report["refused_by_path"], results_root) for run_state in active
    )
    uncovered = any(
        not any(covers_job(state, job) for state in active)
        for job in report["pending_jobs"]
    )
    # Refusals recorded during this run are counted across all its jobs. A narrower
    # view cannot tell which of its open refusals have already been retried.
    if report["refused_calls"] and any(
        state.get("retry_refusals") and state.get("refused_this_run") and any(
            not any(job["model"] == state["model"] and job["suite"] == selected.get("suite")
                    and job["length"] == selected.get("length") for job in jobs)
            for selected in state["selected_jobs"] if isinstance(selected, dict)
        ) for state in active
    ):
        print("ETA: unavailable for a subset of a run retrying refusals")
    elif rates and not uncovered and len(rates) == len(active):
        combined_rate = sum(rates)
        seconds = to_send / combined_rate
        print(
            f"Recent combined rate: {combined_rate:.3f} calls/s; "
            f"ETA: {dt.timedelta(seconds=round(seconds))}"
        )
    elif not to_send:
        print("ETA: nothing left to send")
    elif not active:
        print("ETA: no active run for this selection")
    elif uncovered:
        print("ETA: some pending jobs have no active run")
    else:
        print("ETA: unavailable until the runner records a recent completion rate")


def case_tier_score(
    results_root: Path,
    model: str,
    suite: str,
    length: int,
    case: str,
    cloak: str | None = None,
) -> float:
    metrics = []
    job = make_job(model, suite, length, cloak)
    for book in haystack_files():
        path = result_path(
            results_root,
            SUITES[suite]["prompt_mode"],
            model,
            length,
            case,
            book,
        )
        kind, issues, _placements, _, data = _read_and_classify(path, job)
        if kind != "canonical" or data is None:
            raise RuntimeError(f"Cannot summarize {path}: {kind}: {'; '.join(issues)}")
        metrics.extend(result["metric"] for result in data["results"])
    return sum(metrics) / len(metrics)


def hard_length_coverage(
    results_root: Path,
    model: str,
    suite: str,
    requested_lengths: Iterable[int],
    cloak: str | None = None,
    *,
    scores_out: dict[int, dict[str, float]] | None = None,
) -> tuple[list[int], list[int]]:
    """Split requested lengths into (fully covered, skipped for missing coverage).

    A length is "covered" only when every hard case x haystack file is canonical.
    Missing/partial coverage is tolerated (reported as skipped) so a Hard table can
    be scored from whatever regular results exist; corrupt results
    (erroneous/conflicting/empty) raise.
    """
    cases = expanded_case_names(suite_dataset(suite))
    books = haystack_files()
    prompt_mode = SUITES[suite]["prompt_mode"]
    covered: list[int] = []
    skipped: list[int] = []
    for length in requested_lengths:
        job = make_job(model, suite, length, cloak)
        complete = True
        length_scores: dict[str, float] = {}
        for case in cases:
            metrics = []
            for book in books:
                path = result_path(results_root, prompt_mode, model, length, case, book)
                if scores_out is not None:
                    kind, issues, _, _, data = _read_and_classify(path, job)
                else:
                    kind, issues, _ = classify_result(path, job)
                    data = None
                if kind == "canonical":
                    if scores_out is not None and data is not None:
                        metrics.extend(result["metric"] for result in data["results"])
                    continue
                if kind in ("missing", "partial"):
                    complete = False
                    continue
                raise RuntimeError(
                    f"Cannot summarize {path}: {kind}: {'; '.join(issues)}"
                )
            if complete and scores_out is not None:
                length_scores[case] = sum(metrics) / len(metrics)
        if complete:
            covered.append(length)
            if scores_out is not None:
                scores_out[length] = length_scores
        else:
            skipped.append(length)
    return covered, skipped


def suite_effective_length(suite: str, scores: dict[int, float], base: float) -> str:
    """Require uninterrupted coverage from 1K through the last reported column."""
    last = max(scores, default=0)
    if last < 1000 or any(n not in scores for n in suite_lengths(suite) if 1000 <= n <= last):
        return "n/a"
    return calculate_effective_length(scores, base)


def compute_suite_table(
    results_root: Path,
    model: str,
    suite: str,
    requested_lengths: Iterable[int],
    cloak: str | None = None,
) -> dict:
    """Compute the base/threshold/effective-length/per-length figures for a suite.

    Hard suites report only complete requested lengths. Their baseline still
    requires all three short lengths, even when those columns are hidden.
    """
    cases = expanded_case_names(suite_dataset(suite))
    cached_scores: dict[int, dict[str, float]] = {}
    if SUITES[suite]["is_hard"]:
        requested = list(requested_lengths)
        available, _ = hard_length_coverage(
            results_root, model, suite, dict.fromkeys([*requested, *BASE_LENGTHS]), cloak,
            scores_out=cached_scores,
        )
        covered = [length for length in requested if length in available]
        skipped = [length for length in requested if length not in available]
        base_lengths = list(BASE_LENGTHS) if all(x in available for x in BASE_LENGTHS) else []
    else:
        covered, skipped = list(requested_lengths), []
        base_lengths = list(BASE_LENGTHS)
    scores_by_length = {
        length: cached_scores[length]
        if length in cached_scores
        else {
            case: case_tier_score(results_root, model, suite, length, case, cloak)
            for case in cases
        }
        for length in covered
    }
    per_length = {
        length: sum(by_case.values()) / len(cases)
        for length, by_case in scores_by_length.items()
    }
    if base_lengths:
        baseline = {**cached_scores, **scores_by_length}
        case_scores = {
            case: {
                length: (
                    baseline[length][case]
                    if length in baseline
                    else case_tier_score(results_root, model, suite, length, case, cloak)
                )
                for length in base_lengths
            }
            for case in cases
        }
        base = calculate_base_score(case_scores, base_lengths)
        threshold = base * EFFECTIVE_LENGTH_RATIO
        effective = suite_effective_length(suite, per_length, base)
    else:
        base = None
        threshold = None
        effective = "n/a"
    return {
        "covered_lengths": covered,
        "skipped_lengths": skipped,
        "base_lengths_used": base_lengths,
        "base_score": base,
        "threshold": threshold,
        "effective_length": effective,
        "per_length": per_length,
    }


def summarize(
    models: list[str],
    suites: list[str],
    lengths_by_suite: dict[str, tuple[int, ...]],
    results_root: Path,
    cloak: str | None = None,
) -> None:
    for model in models:
        for suite in suites:
            table = compute_suite_table(
                results_root, model, suite, fitting_lengths(model, lengths_by_suite[suite]), cloak
            )
            columns = table["covered_lengths"]
            per_length = table["per_length"]
            base = table["base_score"]
            threshold = table["threshold"]
            base_cell = "n/a" if base is None else f"{base * 100:.1f}"
            threshold_cell = "n/a" if threshold is None else f"{threshold * 100:.1f}"
            print(f"\n### {MODEL_VARIANTS[model]['display_name']} — {suite} ({PROFILE})")
            headers = ["Model", "Base Score", "Threshold", "Effective Length"]
            headers.extend(context_token(length).upper() for length in columns)
            cells = [model, base_cell, threshold_cell, table["effective_length"]]
            cells.extend(f"{per_length[length] * 100:.1f}" for length in columns)
            print("| " + " | ".join(headers) + " |")
            print("|---|" + "---:|" * (len(headers) - 1))
            print("| " + " | ".join(cells) + " |")
            if table["skipped_lengths"]:
                skipped = ", ".join(
                    context_token(length).upper() for length in table["skipped_lengths"]
                )
                print(f"> note: skipped {skipped} (no complete results on disk)")


def hard_subset_invariant(hard_suite: str = "hard_regular") -> dict:
    """Verify the Hard suite is a prompt-identical subset of ``full_regular``.

    Returns ``{"ok": bool, "mismatches": [...]}``. Every hard case name must exist
    in full_regular, and for each shared entry the prompt-defining fields (needle,
    task_template, and the retained questions/tests) must match byte-for-byte. This
    is what makes reusing the regular result files as Hard results legitimate.
    """
    hard = suite_dataset(hard_suite)
    regular = suite_dataset("full_regular")
    regular_by_id = {entry["id"]: entry for entry in regular}
    hard_names = set(expanded_case_names(hard))
    regular_names = set(expanded_case_names(regular))
    mismatches: list[str] = []
    for name in sorted(hard_names - regular_names):
        mismatches.append(f"hard case {name} absent from full_regular")
    for entry in hard:
        reference = regular_by_id.get(entry["id"])
        if reference is None:
            mismatches.append(f"hard id {entry['id']} absent from full_regular")
            continue
        for field in ("needle", "task_template", "system_prompt", "character_set", "distractors"):
            if entry.get(field) != reference.get(field):
                mismatches.append(f"{field} mismatch for {entry['id']}")
        for question, text in entry["questions"].items():
            if reference.get("questions", {}).get(question) != text:
                mismatches.append(f"question mismatch for {entry['id']}:{question}")
        for test_id, spec in entry["tests"].items():
            if reference.get("tests", {}).get(test_id) != spec:
                mismatches.append(f"test mismatch for {entry['id']}:{test_id}")
    return {"ok": not mismatches, "mismatches": mismatches}


def add_selection_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--models", nargs="+", required=True, help="exact registry IDs, or all")
    parser.add_argument(
        "--suites",
        nargs="+",
        required=True,
        help="full_regular, hard_regular, hard_cot, or all",
    )
    parser.add_argument(
        "--lengths",
        nargs="+",
        required=True,
        help="base, standard_chart, chart, or explicit 250..256k lengths",
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)


def print_catalog() -> None:
    policy = REGISTRY["cliproxy_version_policy"]
    print(f"CLIProxy: {proxy_version_policy_label()} (last tested {policy['last_tested']})")
    print("Suites:")
    for name, spec in SUITES.items():
        lengths = ",".join(context_token(x) for x in suite_lengths(name))
        print(f"  {name:13} cases={spec['cases']}; lengths={lengths}")
    print("Models:")
    for name, spec in MODEL_VARIANTS.items():
        reasoning = "/".join(
            f"{mode}:{policy['reasoning_state']}({policy['effort_label']})"
            for mode, policy in spec["reasoning_policy"].items()
        )
        print(
            f"  {name:20} {spec['display_name']} / {spec['api_provider']} / {reasoning} / "
            f"context={spec['context_window']:,} / "
            f"{spec['model']} -> {spec['provider_route']}"
            + (" / retired" if spec.get("retired") else "")
            + (" / explicit selection only" if not spec.get("default_selectable", True) else "")
        )


def main(argv: list[str] | None = None) -> None:
    # cliproxy_doctor imports run_benchmark; register __main__ first to avoid loading twice.
    sys.modules.setdefault(f"{__package__}.run_benchmark", sys.modules[__name__])
    from . import cliproxy_doctor

    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list", help="show suites and models")
    for command in ("doctor", "plan", "run", "status", "validate", "summarize"):
        child = subparsers.add_parser(command)
        add_selection_arguments(child)
        if command in ("doctor", "run"):
            child.add_argument("--cliproxy-config", type=Path, required=True)
            child.add_argument(
                "--route",
                choices=ROUTES,
                default="subscription",
                help="subscription login, or a Claude API key",
            )
        child.add_argument(
            "--cloak",
            choices=tuple(cliproxy_doctor.CLOAK_KEY_MODES),
            help=(
                "Claude results count only under this cloak; required with --route api, "
                "and on a subscription checked against the proxy default"
            ),
        )
        if command in ("plan", "run"):
            child.add_argument("--concurrency", type=int, default=3)
        if command == "status":
            child.add_argument("--run-id")
        if command == "run":
            child.add_argument("--yes", action="store_true", help="confirm the displayed provider workload")
            child.add_argument(
                "--retry-policy-refusals",
                action="store_true",
                help="send placements a provider refused again; without it they stay open",
            )
        if command == "validate":
            child.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "list":
        print_catalog()
        return
    if getattr(args, "concurrency", 1) < 1:
        parser.error("--concurrency must be positive")
    # The worker runs in evaluation/, so a relative root would name another tree and another
    # writer lock than the scan and the lock here.
    args.results_root = args.results_root.expanduser().resolve()
    try:
        models, suites, lengths_by_suite = resolve_selection(args)
        if args.command in ("doctor", "run"):
            cliproxy_doctor.export_cliproxy_client_settings(args.cliproxy_config)
        if args.command == "doctor":
            cliproxy_doctor.doctor(
                models, suites, lengths_by_suite, args.cliproxy_config, args.route, args.cloak
            )
        elif args.command == "plan":
            jobs = build_jobs(models, suites, lengths_by_suite, args.cloak)
            print_workload(jobs, args.results_root, args.concurrency)
        elif args.command == "run":
            doctor_state = cliproxy_doctor.doctor(
                models, suites, lengths_by_suite, args.cliproxy_config, args.route, args.cloak
            )
            # Existing results count as done only for the cloak this run will use, and a
            # checkpoint resumes only on the route it uses.
            attestation = doctor_state["route_attestation"] or {}
            authentication = {entry["model_id"]: entry.get("authentication") for entry in attestation.get("bindings", [])}
            jobs = [
                {**job, "route": "api" if authentication.get(job["model"]) == "api_key" else "subscription"}
                for job in build_jobs(models, suites, lengths_by_suite, attestation.get("cloak_default"))
            ]
            # A confirmed run reads the files under the writer lock it dispatches with, so no
            # other run can change them, such as by leaving a checkpoint from the other route,
            # between these checks and the first request.
            locked = hold_writer_locks(jobs, args.results_root) if args.yes else contextlib.nullcontext()
            with locked as writer_locks:
                report = print_workload(jobs, args.results_root, args.concurrency)
                invalid = sum(report["counts"][kind] for kind in INVALID_KINDS)
                if invalid:
                    path, issues = report["first_invalid"]
                    raise RuntimeError(
                        f"Refusing to start with {invalid} invalid existing result files, the first "
                        f"{path}: {'; '.join(issues)}; run validate for details"
                    )
                selected_jobs = jobs
                to_send = report["remaining_calls"] if args.retry_policy_refusals else report["pending_calls"]
                if to_send == 0:
                    if report["refused_calls"]:
                        print(f"{report['refused_calls']:,} provider refusals are {REFUSAL_HINT}")
                    if not report["promotable_files"]:
                        print("Nothing to run.")
                        return
                    # No provider calls are left, but finished checkpoints still need a worker,
                    # under the writer lock, to become results.
                    jobs = report["promotable_jobs"]
                else:
                    actionable = report["pending_jobs"] + report["promotable_jobs"]
                    if args.retry_policy_refusals:
                        actionable += report["retry_jobs"]
                    keys = {(job["model"], job["suite"], job["length"]) for job in actionable}
                    jobs = [job for job in jobs if (job["model"], job["suite"], job["length"]) in keys]
                if not args.yes:
                    promotion = report["promotable_files"]
                    parser.error(
                        "run requires --yes after reviewing the displayed provider workload"
                        + (f" ({promotion} fully answered checkpoint{'s' if promotion != 1 else ''} "
                           "to promote)" if to_send == 0 else "")
                    )
                run_jobs(
                    jobs,
                    args.results_root,
                    args.concurrency,
                    proxy_install=doctor_state["proxy_install"],
                    route_attestation=doctor_state["route_attestation"],
                    writer_locks=writer_locks,
                    selected_jobs=selected_jobs,
                    retry_refusals=args.retry_policy_refusals,
                )
        elif args.command == "status":
            jobs = build_jobs(models, suites, lengths_by_suite, args.cloak)
            status(jobs, args.results_root, args.run_id)
        elif args.command == "validate":
            validate_selection(
                models,
                suites,
                lengths_by_suite,
                args.results_root,
                args.allow_incomplete,
                args.cloak,
            )
        elif args.command == "summarize":
            summarize(models, suites, lengths_by_suite, args.results_root, args.cloak)
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
