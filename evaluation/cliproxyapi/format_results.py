"""Format NoLiMa scores from result packages, keeping live progress separate.

Scores come only from packages written by package_results.py whose manifests and
payload hashes verify. Live results roots are read only for an in-progress
section: partial checkpoints and incomplete cells never contribute to a score.
Rows are keyed by model and evaluation condition, never by display name alone.
Output follows the NoLiMa README tables as plain text in ``>`` block quotes, or,
with ``--chart``, as Markdown to paste into the README and a pull request.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path, PurePosixPath

from . import package_results as pr
from . import run_benchmark as rb
from .benchmark_common import (
    read_regular,
    EFFECTIVE_LENGTH_RATIO,
    INVALID_KINDS,
    PROFILE,
    RESULT_HASH_EXCLUDED_CONFIG_KEYS,
    TRANSPORT,
    api_key_and_retried_refusal_counts,
    calculate_base_score,
    checkpoint_route_issue,
    context_token,
    output_cap_issue,
    metric_issue,
    placement_issues,
    reaches,
)

MAIN_LENGTHS = tuple(length for length in rb.FULL_LENGTHS if length >= 1000)
MAIN_LABELS = tuple(
    f"{context_token(length).upper()}{'*' if length >= 64000 else ''}"
    for length in MAIN_LENGTHS
)
HARD_LENGTHS = rb.HARD_LENGTHS
HARD_LABELS = tuple(context_token(length).upper() for length in HARD_LENGTHS)
CHART_HARD_LENGTHS = tuple(length for length in HARD_LENGTHS if length >= 4000)
_PLACEMENT_ISSUE_LABELS = {
    "has an empty response": "a placement has an empty response",
    "has invalid metric": "a placement has no 0/1 metric",
    "has invalid finish_reason": "a placement did not finish with an answer",
    "has malformed transport provenance": "a placement's transport_provenance is not an object",
    "has an invalid provider refusal record": "a placement has an invalid provider refusal record",
}
REQUIRED_FIELDS = {
    "manifest": ("schema_version", "package", "model", "condition", "files"),
    "model": ("id", "display_name", "context_window"),
    "condition": ("profile", "transport", "cloak"),
    "file": (
        "path", "suite", "context_length", "test", "haystack", "placements", "sha256", "size"
    ),
}


def condition_key(manifest: dict) -> tuple[str, str, str, str]:
    condition = manifest["condition"]
    return (
        manifest["model"]["id"],
        condition["profile"],
        condition["transport"],
        condition["cloak"],
    )


def condition_label(key: tuple[str, str, str, str]) -> str:
    model, profile, _transport, cloak = key
    if cloak == "not_applicable":
        return f"{model} ({profile})"
    return f"{model} ({profile}, cloak-{cloak})"


def missing_fields(manifest) -> list[str]:
    if not isinstance(manifest, dict):
        return ["manifest is not an object"]
    missing = [f"manifest.{key}" for key in REQUIRED_FIELDS["manifest"] if key not in manifest]
    for section in ("model", "condition"):
        value = manifest.get(section)
        if section in manifest and not isinstance(value, dict):
            missing.append(f"manifest.{section} is not an object")
        elif isinstance(value, dict):
            missing.extend(
                f"manifest.{section}.{key}" for key in REQUIRED_FIELDS[section] if key not in value
            )
    files = manifest.get("files")
    if "files" in manifest and not isinstance(files, list):
        missing.append("manifest.files is not a list")
    elif isinstance(files, list):
        for index, entry in enumerate(files):
            if not isinstance(entry, dict):
                missing.append(f"manifest.files[{index}] is not an object")
                continue
            missing.extend(
                f"manifest.files[{index}].{key}"
                for key in REQUIRED_FIELDS["file"]
                if key not in entry
            )
    return missing


def safe_member(
    package_dir: Path, relative: str, checked_dirs: set[str] | None = None
) -> Path:
    """Return the package file at relative, refusing one outside the package.

    A link is refused before anything is read: its hash proves the content, but the package,
    or an archive of it, would not hold that content.
    """
    member = PurePosixPath(relative)
    if member.is_absolute() or ".." in member.parts or not member.parts:
        raise ValueError(f"unsafe package path {relative!r}")
    parts = member.parts
    current = os.fspath(package_dir)
    for part in parts[:-1]:
        current = os.path.join(current, part)
        if checked_dirs is None or current not in checked_dirs:
            if os.path.islink(current):
                raise ValueError(f"{relative} is reached through a link")
            if checked_dirs is not None:
                checked_dirs.add(current)
    current = os.path.join(current, parts[-1])
    if os.path.islink(current):
        raise ValueError(f"{relative} is reached through a link")
    return Path(current)


def find_manifests(paths: list[Path], errors: list[str]) -> list[Path]:
    found = []
    for path in paths:
        path = path.expanduser()
        if (path / pr.MANIFEST_NAME).is_file():
            found.append(path / pr.MANIFEST_NAME)
            continue
        children = sorted(path.glob(f"*/{pr.MANIFEST_NAME}"))
        if not children:
            errors.append(f"{path}: no result package found")
        else:
            # Beside packages, a folder without a manifest is likely a package that lost one.
            errors.extend(
                f"{child}: no {pr.MANIFEST_NAME}, so it was not read"
                for child in sorted(path.iterdir())
                if child.is_dir() and not child.name.startswith(".") and not (child / pr.MANIFEST_NAME).is_file()
            )
        found.extend(children)
    return found


def payload_issue(
    entry: dict,
    data: dict,
    model: str,
    condition: dict | None = None,
    book_hashes: dict[str, str] | None = None,
    *,
    books: list[str] | None = None,
    expected_configs: dict[tuple[str, str, str], dict] | None = None,
) -> str | None:
    """Return why a payload cannot be scored as a complete result, or None.

    With the manifest's condition, the payload must record the same profile and cloak,
    satisfy the portable NoLiMa protocol invariants, and match the registry when known.
    """
    if type(entry["context_length"]) is not int or type(entry["placements"]) is not int:
        return "manifest context_length and placements must be integers"
    if entry["suite"] not in pr.PACKAGE_SUITES:
        return f"unsupported package suite {entry['suite']!r}"
    if entry["context_length"] not in rb.suite_lengths(entry["suite"]):
        return f"context length {entry['context_length']} is not a length {entry['suite']} is tested at"
    expected = rb.placements_for_length(entry["context_length"])
    results = data["results"]
    stored_model = data.get("model_name")
    if stored_model != model:
        return f"payload is for model {stored_model!r}, not {model!r}"
    if data.get("context_length") != entry["context_length"]:
        return f"payload context length {data.get('context_length')!r} differs from the manifest"
    if data.get("test_name") != entry["test"]:
        return f"payload is for case {data.get('test_name')!r}, not {entry['test']!r}"
    haystack = data.get("haystack_path")
    if not isinstance(haystack, str) or Path(haystack).stem != entry["haystack"]:
        return f"payload is for haystack {haystack!r}, not {entry['haystack']!r}"
    book = entry["haystack"]
    if book_hashes is not None and book in book_hashes:
        expected_hash = book_hashes[book]
    else:
        expected_hash = rb.expected_haystack_hash(book)
        if book_hashes is not None:
            book_hashes[book] = expected_hash
    if data.get("haystack_hash") != expected_hash:
        return f"payload haystack content is not that of {book!r}"
    if data.get("metric") != rb.SUITES.get(entry["suite"], {}).get("metric"):
        return f"payload metric {data.get('metric')!r} does not match suite {entry['suite']!r}"
    if len(results) != expected or entry["placements"] != expected:
        return f"has {len(results)} placements, expected {expected}"
    config = data.get("model_config")
    is_gemini = isinstance(config, dict) and config.get("api_provider") == "cliproxy-gemini"
    content_issue: str | None = None
    resolved_models: set[str] = set()
    for index, result in enumerate(results):
        if not isinstance(result, dict):
            return "a placement is not an object"
        placement_index = result.get("placement_index", index)
        if type(placement_index) is not int or placement_index != index:
            return "placement indices are missing or repeated or out of order"
        if content_issue is None and (p_issues := placement_issues(result, gemini=is_gemini)):
            first = p_issues[0]
            content_issue = (
                "a placement stores an error"
                if first.startswith("has error=")
                else _PLACEMENT_ISSUE_LABELS.get(first, f"a placement {first}")
            )
        if content_issue is None and (issue := metric_issue(data, result)):
            content_issue = f"a placement {issue}"
        resolved_model = result.get("resolved_model")
        if isinstance(resolved_model, str) and resolved_model:
            resolved_models.add(resolved_model)
    # The exporter's rules: a refusal is never an answer, and an open one is not complete.
    if "skipped_placements" in data:
        return "payload has unresolved provider refusals"
    if content_issue is not None:
        return content_issue
    if len(resolved_models) > 1:
        return f"payload mixes resolved models {sorted(resolved_models)}"
    if route_issue := checkpoint_route_issue(results, (), None):
        return f"payload mixes routes: {route_issue}"
    if condition is not None:
        protocol = config.get("protocol") if isinstance(config, dict) else None
        if protocol != condition["profile"]:
            return f"payload profile {protocol!r} differs from the manifest's {condition['profile']!r}"
        cloak = condition["cloak"]
        if pr.recorded_cloaks(data) != (set() if cloak == "not_applicable" else {cloak}):
            return f"payload cloak {sorted(pr.recorded_cloaks(data))} differs from the manifest's {cloak!r}"
    if protocol_issue := rb.portable_protocol_issue(
        data,
        suite=entry["suite"],
        case=entry["test"],
        book=book,
        expected_placements=expected,
        books=books,
    ):
        return protocol_issue
    if model in rb.MODEL_VARIANTS and entry["suite"] in rb.SUITES and condition is not None:
        cloak = condition["cloak"]
        cache_key = (model, entry["suite"], cloak)
        if expected_configs is not None and cache_key in expected_configs:
            expected_config = expected_configs[cache_key]
        else:
            job = {"model": model, "suite": entry["suite"], "length": entry["context_length"]}
            if cloak != "not_applicable":
                job["cloak"] = cloak
            expected_config = rb.expected_public_config(job, config)
            if expected_configs is not None:
                expected_configs[cache_key] = expected_config
        for key, expected_value in expected_config.items():
            if key not in RESULT_HASH_EXCLUDED_CONFIG_KEYS and config.get(key) != expected_value:
                return f"payload model_config.{key} does not match the benchmark registry"
        extra_keys = sorted(set(config) - set(expected_config) - RESULT_HASH_EXCLUDED_CONFIG_KEYS)
        if extra_keys:
            return f"payload model_config has unexpected key(s): {', '.join(extra_keys)}"
        if cap_issue := output_cap_issue(config, expected_config, results):
            return f"payload generation settings conflict: {cap_issue}"
    return None


def checksum_issues(package_dir: Path, manifest: dict) -> list[str]:
    """Check that SHA256SUMS lists exactly the manifest and its files, with their hashes."""
    try:
        lines = read_regular(safe_member(package_dir, pr.CHECKSUM_NAME)).decode("utf-8").splitlines()
        manifest_sha256 = hashlib.sha256(read_regular(safe_member(package_dir, pr.MANIFEST_NAME))).hexdigest()
    except (OSError, UnicodeError, ValueError) as error:
        return [f"{pr.CHECKSUM_NAME}: {error}"]
    listed = dict(reversed(line.split("  ", 1)) for line in lines if "  " in line)
    expected = {entry["path"]: entry["sha256"] for entry in manifest["files"]}
    expected[pr.MANIFEST_NAME] = manifest_sha256
    if len(listed) != len(lines) or listed != expected:
        return [f"{pr.CHECKSUM_NAME} does not match the manifest and its files"]
    return []


def manifest_type_issues(manifest: dict) -> list[str]:
    """Check the fields that key, label and locate everything read after them."""
    condition, model = manifest["condition"], manifest["model"]
    issues = [
        f"manifest.model.{key} is not a string"
        for key in ("id", "display_name")
        if not isinstance(model[key], str)
    ]
    if not isinstance(manifest["package"], str) or not manifest["package"].strip():
        issues.append("manifest.package must be a nonempty string")
    if isinstance(model["id"], str) and model["id"] in rb.MODEL_VARIANTS:
        spec = rb.MODEL_VARIANTS[model["id"]]
        for field in ("display_name", "context_window"):
            if model[field] != spec[field]:
                issues.append(f"manifest.model.{field} disagrees with the registry")
    if type(model["context_window"]) is not int or model["context_window"] <= 0:
        issues.append("manifest.model.context_window is not a positive integer")
    issues += [
        f"manifest.condition.{key} is not a string"
        for key in REQUIRED_FIELDS["condition"]
        if not isinstance(condition[key], str)
    ]
    if isinstance(condition["profile"], str) and condition["profile"] != PROFILE:
        issues.append(f"manifest.condition.profile {condition['profile']!r} is unknown")
    if isinstance(condition["transport"], str) and condition["transport"] != TRANSPORT:
        issues.append(f"manifest.condition.transport {condition['transport']!r} is unknown")
    if isinstance(condition["cloak"], str):
        if condition["cloak"] not in pr.CONDITIONS.values():
            issues.append(f"manifest.condition.cloak {condition['cloak']!r} is unknown")
        elif isinstance(model["id"], str) and model["id"] in rb.MODEL_VARIANTS:
            is_claude = rb.MODEL_VARIANTS[model["id"]]["api_provider"] == "cliproxy-anthropic"
            if is_claude and condition["cloak"] == "not_applicable":
                issues.append(f"manifest.condition.cloak {condition['cloak']!r} is invalid for a Claude model")
            elif not is_claude and condition["cloak"] != "not_applicable":
                issues.append(f"manifest.condition.cloak {condition['cloak']!r} is invalid for a non-Claude model")
    notes = condition.get("notes", [])
    if not isinstance(notes, list) or not all(isinstance(note, str) for note in notes):
        issues.append("manifest.condition.notes is not a list of strings")
    for index, entry in enumerate(manifest["files"]):
        issues.extend(
            f"manifest.files[{index}].{key} is not a string"
            for key in ("path", "suite", "test", "haystack")
            if not isinstance(entry[key], str)
        )
    return issues


def load_package(manifest_path: Path, errors: list[str]) -> dict | None:
    """Return a verified package, or None after recording why it was rejected."""
    package_dir = manifest_path.parent
    try:
        manifest = json.loads(read_regular(safe_member(package_dir, manifest_path.name)))
    except (OSError, ValueError) as error:  # ValueError covers bytes that are not JSON text
        errors.append(f"{manifest_path}: unreadable manifest: {error}")
        return None
    missing = missing_fields(manifest)
    if missing:
        errors.append(f"{manifest_path}: missing manifest fields: {', '.join(missing)}")
        return None
    if type(manifest["schema_version"]) is not int or manifest["schema_version"] != pr.SCHEMA_VERSION:
        errors.append(f"{manifest_path}: unsupported schema_version {manifest['schema_version']!r}")
        return None
    malformed = manifest_type_issues(manifest)
    if malformed:
        errors.append(f"{manifest_path}: malformed manifest fields: {', '.join(malformed)}")
        return None
    problems = checksum_issues(package_dir, manifest)
    payloads = []
    checked_dirs: set[str] = set()
    book_hashes: dict[str, str | None] = {}
    books = [book.stem for book in rb.haystack_files()]
    expected_configs: dict[tuple[str, str, str], dict] = {}
    for entry in manifest["files"]:
        try:
            raw = read_regular(safe_member(package_dir, entry["path"], checked_dirs))
        except (OSError, ValueError) as error:
            problems.append(f"{entry['path']}: {error}")
            continue
        if len(raw) != entry["size"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            problems.append(f"{entry['path']}: size or SHA-256 does not match the manifest")
            continue
        try:
            data = json.loads(raw)
        except ValueError as error:
            problems.append(f"{entry['path']}: malformed JSON: {error}")
            continue
        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            problems.append(f"{entry['path']}: payload has no results list")
            continue
        issue = payload_issue(
            entry,
            data,
            manifest["model"]["id"],
            manifest["condition"],
            book_hashes,
            books=books,
            expected_configs=expected_configs,
        )
        if issue:
            problems.append(f"{entry['path']}: {issue}")
            continue
        # Drop response text and conversion history once validation is complete.
        payloads.append((entry, {
            "metrics": [result["metric"] for result in data["results"]],
            "provenance": api_key_and_retried_refusal_counts(data["results"]),
            "model_config": data.get("model_config"),
        }))
    if problems:
        shown = "; ".join(problems[:5])
        more = f" (+{len(problems) - 5} more)" if len(problems) > 5 else ""
        errors.append(f"{package_dir}: package rejected: {shown}{more}")
        return None
    return {
        "dir": package_dir,
        "manifest": manifest,
        "payloads": payloads,
    }


def merge_packages(packages: list[dict], errors: list[str]) -> dict:
    """Merge verified packages by logical result identity and content hash."""
    conditions: dict[tuple, dict] = {}
    for package in packages:
        key = condition_key(package["manifest"])
        state = conditions.setdefault(
            key,
            {
                "files": {},
                "conflicting_cells": set(),
                "manifests": [],
                "duplicates": 0,
            },
        )
        described = [
            {field: manifest["model"][field] for field in REQUIRED_FIELDS["model"]}
            for manifest in (package["manifest"], *state["manifests"][:1])
        ]
        if described[0] != described[-1]:
            # The chart takes a condition's name and window from one manifest, so they must agree.
            errors.append(f"{condition_label(key)}: its packages describe the model differently")
        state["manifests"].append(package["manifest"])
        for entry, data in package["payloads"]:
            identity = (entry["suite"], entry["context_length"], entry["test"], entry["haystack"])
            previous = state["files"].get(identity)
            if previous is None:
                state["files"][identity] = (entry["sha256"], data)
            elif previous[0] == entry["sha256"]:
                state["duplicates"] += 1
            else:
                state["conflicting_cells"].add((entry["suite"], entry["context_length"]))
                errors.append(
                    f"{condition_label(key)}: conflicting payloads for "
                    f"{entry['suite']} {rb.context_token(entry['context_length'])} "
                    f"{entry['test']} {entry['haystack']}"
                )
    return conditions


def case_scores(state: dict, suite: str, cases: list[str], errors: list[str], label: str) -> dict:
    """Return {length: {case: mean metric}} for cells that are complete and conflict-free."""
    books = [book.stem for book in rb.haystack_files()]
    cell_sizes = collections.Counter(
        (file_suite, length) for (file_suite, length, _, _) in state["files"]
    )
    table = {}
    for (file_suite, length), size in sorted(cell_sizes.items()):
        if file_suite != suite or (suite, length) in state["conflicting_cells"]:
            continue
        cell = f"{label}: {suite} {rb.context_token(length)}"
        if size != len(cases) * len(books):
            errors.append(f"{cell} has {size} payloads, expected {len(cases) * len(books)}; not scored")
            continue
        per_case = {}
        for case in cases:
            items = [state["files"].get((suite, length, case, book)) for book in books]
            if any(item is None for item in items):
                break
            metrics = [metric for item in items for metric in item[1]["metrics"]]
            per_case[case] = sum(metrics) / len(metrics)
        if len(per_case) != len(cases):
            errors.append(f"{cell} does not match the expected cases; not scored")
            continue
        table[length] = per_case
    return table


def score_table(per_case_by_length: dict, errors: list[str], label: str, suite: str) -> dict | None:
    cell = f"{label}: {suite}"
    if not per_case_by_length:
        return None
    per_length = {
        length: sum(per_case.values()) / len(per_case)
        for length, per_case in sorted(per_case_by_length.items())
    }
    base_lengths = list(rb.BASE_LENGTHS)
    missing = [rb.context_token(length) for length in base_lengths if length not in per_case_by_length]
    if missing:
        errors.append(f"{cell} lacks base length {', '.join(missing)}; not scored")
        return None
    cases = per_case_by_length[base_lengths[0]].keys()
    base = calculate_base_score(
        {
            case: {length: per_case_by_length[length][case] for length in base_lengths}
            for case in cases
        },
        base_lengths,
    )
    return {
        "base": base,
        "threshold": base * EFFECTIVE_LENGTH_RATIO,
        "effective": rb.suite_effective_length(suite, per_length, base),
        "per_length": per_length,
    }


def _project_hard(full: dict, hard_cases: list[str], errors: list[str], label: str) -> dict | None:
    hard_grid = rb.suite_lengths("hard_regular")
    return score_table(
        {
            length: {case: per_case[case] for case in hard_cases}
            for length, per_case in full.items()
            if length in hard_grid
        },
        errors,
        label, "hard_regular",
    )


def score_conditions(conditions: dict, errors: list[str]) -> dict:
    full_cases = rb.expanded_case_names(rb.suite_dataset("full_regular"))
    invariant = rb.hard_subset_invariant()
    if not invariant["ok"]:
        errors.append("hard/regular subset invariant failed: " + "; ".join(invariant["mismatches"]))
    hard_cases = rb.expanded_case_names(rb.suite_dataset("hard_regular"))
    cot_cases = rb.expanded_case_names(rb.suite_dataset("hard_cot"))
    scored = {}
    for key, state in sorted(conditions.items()):
        label = condition_label(key)
        full = case_scores(state, "full_regular", full_cases, errors, label)
        scored[key] = {
            "full_regular": score_table(full, errors, label, "full_regular"),
            # Scored from the full_regular payloads, whose errors are already reported.
            "hard_regular": _project_hard(full, hard_cases, [], label) if invariant["ok"] else None,
            "hard_cot": score_table(
                case_scores(state, "hard_cot", cot_cases, errors, label), errors, label, "hard_cot"
            ),
            "state": state,
        }
    return scored


def score_cell(table: dict | None, length: int) -> str:
    if table is None or length not in table["per_length"]:
        return "--"
    return f"{table['per_length'][length] * 100:.1f}"


def main_rows(scored: dict, suite: str) -> list[str]:
    rows = []
    for key, scores in scored.items():
        table = scores[suite]
        if table is None:
            continue
        base = f"{table['base'] * 100:.1f} ({table['threshold'] * 100:.1f})"
        cells = "  ".join(score_cell(table, length) for length in MAIN_LENGTHS)
        rows.append(f"{condition_label(key)}  N/A  {table['effective']}  {base}  {cells}")
    return rows


def _provenance_totals(state: dict) -> tuple[int, int]:
    """Count deduplicated API-key and retried-refusal placements across a condition's payloads."""
    api_key = retried = 0
    for _sha, data in state["files"].values():
        a, r = data["provenance"]
        api_key += a
        retried += r
    return api_key, retried


def condition_notes(scored: dict) -> list[str]:
    lines = []
    for key, scores in scored.items():
        state = scores["state"]
        notes = []
        if key[3] == "on":
            notes.append("cloak on: CLIProxy prepends the Claude Code client identity")
        # Counted from the deduplicated payloads, so a package loaded twice counts once.
        api_key, retried_refusals = _provenance_totals(state)
        if api_key:
            notes.append(f"{api_key} placements answered through an API-key continuation")
        if retried_refusals:
            notes.append(f"{retried_refusals} placements answered on a retry after a provider refusal")
        for manifest in state["manifests"]:
            notes.extend(manifest["condition"].get("notes", []))
        if state["duplicates"]:
            notes.append(f"{state['duplicates']} identical duplicate payloads counted once")
        for note in dict.fromkeys(notes):
            lines.append(f"{condition_label(key)}: {note}")
    return lines


def render(scored: dict) -> list[list[str]]:
    header = "Models  Claimed Length  Effective Length  Base Score (x0.85: Thr.)  " + "  ".join(
        MAIN_LABELS
    )
    sections = [
        [
            "RESULTS",
            "",
            header,
            *main_rows(scored, "full_regular"),
            "",
            "Base score: per question-needle pair, the best of the 250, 500, and 1K scores",
            "(each averaged over 5 haystacks), averaged over all pairs. Effective length: the",
            "largest tested length (1K or more) scoring at least 85% of the base score.",
            "Lengths of 64K and above use 11 placements instead of 26.",
        ]
    ]
    hard_rows = []
    for key, scores in scored.items():
        table = scores["hard_regular"]
        if table is None:
            continue
        cells = "  ".join(score_cell(table, length) for length in HARD_LENGTHS)
        hard_rows.append(f"{condition_label(key)}  {table['base'] * 100:.1f}  {cells}")
    sections.append(
        [
            "",
            "",
            "NoLiMa-Hard Results",
            "",
            "Models  Base Score  " + "  ".join(HARD_LABELS),
            *hard_rows,
            "",
            "Projected from the full regular results onto the 10 NoLiMa-Hard question-needle pairs.",
        ]
    )
    sections.append(
        [
            "",
            "",
            "Results with Chain-of-Thought (CoT)",
            "",
            header,
            *main_rows(scored, "hard_cot"),
            "",
            "NoLiMa-Hard question-needle pairs with the CoT prompt, scored on the last line.",
        ]
    )
    notes = condition_notes(scored)
    if notes:
        sections.append(["", "", "Condition notes", "", *notes])
    return sections


def claimed_length(context_window: int) -> str:
    if context_window % 2**20 == 0:
        return f"{context_window // 2**20}M"
    if context_window >= 1_000_000:
        return f"{context_window / 1_000_000:g}M"
    return f"{context_window // 1000}K"


def chart_cell(table: dict | None, length: int, *, underline: bool = True) -> str:
    """Mark a score as the README does: underlined above threshold, italic below half of base."""
    text = score_cell(table, length)
    if text == "--" or table["base"] is None:
        return text
    value = table["per_length"][length]
    if not reaches(value, 0.5 * table["base"]):
        return f"*{text}*"
    return f"<ins>{text}</ins>" if underline and reaches(value, table["threshold"]) else text


def hard_row(label: str, table: dict) -> str:
    cells = (chart_cell(table, length, underline=False) for length in CHART_HARD_LENGTHS)
    return f"| {label} | {table['base'] * 100:.1f} | {' | '.join(cells)} |"


def cloak_mark(manifest: dict) -> str:
    """Return the mark that tells a cloak-on condition from the same model's cloak-off one."""
    return " (cloak on)" if manifest["condition"]["cloak"] == "on" else ""


def chart_rows(scored: dict) -> dict[str, list[str]]:
    """Return each condition's main row and its NoLiMa-Hard group, laid out like Llama 3.3 70B."""
    rows = {"main": [], "hard": []}
    for key, scores in scored.items():
        manifest = scores["state"]["manifests"][-1]
        model = manifest["model"]
        name = model["display_name"]
        marks = (" †" if rb.requires_reasoning(key[0]) else "") + cloak_mark(manifest)
        main, hard, cot = scores["full_regular"], scores["hard_regular"], scores["hard_cot"]
        if main is not None:
            cells = (chart_cell(main, length) for length in MAIN_LENGTHS)
            rows["main"].append(
                f"| {name}{marks} 🆕 | {claimed_length(model['context_window'])} | "
                f"{main['effective']} | {main['base'] * 100:.1f} ({main['threshold'] * 100:.1f}) | "
                f"{' | '.join(cells)} |"
            )
        group = []
        if hard is not None:
            group.append(hard_row("- w/o CoT", hard))
        if cot is not None:
            group.append(hard_row("- w/ CoT", cot))
        if group:
            empty = "     |" * (len(CHART_HARD_LENGTHS) + 1)
            rows["hard"] += [f"| **{name}**{marks} 🆕 |{empty}", *group]
    return rows


def run_settings(state: dict, suite: str) -> str:
    """Describe the output limit and reasoning controls of a suite's runs."""
    controls = ("effort", "thinking_mode", "thinking_budget", "thinking_level", "max_tokens")
    # Every distinct set, since the output limit is not part of a result's identity.
    distinct = {}
    for (file_suite, *_), (_sha, data) in state["files"].items():
        if file_suite != suite:
            continue
        config = data.get("model_config")
        config = config if isinstance(config, dict) else {}
        settings = ", ".join(f"{key}={config[key]}" for key in controls if key in config)
        distinct[settings or "not recorded"] = None
    return " | ".join(distinct) or "not recorded"


def chart_body(scores: dict) -> list[str]:
    """Return a pull-request block in the format of the repository's earlier result PRs."""
    state = scores["state"]
    manifest = state["manifests"][-1]
    name = manifest["model"]["display_name"] + cloak_mark(manifest)
    main, hard, cot = scores["full_regular"], scores["hard_regular"], scores["hard_cot"]

    def by_length(table: dict) -> list[str]:
        return [
            f"{rb.context_token(length).upper()}: {score * 100:.1f}%"
            for length, score in sorted(table["per_length"].items())
            if length >= 1000
        ]

    lines = [
        f"Tested {name} up to {rb.context_token(max(main['per_length'])).upper()} (regular)"
        + (f" and {rb.context_token(max(cot['per_length'])).upper()} (CoT)" if cot else ""),
        "",
        f"Regular: {run_settings(state, 'full_regular')}",
        f"CoT: {run_settings(state, 'hard_cot')}",
        "",
        name,
        f"Base: {main['base'] * 100:.1f}% ({main['threshold'] * 100:.1f}%)",
        *by_length(main),
        f"Effective length: {main['effective']}",
    ]
    if hard is not None:
        lines += [
            "",
            f"NoLiMa-Hard, projected from the regular results: base {hard['base'] * 100:.1f}%",
            *by_length(hard),
        ]
    if cot is not None:
        lines += [
            "",
            f"NoLiMa-Hard with CoT: base {cot['base'] * 100:.1f}% ({cot['threshold'] * 100:.1f}%)",
            *by_length(cot),
            f"Effective length: {cot['effective']}",
        ]
    # Counted from the deduplicated payloads, as the condition notes are.
    api_key, retried = _provenance_totals(state)
    if retried:
        lines += ["", f"Provider refusals: {retried} placements were answered on a retry after a provider refusal."]
    if api_key:
        lines += ["", f"API-key continuation: {api_key} placements were answered through an API key."]
    notes = dict.fromkeys(
        note for manifest in state["manifests"] for note in manifest["condition"].get("notes", [])
    )
    if notes:
        lines += ["", *(f"Note: {note}" for note in notes)]
    packages = dict.fromkeys(item["package"] for item in state["manifests"])
    lines += ["", "Result files:"]
    lines.extend(f"[{package}.zip](ATTACH_THE_ZIP_HERE)" for package in packages)
    return lines


def render_chart(scored: dict, date: str) -> list[str]:
    rows = chart_rows(scored)
    names = [
        manifest["model"]["display_name"] + cloak_mark(manifest)
        for scores in scored.values()
        if scores["full_regular"] is not None and (manifest := scores["state"]["manifests"][-1])
    ]
    lines = [
        "Main table", *rows["main"], "",
        "NoLiMa-Hard table", *rows["hard"], "",
        "Updates", f"- [{date}]: Added evaluation results on {', '.join(names)}.", "",
    ]
    for scores in scored.values():
        if scores["full_regular"] is not None:
            lines += ["Pull request", *chart_body(scores), ""]
    return lines


def live_progress(roots: list[Path]) -> list[str]:
    """Describe incomplete and checkpointed cells in live results roots."""
    lines = []
    for root in roots:
        root = root.expanduser()
        base = root / PROFILE / TRANSPORT
        if not base.is_dir():
            # An older layout would otherwise read as a root with nothing in progress.
            raise RuntimeError(f"{root} has no {PROFILE}/{TRANSPORT} results to report on")
        # Symlinked model directories are aliases of a real tree; skip them so
        # nothing is counted twice.
        names = {
            path.name
            for mode in ("regular", "cot")
            if (base / mode).is_dir()
            for path in (base / mode).iterdir()
            if path.is_dir() and not path.is_symlink() and any(path.rglob("*.json"))
        }
        for model in sorted(names):
            if model not in rb.MODEL_VARIANTS:
                lines.append(f"{root.name}/{PROFILE}: unrecognized model directory {model}")
                continue
            cells = pr.survey_cells(root, model)
            for suite, by_length in cells.items():
                not_started = []
                for length, cell in by_length.items():
                    counts = cell["counts"]
                    total = sum(counts.values())
                    if cell["complete"]:
                        continue
                    if counts.get("missing", 0) == total:
                        if length <= pr.REQUIRED_MAX_LENGTH:
                            not_started.append(rb.context_token(length))
                        continue
                    detail = f"{counts.get('canonical', 0)}/{total} complete"
                    if counts.get("partial"):
                        detail += (
                            f", {counts['partial']} checkpoints "
                            f"({cell['partial_placements']} placements)"
                        )
                    invalid = sum(counts.get(kind, 0) for kind in INVALID_KINDS)
                    if invalid:
                        detail += f", {invalid} invalid"
                    lines.append(
                        f"{root.name}/{PROFILE} {model} {suite} "
                        f"{rb.context_token(length)}: {detail}"
                    )
                    # This block is pasted elsewhere, so it names the file and kind, not what is in it.
                    lines.extend(f"    {issue}" for issue in cell["invalid_files"][:5])
                if not_started:
                    lines.append(
                        f"{root.name}/{PROFILE} {model} {suite}: not started at "
                        + ", ".join(not_started)
                    )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--packages",
        type=Path,
        nargs="+",
        default=[],
        help="package directories, or directories containing packages",
    )
    parser.add_argument(
        "--live-root",
        type=Path,
        nargs="+",
        default=[],
        help="live results roots to report in-progress coverage for",
    )
    parser.add_argument(
        "--chart",
        action="store_true",
        help="print Markdown rows for the README tables and a pull-request block",
    )
    parser.add_argument("--date", help="date for the --chart Updates line; defaults to today")
    args = parser.parse_args(argv)
    if not args.packages and not args.live_root:
        parser.error("pass --packages, --live-root, or both")
    if args.chart and (args.live_root or not args.packages):
        parser.error("--chart takes --packages and cannot be combined with --live-root")

    errors: list[str] = []
    try:
        packages = [
            package
            for manifest in find_manifests(args.packages, errors)
            if (package := load_package(manifest, errors)) is not None
        ]
        scored = score_conditions(merge_packages(packages, errors), errors)
        if args.chart:
            archives = {}
            for package in packages:
                manifest = package["manifest"]
                name = manifest["package"]
                if archives.setdefault(name, manifest) != manifest:
                    errors.append(f"Distinct archives share {name}.zip. Use unique package names.")
            # The chart reads each model's reasoning mark from the registry.
            errors.extend(
                f"{model} is not in the model registry, which --chart needs"
                for model in dict.fromkeys(key[0] for key in scored)
                if model not in rb.MODEL_VARIANTS
            )
            # Every table and block of the chart starts from a condition's regular results.
            errors.extend(
                f"{condition_label(key)} has no scored full_regular results, which --chart needs"
                for key, scores in scored.items()
                if scores["full_regular"] is None
            )
            for key, scores in scored.items():
                for suite in pr.PACKAGE_SUITES:
                    lengths = (scores[suite] or {}).get("per_length", {})
                    missing = [rb.context_token(n) for n in pr.required_lengths(suite) if n not in lengths]
                    if missing:
                        errors.append(f"{condition_label(key)} lacks {suite} lengths {', '.join(missing)} for --chart")
        sections = render(scored) if packages and not args.chart else []
        progress = live_progress(args.live_root)
    except (RuntimeError, OSError, json.JSONDecodeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    if args.live_root:
        sections.append(
            [
                "",
                "",
                "In progress (not scored)",
                "",
                *(progress or ["No incomplete or checkpointed cells."]),
            ]
        )
    for section in sections:
        for line in section:
            print(f"> {line}" if line.strip() else ">")
    if args.chart and packages and not errors:
        print("\n".join(render_chart(scored, args.date or dt.date.today().isoformat())))
    for error in errors:
        print(f"ERROR {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
