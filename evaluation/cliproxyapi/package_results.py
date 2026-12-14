"""Export complete NoLiMa benchmark results into model-oriented result packages.

A package holds one model under one evaluation condition. It mirrors the upstream
``results_<model>/CL<length>/<test>/<eval_name>.json`` folders with a
``regular``/``cot`` split, and adds ``manifest.json`` and ``SHA256SUMS``. Result
payloads are copied byte for byte; the export never moves, rewrites, or deletes
anything in the results root.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import fcntl
import hashlib
import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

from . import run_benchmark as rb
from .benchmark_common import (
    read_regular,
    INVALID_KINDS,
    PROFILE,
    TRANSPORT,
    api_key_and_retried_refusal_counts,
    file_sha256,
    json_bytes,
)

SCHEMA_VERSION = 1
MANIFEST_NAME = "manifest.json"
CHECKSUM_NAME = "SHA256SUMS"
EXPORT_LOCK_NAME = ".export.lock"
# A file name may take 255 bytes, and a payload is written through ".<name>.<8 characters>.tmp".
MAX_PAYLOAD_NAME_BYTES = 255 - len("..12345678.tmp")
# Beside the packages, so a replaced manifest or checksum file is kept but not exported.
REPLACED_DIR_NAME = ".replaced"
PACKAGE_SUITES = ("full_regular", "hard_cot")
# A model is packaged only when both suites are complete through this length;
# longer lengths join cell by cell once every file in the cell is canonical.
REQUIRED_MAX_LENGTH = 32000
COMPLETENESS_RULE = (
    "full_regular and hard_cot canonical for every length through 32K; "
    "longer lengths included only when every file in the cell is canonical"
)
CONDITIONS = {
    "cloak_off": "off",
    "cloak_on": "on",
    "not_applicable": "not_applicable",
}


class PackageError(RuntimeError):
    pass


def package_name(model: str, condition: str) -> str:
    name = f"results_{model}_{PROFILE}_{TRANSPORT}"
    return f"{name}_cloak_on" if condition == "cloak_on" else name


def validate_condition(model: str, condition: str) -> None:
    claude = rb.MODEL_VARIANTS[model]["api_provider"] == "cliproxy-anthropic"
    if claude and condition == "not_applicable":
        raise PackageError(f"{model} is a Claude model; pass --condition cloak_on or cloak_off")
    if not claude and condition != "not_applicable":
        raise PackageError(f"{model} is not a Claude model; pass --condition not_applicable")


def model_lengths(model: str, suite: str) -> tuple[int, ...]:
    return rb.fitting_lengths(model, rb.suite_lengths(suite))


def survey_cells(
    results_root: Path, model: str, condition: str | None = None
) -> dict[str, dict[int, dict]]:
    """Classify every expected result file per (suite, length) cell.

    With a condition, Claude results count only under its cloak.
    """
    cloak = CONDITIONS.get(condition, "not_applicable")
    cells: dict[str, dict[int, dict]] = {}
    for suite in PACKAGE_SUITES:
        cells[suite] = {}
        for length in model_lengths(model, suite):
            job = {"model": model, "suite": suite, "length": length}
            if cloak != "not_applicable":
                job["cloak"] = cloak
            paths = rb.expected_files(job, results_root)
            counts: collections.Counter = collections.Counter()
            partial_placements = 0
            issues = []
            invalid_files = []
            for path in paths:
                kind, file_issues, placements = rb.classify_result(path, job)
                counts[kind] += 1
                if kind == "partial":
                    partial_placements += placements
                if kind in INVALID_KINDS:
                    relative = path.relative_to(results_root).as_posix()
                    issues.append(f"{relative}: {kind}: {'; '.join(file_issues)}")
                    invalid_files.append(f"{relative}: {kind}")
            cells[suite][length] = {
                "paths": paths,
                "job": job,
                "counts": dict(sorted(counts.items())),
                "partial_placements": partial_placements,
                "issues": issues,
                "invalid_files": invalid_files,
                "complete": counts["canonical"] == len(paths),
            }
    return cells


def required_lengths(suite: str) -> list[int]:
    return [length for length in rb.suite_lengths(suite) if length <= REQUIRED_MAX_LENGTH]


def check_completeness_bar(model: str, cells: dict) -> None:
    problems = []
    for suite in PACKAGE_SUITES:
        for length in required_lengths(suite):
            cell = cells[suite].get(length)
            if cell is None:
                problems.append(f"{suite} {rb.context_token(length)}: exceeds context window")
            elif not cell["complete"]:
                problems.append(f"{suite} {rb.context_token(length)}: {cell['counts']}")
    if problems:
        raise PackageError(
            f"{model} does not meet the completeness bar ({COMPLETENESS_RULE}): "
            + "; ".join(problems)
        )


def recorded_cloaks(data: dict) -> set:
    """Return the cloak default a payload records, as a set; a non-Claude payload records none."""
    config = data.get("model_config")
    if isinstance(config, dict) and "client_cloak_default" in config:
        cloak = config["client_cloak_default"]
        # Only a string can match a condition; anything else is kept as its text so it compares.
        return {cloak if isinstance(cloak, str) else repr(cloak)}
    return set()


def plan_payloads(results_root: Path, cells: dict, condition: str) -> list[dict]:
    """Plan every payload of the complete cells; each must record the condition's cloak."""
    expected = set() if condition == "not_applicable" else {CONDITIONS[condition]}
    mismatched = []
    entries = []
    seen: dict[str, str] = {}
    for suite in PACKAGE_SUITES:
        prompt_mode = rb.SUITES[suite]["prompt_mode"]
        for length, cell in cells[suite].items():
            if not cell["complete"]:
                continue
            for source in cell["paths"]:
                raw = read_regular(source)
                data = json.loads(raw)
                # The source can change after the completeness survey. Validate the
                # exact bytes whose digest will guard publication.
                kind, issues, *_ = rb.classify_data(source, cell["job"], data)
                if kind != "canonical":
                    raise PackageError(f"{source} changed after the survey: {kind}: {'; '.join(issues)}")
                source_name = source.relative_to(results_root).as_posix()
                eval_name = rb.safe_result_component(data.get("eval_name"), "eval name")
                file_name = f"{eval_name}.json"
                # SHA256SUMS lists one path per line, so the name must stay on one.
                if not eval_name.isprintable() or len(file_name.encode("utf-8")) > MAX_PAYLOAD_NAME_BYTES:
                    raise PackageError(f"{source_name} records an eval name that cannot name a package file")
                case = source.parent.name
                relative = Path(prompt_mode, rb.context_label(length), case, file_name)
                key = relative.as_posix()
                if key in seen:
                    raise PackageError(
                        f"{source_name} and {seen[key]} both map to package path {key}"
                    )
                seen[key] = source_name
                if recorded_cloaks(data) != expected:
                    mismatched.append(source_name)
                results = data["results"]
                api_key, retried_refusals = api_key_and_retried_refusal_counts(results)
                entries.append(
                    {
                        "path": key,
                        "source": source_name,
                        "suite": suite,
                        "context_length": length,
                        "test": case,
                        "haystack": source.stem,
                        "placements": len(results),
                        "size": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "payload_model_name": data.get("model_name"),
                        "retried_refusals": retried_refusals,
                        "api_key_placements": api_key,
                    }
                )
    if mismatched:
        wanted = f"cloak default {CONDITIONS[condition]}" if expected else "no cloak default"
        raise PackageError(
            f"--condition {condition} needs every payload to record {wanted}; "
            f"{len(mismatched)} payloads do not, such as {mismatched[0]}"
        )
    return entries


def harness_revision() -> dict:
    def git(*args: str) -> str | None:
        try:
            completed = subprocess.run(
                ["git", "-C", str(rb.REPO_DIR), *args],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        return completed.stdout.strip() if completed.returncode == 0 else None

    def bytecode_cache(line: str) -> bool:
        # Python writes these while the harness runs; they say nothing about the code.
        return line.startswith("?? ") and ("__pycache__/" in line or line.endswith(".pyc"))

    commit = git("rev-parse", "HEAD")
    status = git(
        "status", "--porcelain", "--untracked-files=all", "--",
        "evaluation", "requirements.txt", "requirements-vllm.txt",
    )
    return {
        "tool": "evaluation/cliproxyapi/package_results.py",
        "harness_commit": commit,
        "harness_dirty": None
        if status is None
        else any(not bytecode_cache(line) for line in status.splitlines()),
    }


def build_manifest(
    *,
    name: str,
    results_root: Path,
    model: str,
    condition: str,
    notes: list[str],
    cells: dict,
    entries: list[dict],
) -> dict:
    spec = rb.MODEL_VARIANTS[model]
    complete = {
        suite: [length for length, cell in cells[suite].items() if cell["complete"]]
        for suite in PACKAGE_SUITES
    }
    excluded = {
        suite: [
            {
                "context_length": length,
                "counts": cell["counts"],
                "partial_placements": cell["partial_placements"],
                # The file and its kind only: the messages can quote stored provider errors
                # and local paths, and stay in the terminal report.
                "issues": cell["invalid_files"],
            }
            for length, cell in cells[suite].items()
            if not cell["complete"]
        ]
        for suite in PACKAGE_SUITES
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "package": name,
        "exported_by": harness_revision(),
        "model": {
            "id": model,
            "display_name": spec["display_name"],
            "api_provider": spec["api_provider"],
            "proxy_alias": spec["model"],
            "context_window": spec["context_window"],
            "payload_model_names": sorted(
                {entry["payload_model_name"] for entry in entries if entry["payload_model_name"]}
            ),
        },
        "condition": {
            "profile": PROFILE,
            "transport": TRANSPORT,
            "cloak": CONDITIONS[condition],
            "api_key_placements": sum(entry["api_key_placements"] for entry in entries),
            "retried_refusal_placements": sum(entry["retried_refusals"] for entry in entries),
            "notes": notes,
        },
        "source": {"results_root": results_root.name, "profile_dir": PROFILE},
        "completeness": {
            "rule": COMPLETENESS_RULE,
            "complete_lengths": complete,
            "excluded_cells": excluded,
        },
        "totals": {
            "files": len(entries),
            "bytes": sum(entry["size"] for entry in entries),
            "placements": sum(entry["placements"] for entry in entries),
        },
        "files": entries,
    }


def _existing_file_state(path: Path) -> str:
    if path.is_symlink():
        return "conflict"
    if not path.exists():
        return "new"
    return "file" if path.is_file() else "conflict"


def destination_state(path: Path, sha256: str) -> str:
    state = _existing_file_state(path)
    if state != "file":
        return state
    return "unchanged" if file_sha256(path) == sha256 else "conflict"


def _inspect_generated(path: Path, raw: bytes) -> tuple[str, str | None]:
    state = _existing_file_state(path)
    if state != "file":
        return state, None
    existing = read_regular(path)
    return ("unchanged" if existing == raw else "update"), hashlib.sha256(existing).hexdigest()


def generated_state(path: Path, raw: bytes) -> str:
    return _inspect_generated(path, raw)[0]


def existing_sha256(path: Path) -> str | None:
    return file_sha256(path) if _existing_file_state(path) == "file" else None


def _verify_package_confinement(
    package_dir: Path,
    package_root: Path,
    results_root: Path,
    relative_paths=(),
) -> None:
    resolved_results = results_root.resolve()
    if package_root.is_relative_to(resolved_results):
        raise PackageError(f"{package_dir} must not lead into the results root")
    if package_dir.is_symlink() or package_dir.resolve() != package_root:
        if package_dir.resolve().is_relative_to(resolved_results):
            raise PackageError(f"{package_dir} must not lead into the results root")
        raise PackageError(f"{package_dir} is reached through a link; nothing written")
    # A link below the package directory would send payloads somewhere else.
    for parent in sorted({Path(relative).parent for relative in relative_paths}):
        current = package_dir
        for part in parent.parts:
            current = current / part
            if current.is_symlink():
                raise PackageError(f"{package_dir / parent} is reached through a link; nothing written")
        if (package_dir / parent).resolve() != package_root / parent:
            raise PackageError(f"{package_dir / parent} is reached through a link; nothing written")


def prepare_package(
    results_root: Path,
    model: str,
    condition: str,
    notes: list[str],
    output_dir: Path,
) -> dict:
    """Build the full export plan for one model without writing anything."""
    validate_condition(model, condition)
    # Hard is scored from the regular payloads, which holds only while its cases are theirs.
    invariant = rb.hard_subset_invariant()
    if not invariant["ok"]:
        raise PackageError(
            "hard/regular subset invariant failed: " + "; ".join(invariant["mismatches"])
        )
    cells = survey_cells(results_root, model, condition)
    check_completeness_bar(model, cells)
    entries = plan_payloads(results_root, cells, condition)
    name = package_name(model, condition)
    package_dir = output_dir / name
    package_root = output_dir.resolve() / name
    _verify_package_confinement(
        package_dir, package_root, results_root, (entry["path"] for entry in entries)
    )
    manifest = build_manifest(
        name=name,
        results_root=results_root,
        model=model,
        condition=condition,
        notes=notes,
        cells=cells,
        entries=entries,
    )
    manifest_raw = json_bytes(manifest)
    checksums = [(entry["sha256"], entry["path"]) for entry in entries]
    checksums.append((hashlib.sha256(manifest_raw).hexdigest(), MANIFEST_NAME))
    checksum_raw = "".join(
        f"{digest}  {path}\n" for digest, path in sorted(checksums, key=lambda item: item[1])
    ).encode("utf-8")
    generated = {
        MANIFEST_NAME: manifest_raw,
        CHECKSUM_NAME: checksum_raw,
    }

    states = collections.Counter()
    conflicts = []
    for entry in entries:
        state = destination_state(package_dir / entry["path"], entry["sha256"])
        states[state] += 1
        if state == "conflict":
            conflicts.append(entry["path"])
    generated_states = {}
    generated_before = {}
    for relative, raw in generated.items():
        state, before = _inspect_generated(package_dir / relative, raw)
        generated_states[relative] = state
        generated_before[relative] = before
        if state == "conflict":
            conflicts.append(relative)
    expected = {entry["path"] for entry in entries} | set(generated)
    unexpected = []
    if package_dir.is_dir():
        for path in sorted(package_dir.rglob("*")):
            if path.is_symlink() or path.is_file():
                relative = path.relative_to(package_dir).as_posix()
                if relative not in expected:
                    unexpected.append(relative)
    return {
        "name": name,
        "package_dir": package_dir,
        "package_root": package_root,
        "results_root": results_root,
        "cells": cells,
        "entries": entries,
        "generated": generated,
        "payload_states": states,
        "generated_states": generated_states,
        "generated_before": generated_before,
        "conflicts": conflicts,
        "unexpected": unexpected,
    }


def _open_dir_nofollow(path: Path) -> int:
    try:
        return os.open(os.fspath(path), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        raise PackageError(f"{path} is reached through a link; nothing written") from None


@contextlib.contextmanager
def _ensure_confined_dir(root_fd: int, relative: Path, display_root: Path):
    """Walk or create relative directory parts under root_fd with O_NOFOLLOW at every step."""
    current_fd = os.dup(root_fd)
    try:
        for part in relative.parts:
            if part in ("", "."):
                continue
            if part == "..":
                raise PackageError(f"{display_root / relative} escapes the package directory")
            try:
                os.mkdir(part, 0o755, dir_fd=current_fd)
            except FileExistsError:
                pass
            try:
                next_fd = os.open(
                    part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current_fd
                )
            except OSError:
                raise PackageError(
                    f"{display_root / relative} is reached through a link; nothing written"
                ) from None
            os.close(current_fd)
            current_fd = next_fd
        yield current_fd
    finally:
        os.close(current_fd)


def _fd_sha256(dir_fd: int, name: str) -> str:
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    with os.fdopen(fd, "rb") as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            raise PackageError(f"{name} is not a regular file")
        return hashlib.file_digest(file, "sha256").hexdigest()


def _atomic_write_exclusive_in_dir(dir_fd: int, name: str, raw: bytes, mode: int = 0o644) -> None:
    """Stage, fsync, fchmod, and exclusively link name inside an already-opened directory fd."""
    tmp_name = f".{name}.{os.urandom(4).hex()}.tmp"
    fd = os.open(
        tmp_name,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
        0o600,
        dir_fd=dir_fd,
    )
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())
            os.fchmod(file.fileno(), mode)
        os.link(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        os.unlink(tmp_name, dir_fd=dir_fd)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name, dir_fd=dir_fd)
        raise


def apply_package(plan: dict, *, check_writers=None) -> int:
    """Copy new payloads, then write the manifest and checksums, keeping the ones they replace."""
    if plan["conflicts"] or plan["unexpected"]:
        raise PackageError(f"{plan['name']} has conflicting or unexpected files; nothing written")
    package_dir = plan["package_dir"]
    package_root = plan.get("package_root") or (package_dir.parent.resolve() / package_dir.name)
    _verify_package_confinement(
        package_dir,
        package_root,
        plan["results_root"],
        (entry["path"] for entry in plan["entries"]),
    )
    # Recheck every destination before the first write, so a file changed since planning,
    # by a user or another export, is refused rather than replaced.
    changed = [
        entry["path"]
        for entry in plan["entries"]
        if destination_state(package_dir / entry["path"], entry["sha256"]) == "conflict"
    ]
    changed += [
        relative
        for relative, raw in plan["generated"].items()
        if _existing_file_state(package_dir / relative) == "conflict"
        or existing_sha256(package_dir / relative)
        not in (plan["generated_before"][relative], hashlib.sha256(raw).hexdigest())
    ]
    if changed:
        raise PackageError(f"{plan['name']} changed after planning: {', '.join(changed)}; nothing written")
    if check_writers is not None and (started := check_writers()):
        raise PackageError(f"Benchmark writers started during the export: {started}; nothing written")
    output_dir = package_root.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    with contextlib.ExitStack() as stack:
        out_fd = _open_dir_nofollow(output_dir)
        stack.callback(os.close, out_fd)
        pkg_fd = stack.enter_context(
            _ensure_confined_dir(out_fd, Path(package_dir.name), output_dir)
        )
        kept_fd: int | None = None
        for entry in plan["entries"]:
            destination = package_dir / entry["path"]
            state = destination_state(destination, entry["sha256"])
            if state == "unchanged":
                continue
            if state == "conflict":
                raise PackageError(f"{entry['path']} changed during export; it was not replaced")
            raw = read_regular(plan["results_root"] / entry["source"])
            if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise PackageError(f"{entry['source']} changed during export")
            rel_path = Path(entry["path"])
            with _ensure_confined_dir(pkg_fd, rel_path.parent, package_dir) as leaf_fd:
                # A payload is only ever added: a file that appears meanwhile is refused, not replaced.
                try:
                    _atomic_write_exclusive_in_dir(leaf_fd, rel_path.name, raw, mode=0o644)
                except FileExistsError:
                    try:
                        same = _fd_sha256(leaf_fd, rel_path.name) == entry["sha256"]
                    except (OSError, PackageError):
                        same = False
                    if not same:
                        raise PackageError(
                            f"{entry['path']} appeared during export; it was not replaced"
                        ) from None
                    continue
            written += 1
        if check_writers is not None and (started := check_writers()):
            raise PackageError(
                f"Benchmark writers started during the export: {started}; metadata not published"
            )
        # Manifest before checksums: SHA256SUMS covers the manifest too.
        for relative in (MANIFEST_NAME, CHECKSUM_NAME):
            raw = plan["generated"][relative]
            destination = package_dir / relative
            try:
                st = os.stat(relative, dir_fd=pkg_fd, follow_symlinks=False)
            except FileNotFoundError:
                st = None
            if st is not None and stat.S_ISLNK(st.st_mode):
                raise PackageError(f"{relative} is reached through a link; nothing written")
            if generated_state(destination, raw) == "unchanged":
                continue
            before = plan["generated_before"][relative]
            if before is not None and "replaced_dir" not in plan:
                replaced_path, kept_fd = _new_replaced_dir_in_fd(out_fd, package_dir)
                stack.callback(os.close, kept_fd)
                plan["replaced_dir"] = replaced_path
            replace_generated(
                destination,
                raw,
                before,
                plan.get("replaced_dir"),
                pkg_fd=pkg_fd,
                kept_fd=kept_fd,
            )
            written += 1
    return written


def _new_replaced_dir_in_fd(out_fd: int, package_dir: Path) -> tuple[Path, int]:
    """Create and open a fresh .replaced/<package>/<stamp>-* directory under out_fd with O_NOFOLLOW."""
    rel_parent = Path(REPLACED_DIR_NAME) / package_dir.name
    with _ensure_confined_dir(out_fd, rel_parent, package_dir.parent) as parent_fd:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        for _ in range(16):
            leaf = f"{stamp}-{os.urandom(4).hex()}"
            try:
                os.mkdir(leaf, 0o700, dir_fd=parent_fd)
            except FileExistsError:
                continue
            kept_fd = os.open(leaf, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
            return package_dir.parent / rel_parent / leaf, kept_fd
    raise PackageError(f"Could not create replaced metadata directory for {package_dir.name}")


def replace_generated(
    destination: Path,
    raw: bytes,
    before: str | None,
    replaced_dir: Path | None,
    *,
    pkg_fd: int,
    kept_fd: int | None,
) -> None:
    """Publish raw at destination only if it still holds the bytes planned over.

    The current file is moved into replaced_dir and never deleted, so a write made meanwhile,
    even through a descriptor opened earlier, lands in the kept file or in a new one that
    stops the export.
    """
    name = destination.name
    kept = None
    if before is not None:
        try:
            st = os.stat(name, dir_fd=pkg_fd, follow_symlinks=False)
        except FileNotFoundError:
            raise PackageError(f"{name} was removed during export") from None
        if stat.S_ISLNK(st.st_mode):
            raise PackageError(f"{name} is reached through a link; nothing written")
        kept = replaced_dir / name
        try:
            os.rename(name, name, src_dir_fd=pkg_fd, dst_dir_fd=kept_fd)
        except FileNotFoundError:
            raise PackageError(f"{name} was removed during export") from None
        if _fd_sha256(kept_fd, name) != before:
            with contextlib.suppress(FileExistsError):
                os.link(name, name, src_dir_fd=kept_fd, dst_dir_fd=pkg_fd)
            raise PackageError(
                f"{name} changed during export; it was not replaced, and it is kept as {kept}"
            )
    try:
        _atomic_write_exclusive_in_dir(pkg_fd, name, raw, mode=0o644)
    except FileExistsError:
        note = f"; the earlier file is kept as {kept}" if kept else ""
        raise PackageError(f"{name} appeared during export; it was not replaced{note}") from None
    if kept is not None and _fd_sha256(kept_fd, name) != before:
        raise PackageError(f"{name} changed during export; the changed file is kept as {kept}")


def hold_export_lock(output_dir: Path):
    """Return the open, exclusively locked export lock of output_dir; closing it unlocks."""
    output_dir.mkdir(parents=True, exist_ok=True)
    directory = _open_dir_nofollow(output_dir)
    try:
        fd = os.open(EXPORT_LOCK_NAME, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
                     0o600, dir_fd=directory)
    except OSError as error:
        raise PackageError(f"Cannot open export lock in {output_dir}: {error}") from error
    finally:
        os.close(directory)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise PackageError(f"Export lock in {output_dir} is not a regular file")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PackageError(f"Another export is writing to {output_dir}") from None
        return os.fdopen(fd, "r+b")
    except BaseException:
        os.close(fd)
        raise


def describe(plan: dict) -> None:
    print(f"Package {plan['name']} -> {plan['package_dir']}")
    for suite in PACKAGE_SUITES:
        cells = plan["cells"][suite]
        complete = [rb.context_token(length) for length, cell in cells.items() if cell["complete"]]
        print(f"  {suite:12} complete: {', '.join(complete)}")
        for length, cell in cells.items():
            if cell["complete"]:
                continue
            note = f"{cell['counts']}"
            if cell["partial_placements"]:
                note += f", {cell['partial_placements']} partial placements"
            print(f"  {'':12} excluded {rb.context_token(length)}: {note}")
            for issue in cell["issues"][:5]:
                print(f"  {'':14} {issue}")
    states = plan["payload_states"]
    print(
        f"  payloads: {states['new']} new, {states['unchanged']} unchanged, "
        f"{states['conflict']} conflicting"
    )
    print("  generated: " + ", ".join(f"{path} {state}" for path, state in plan["generated_states"].items()))
    for path in plan["conflicts"]:
        print(f"  CONFLICT {path}")
    for path in plan["unexpected"]:
        print(f"  UNEXPECTED {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True, help="exact registry IDs")
    parser.add_argument("--condition", choices=tuple(CONDITIONS), required=True)
    parser.add_argument(
        "--note",
        action="append",
        default=[],
        help="provenance note recorded in every manifest written by this call",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)

    results_root = args.results_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir == results_root or output_dir.is_relative_to(results_root):
        parser.error("--output-dir must be outside --results-root")
    # Locks held until exit: runs of these models cannot start, and a second export cannot
    # write, between this plan and its apply.
    locks = contextlib.ExitStack()
    try:
        models, _suites, _lengths = rb.resolve_selection(
            argparse.Namespace(models=args.models, suites=list(PACKAGE_SUITES), lengths=["base"])
        )
        if args.apply:
            started_meanwhile = locks.enter_context(rb.hold_off_writers(results_root, models))
            locks.callback(hold_export_lock(output_dir).close)
        plans = [
            prepare_package(results_root, model, args.condition, args.note, output_dir)
            for model in models
        ]
        if args.apply and (started := started_meanwhile()):
            raise PackageError(f"Benchmark writers started during the export: {started}; nothing written")
    except (PackageError, ValueError, RuntimeError, OSError, json.JSONDecodeError) as error:
        locks.close()
        parser.exit(1, f"error: {error}\n")
    with locks:
        for plan in plans:
            describe(plan)
        if any(plan["conflicts"] or plan["unexpected"] for plan in plans):
            print("Refusing to export: resolve the conflicting or unexpected files first.", file=sys.stderr)
            return 1
        if args.apply:
            try:
                for plan in plans:
                    print(
                        f"{plan['name']}: wrote "
                        f"{apply_package(plan, check_writers=started_meanwhile)} files"
                    )
                    if "replaced_dir" in plan:
                        print(f"  replaced metadata kept in {plan['replaced_dir']}")
            except (PackageError, OSError) as error:
                parser.exit(1, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
