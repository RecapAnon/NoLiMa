"""Offline tests for exporting complete benchmark results into packages."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cliproxyapi import package_results as pr
from cliproxyapi import run_benchmark as rb

BOOKS = [Path("rand_book_1.txt"), Path("rand_book_2.txt")]
MODEL = "claude_haiku_4.5"
PROFILE = "nolima_unbounded"


def payload(
    model: str,
    case: str,
    book: Path,
    length: int,
    suite: str,
    placements: int | None = None,
    cloak: str = "off",
    *,
    expected_config: dict | None = None,
    books: list[str] | None = None,
    case_fields: dict | None = None,
) -> dict:
    book_index = int(book.stem[-1])
    if placements is None:
        placements = rb.placements_for_length(length)
    job = rb.make_job(model, suite, length, cloak)
    is_gemini = rb.MODEL_VARIANTS[model]["api_provider"] == "cliproxy-gemini"
    data = {
        "eval_name": f"{model}_{case}_{book.stem}",
        **rb.expected_identity(
            job,
            case,
            book.stem,
            {},
            expected_config=expected_config,
            books=books,
            case_fields=case_fields,
        ),
        "results": [
            {
                "metric": int((len(case) * 7 + length // 250 + index + book_index) % 4 != 0),
                "finish_reason": "stop",
                "response": "answer",
                **(
                    {"answer_tokens": 1, "reasoning_tokens": 0, "completion_tokens": 1}
                    if is_gemini
                    else {}
                ),
            }
            for index in range(placements)
        ],
    }
    for index, result in enumerate(data["results"]):
        result["placement_index"] = index
        result["selected_character"] = "Yuki"
        result["response"] = "Yuki" if result["metric"] else "unknown"
    data["test_hash"] = rb.result_hash(data)
    return data


@functools.cache
def _cached_cell_bytes(
    model: str,
    suite: str,
    length: int,
    cloak: str,
    book_stems: tuple[str, ...],
    book_hashes: tuple[str | None, ...],
) -> tuple[tuple[str, str, bytes], ...]:
    job = rb.make_job(model, suite, length, cloak)
    expected_config = rb.expected_public_config(job, {})
    books = list(book_stems)
    suite_cases = rb.expected_case_fields(suite)
    rows = []
    for case in rb.expanded_case_names(rb.suite_dataset(suite)):
        for stem, book_hash in zip(book_stems, book_hashes, strict=True):
            data = payload(
                model,
                case,
                Path(f"{stem}.json"),
                length,
                suite,
                cloak=cloak,
                expected_config=expected_config,
                books=books,
                case_fields=suite_cases[case],
            )
            if data["haystack_hash"] != book_hash:
                data["haystack_hash"] = book_hash
                data["test_hash"] = rb.result_hash(data)
            rows.append((case, f"{stem}.json", json.dumps(data).encode("utf-8")))
    return tuple(rows)


def write_cell(
    root: Path, suite: str, length: int, *, model: str = MODEL, cloak: str = "off"
) -> list[Path]:
    job = rb.make_job(model, suite, length, cloak)
    base = rb.model_results_dir(root, rb.SUITES[suite]["prompt_mode"], model, length)
    book_stems = tuple(book.stem for book in rb.haystack_files())
    book_hashes = tuple(rb.expected_haystack_hash(stem) for stem in book_stems)
    paths = []
    for case, filename, raw in _cached_cell_bytes(
        model, suite, length, cloak, book_stems, book_hashes
    ):
        path = base / case / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        paths.append(path)
    return paths


def build_root(root: Path, *, model: str = MODEL, cloak: str = "off") -> None:
    """Write every cell required by the completeness bar."""
    for suite in pr.PACKAGE_SUITES:
        for length in rb.suite_lengths(suite):
            if length <= pr.REQUIRED_MAX_LENGTH:
                write_cell(root, suite, length, model=model, cloak=cloak)


class FixtureCase(unittest.TestCase):
    def setUp(self):
        # The fixture uses a reduced corpus and checks only the packaging layer.
        for name, value in (("haystack_files", BOOKS), ("_result_issues", [])):
            patcher = mock.patch.object(rb, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(
            rb, "expected_haystack_hash", side_effect=lambda book: f"hash-{book}"
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp = Path(directory.name)
        self.root = self.tmp / "nolima"
        self.out = self.tmp / "packages"

    def export(self, *, model: str = MODEL, condition: str = "cloak_off", apply: bool = True) -> int:
        args = [
            "--results-root", str(self.root),
            "--models", model,
            "--condition", condition,
            "--note", "fixture",
            "--output-dir", str(self.out),
            "--apply" if apply else "--dry-run",
        ]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return pr.main(args)

    @property
    def package_dir(self) -> Path:
        return self.out / pr.package_name(MODEL, "cloak_off")


class PackageResultsTests(FixtureCase):
    def test_exports_complete_cells_byte_for_byte_and_rerun_is_a_noop(self):
        build_root(self.root)
        partial_cell = write_cell(self.root, "full_regular", 64000)
        partial_cell[0].unlink()
        self.assertEqual(self.export(), 0)

        manifest = json.loads((self.package_dir / pr.MANIFEST_NAME).read_text())
        cases = len(rb.expanded_case_names(rb.suite_dataset("full_regular")))
        cot_cases = len(rb.expanded_case_names(rb.suite_dataset("hard_cot")))
        self.assertEqual(manifest["totals"]["files"], (8 * cases + 7 * cot_cases) * len(BOOKS))
        self.assertEqual(manifest["condition"]["cloak"], "off")
        self.assertEqual(manifest["condition"]["notes"], ["fixture"])
        self.assertEqual(manifest["model"]["payload_model_names"], [f"{MODEL}"])
        excluded = {
            cell["context_length"]: cell["counts"]
            for cell in manifest["completeness"]["excluded_cells"]["full_regular"]
        }
        self.assertEqual(excluded[64000], {"canonical": cases * len(BOOKS) - 1, "missing": 1})
        for entry in manifest["files"]:
            self.assertEqual(
                (self.package_dir / entry["path"]).read_bytes(),
                (self.root / entry["source"]).read_bytes(),
            )
        self.assertTrue(manifest["files"][0]["path"].startswith("regular/CL250/"))
        self.assertTrue(any(entry["path"].startswith("cot/CL32K/") for entry in manifest["files"]))

        sums = (self.package_dir / pr.CHECKSUM_NAME).read_text().splitlines()
        for line in sums:
            digest, relative = line.split("  ", 1)
            self.assertEqual(
                hashlib.sha256((self.package_dir / relative).read_bytes()).hexdigest(), digest
            )
        self.assertIn(pr.MANIFEST_NAME, {line.split("  ", 1)[1] for line in sums})

        before = {
            path: path.stat().st_mtime_ns for path in self.package_dir.rglob("*") if path.is_file()
        }
        self.assertEqual(self.export(), 0)
        after = {
            path: path.stat().st_mtime_ns for path in self.package_dir.rglob("*") if path.is_file()
        }
        self.assertEqual(before, after)

    def test_export_refuses_while_a_run_writes_and_never_writes_run_metadata(self):
        build_root(self.root)
        self.assertEqual(self.export(), 0)
        # The live run-metadata tree is never written by an export.
        self.assertFalse((self.root / PROFILE / rb.RUN_METADATA_DIR).exists())
        with rb.hold_writer_locks([{"model": MODEL}], self.root):
            with rb.hold_writer_locks([{"model": "gpt_5.6_sol"}], self.root):
                pass
            with self.assertRaises(SystemExit):
                self.export()
        self.assertEqual(self.export(), 0)
        self.assertEqual(sorted(path.name for path in self.package_dir.iterdir()), [
            pr.CHECKSUM_NAME, "cot", pr.MANIFEST_NAME, "regular",
        ])

    def test_a_run_cannot_start_while_an_export_reads_its_results(self):
        build_root(self.root)
        # A run of this model left its lock file behind.
        with rb.hold_writer_locks([{"model": MODEL}], self.root):
            pass
        prepare = pr.prepare_package
        refused = []

        def a_run_starts_while_planning(*args, **kwargs):
            try:
                with rb.hold_writer_locks([{"model": MODEL}], self.root):
                    pass
            except RuntimeError as error:
                refused.append(str(error))
            return prepare(*args, **kwargs)

        with mock.patch.object(pr, "prepare_package", a_run_starts_while_planning):
            self.assertEqual(self.export(), 0)
        self.assertEqual(len(refused), 1)
        self.assertIn("an export is reading", refused[0])
        # Once the export ends, a run starts.
        with rb.hold_writer_locks([{"model": MODEL}], self.root):
            pass

    def test_an_export_writes_nothing_when_a_first_run_starts_meanwhile(self):
        # Without a lock file the export cannot hold runs off, since it never writes run
        # metadata, so a lock file that appears during planning stops it.
        build_root(self.root)
        prepare = pr.prepare_package

        def a_first_run_starts_while_planning(*args, **kwargs):
            plan = prepare(*args, **kwargs)
            with rb.hold_writer_locks([{"model": MODEL}], self.root):
                pass
            return plan

        with (
            mock.patch.object(pr, "prepare_package", a_first_run_starts_while_planning),
            self.assertRaises(SystemExit),
        ):
            self.export()
        self.assertFalse(self.package_dir.exists())

    def test_new_complete_cell_is_added_on_rerun(self):
        build_root(self.root)
        self.assertEqual(self.export(), 0)
        write_cell(self.root, "full_regular", 64000)
        plan = pr.prepare_package(self.root, MODEL, "cloak_off", ["fixture"], self.out)
        cases = len(rb.expanded_case_names(rb.suite_dataset("full_regular")))
        self.assertEqual(plan["payload_states"]["new"], cases * len(BOOKS))
        self.assertEqual(plan["generated_states"][pr.MANIFEST_NAME], "update")
        self.assertEqual(self.export(), 0)
        manifest = json.loads((self.package_dir / pr.MANIFEST_NAME).read_text())
        self.assertIn(64000, manifest["completeness"]["complete_lengths"]["full_regular"])

    def test_partial_checkpoint_excludes_cell_and_fails_the_bar_when_required(self):
        build_root(self.root)
        long_cell = write_cell(self.root, "full_regular", 64000)
        long_cell[0].rename(rb.partial_path(long_cell[0]))
        self.assertEqual(self.export(), 0)
        manifest = json.loads((self.package_dir / pr.MANIFEST_NAME).read_text())
        excluded = manifest["completeness"]["excluded_cells"]["full_regular"][0]
        self.assertEqual(excluded["context_length"], 64000)
        self.assertEqual(excluded["counts"]["partial"], 1)
        self.assertEqual(excluded["partial_placements"], rb.placements_for_length(64000))
        self.assertFalse(any("partial" in entry["path"] for entry in manifest["files"]))

        required = rb.expected_files(
            {"model": MODEL, "suite": "hard_cot", "length": 1000}, self.root
        )[0]
        required.rename(rb.partial_path(required))
        with self.assertRaisesRegex(pr.PackageError, "completeness bar"):
            pr.prepare_package(self.root, MODEL, "cloak_off", [], self.out)

    def test_malformed_json_is_surfaced_not_packaged(self):
        build_root(self.root)
        long_cell = write_cell(self.root, "full_regular", 64000)
        long_cell[3].write_text("{not json", encoding="utf-8")
        plan = pr.prepare_package(self.root, MODEL, "cloak_off", [], self.out)
        cell = plan["cells"]["full_regular"][64000]
        self.assertFalse(cell["complete"])
        self.assertEqual(cell["counts"]["erroneous"], 1)
        self.assertIn("erroneous", cell["issues"][0])

        required = rb.expected_files(
            {"model": MODEL, "suite": "full_regular", "length": 250}, self.root
        )[0]
        required.write_text("{not json", encoding="utf-8")
        with self.assertRaisesRegex(pr.PackageError, "erroneous"):
            pr.prepare_package(self.root, MODEL, "cloak_off", [], self.out)

    def test_conflicting_destination_refuses_and_writes_nothing(self):
        build_root(self.root)
        self.assertEqual(self.export(), 0)
        manifest = json.loads((self.package_dir / pr.MANIFEST_NAME).read_text())
        tampered = self.package_dir / manifest["files"][5]["path"]
        tampered.write_bytes(tampered.read_bytes() + b" ")
        write_cell(self.root, "full_regular", 64000)
        self.assertEqual(self.export(), 1)
        self.assertFalse((self.package_dir / "regular" / "CL64K").exists())
        plan = pr.prepare_package(self.root, MODEL, "cloak_off", [], self.out)
        self.assertEqual(plan["conflicts"], [manifest["files"][5]["path"]])
        with self.assertRaisesRegex(pr.PackageError, "nothing written"):
            pr.apply_package(plan)

    def test_metadata_directory_appearing_after_planning_blocks_all_writes(self):
        build_root(self.root)
        plan = pr.prepare_package(self.root, MODEL, "cloak_off", [], self.out)
        (self.package_dir / pr.MANIFEST_NAME).mkdir(parents=True)
        with self.assertRaisesRegex(pr.PackageError, "changed after planning"):
            pr.apply_package(plan)
        self.assertFalse((self.package_dir / "regular").exists())

    def test_destination_changed_after_planning_is_refused(self):
        build_root(self.root)
        self.assertEqual(self.export(), 0)
        write_cell(self.root, "full_regular", 64000)
        for target in ("payload", pr.MANIFEST_NAME):
            with self.subTest(target):
                plan = pr.prepare_package(self.root, MODEL, "cloak_off", [], self.out)
                self.assertEqual(plan["conflicts"], [])
                manifest = json.loads((self.package_dir / pr.MANIFEST_NAME).read_text())
                changed = self.package_dir / (
                    manifest["files"][5]["path"] if target == "payload" else target
                )
                original = changed.read_bytes()
                changed.write_bytes(original + b" ")
                with self.assertRaisesRegex(pr.PackageError, "changed after planning"):
                    pr.apply_package(plan)
                self.assertEqual(changed.read_bytes(), original + b" ")
                self.assertFalse((self.package_dir / "regular" / "CL64K").exists())
                changed.write_bytes(original)

    def test_file_written_by_someone_else_during_export_is_never_replaced(self):
        build_root(self.root)
        write_cell(self.root, "full_regular", 64000)
        for when in ("before the write check", "after the write check"):
            with self.subTest(when):
                plan = pr.prepare_package(self.root, MODEL, "cloak_off", [], self.out)
                target = self.package_dir / plan["entries"][0]["path"]
                target.unlink(missing_ok=True)
                state = pr.destination_state
                calls = []

                def racing(path, sha256, target=target, when=when):
                    calls.append(path)
                    if path == target and calls.count(path) == 2:
                        if when == "before the write check":
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_bytes(b"someone else")
                            return state(path, sha256)
                        result = state(path, sha256)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(b"someone else")
                        return result
                    return state(path, sha256)

                with mock.patch.object(pr, "destination_state", side_effect=racing):
                    with self.assertRaisesRegex(pr.PackageError, "was not replaced"):
                        pr.apply_package(plan)
                self.assertEqual(target.read_bytes(), b"someone else")
                shutil.rmtree(self.out)

    def test_metadata_written_during_its_replacement_is_kept(self):
        rename, link = os.rename, os.link
        for name in (pr.MANIFEST_NAME, pr.CHECKSUM_NAME):
            for existed in (True, False):
                for step in ("rename", "link"):
                    if step == "rename" and not existed:
                        continue  # nothing to move aside
                    with self.subTest(name=name, existed=existed, step=step):
                        shutil.rmtree(self.out, ignore_errors=True)
                        shutil.rmtree(self.root, ignore_errors=True)
                        build_root(self.root)
                        if existed:
                            self.assertEqual(self.export(), 0)
                        write_cell(self.root, "full_regular", 64000)
                        plan = pr.prepare_package(self.root, MODEL, "cloak_off", [], self.out)
                        target = self.package_dir / name

                        def racing_rename(source, destination, target=target, target_name=name, **kwargs):
                            rename(source, destination, **kwargs)
                            if Path(source).name == target_name:
                                target.write_bytes(b"someone else")

                        def racing_link(source, destination, target=target, target_name=name, **kwargs):
                            if Path(destination).name == target_name:
                                target.write_bytes(b"someone else")
                            link(source, destination, **kwargs)

                        patch = (
                            mock.patch.object(pr.os, "rename", side_effect=racing_rename)
                            if step == "rename"
                            else mock.patch.object(pr.os, "link", side_effect=racing_link)
                        )
                        with patch, self.assertRaisesRegex(pr.PackageError, "not replaced"):
                            pr.apply_package(plan)
                        self.assertEqual(target.read_bytes(), b"someone else")
                        if existed:
                            # The file planned over is kept too, outside the package.
                            kept = [path for path in self.out.rglob(name) if path != target]
                            self.assertEqual(len(kept), 1)
                            self.assertFalse(kept[0].is_relative_to(self.package_dir))
                            digest = hashlib.sha256(kept[0].read_bytes()).hexdigest()
                            self.assertEqual(digest, plan["generated_before"][name])

    def test_replaced_metadata_keeps_a_write_through_a_descriptor_opened_before_export(self):
        for name in (pr.MANIFEST_NAME, pr.CHECKSUM_NAME):
            with self.subTest(name):
                shutil.rmtree(self.out, ignore_errors=True)
                shutil.rmtree(self.root, ignore_errors=True)
                build_root(self.root)
                self.assertEqual(self.export(), 0)
                write_cell(self.root, "full_regular", 64000)
                plan = pr.prepare_package(self.root, MODEL, "cloak_off", [], self.out)
                with (self.package_dir / name).open("ab") as editor:
                    self.assertGreater(pr.apply_package(plan), 0)
                    # The export has finished, and an edit made now must still reach a file.
                    editor.write(b"late edit")
                kept = [path for path in self.out.rglob(name) if path.read_bytes().endswith(b"late edit")]
                self.assertEqual(len(kept), 1)
                self.assertFalse(kept[0].is_relative_to(self.package_dir))
                self.assertEqual((self.package_dir / name).read_bytes(), plan["generated"][name])
                again = pr.prepare_package(self.root, MODEL, "cloak_off", [], self.out)
                self.assertEqual((again["unexpected"], again["generated_states"][name]), ([], "unchanged"))

    def test_second_export_to_one_directory_is_refused(self):
        first = pr.hold_export_lock(self.out)
        self.addCleanup(first.close)
        with self.assertRaisesRegex(pr.PackageError, "Another export"):
            pr.hold_export_lock(self.out)
        build_root(self.root)
        with self.assertRaises(SystemExit):
            self.export()
        first.close()
        self.assertEqual(self.export(), 0)

    def test_unexpected_package_file_refuses(self):
        build_root(self.root)
        self.assertEqual(self.export(), 0)
        (self.package_dir / "regular" / "stray.json").write_text("{}", encoding="utf-8")
        self.assertEqual(self.export(), 1)

    def test_condition_must_match_provider(self):
        build_root(self.root)
        with self.assertRaisesRegex(pr.PackageError, "Claude model"):
            pr.prepare_package(self.root, MODEL, "not_applicable", [], self.out)
        with self.assertRaisesRegex(pr.PackageError, "not a Claude model"):
            pr.prepare_package(self.root, "gemini_3.6_flash", "cloak_on", [], self.out)
        self.assertEqual(
            pr.package_name(MODEL, "cloak_on"),
            f"results_{MODEL}_{PROFILE}_cliproxy_cloak_on",
        )

    def test_condition_must_match_every_recorded_cloak(self):
        build_root(self.root)
        with self.assertRaisesRegex(pr.PackageError, "record cloak default on"):
            pr.prepare_package(self.root, MODEL, "cloak_on", [], self.out)
        source = rb.expected_files({"model": MODEL, "suite": "hard_cot", "length": 500}, self.root)[3]
        for recorded in ({"client_cloak_default": "on"}, {}):
            with self.subTest(recorded=recorded):
                data = json.loads(source.read_text())
                data["model_config"] = recorded
                source.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaisesRegex(pr.PackageError, "1 payloads? do not"):
                    pr.prepare_package(self.root, MODEL, "cloak_off", [], self.out)
        gemini = self.tmp / "gemini"
        build_root(gemini, model="gemini_3.6_flash")
        pr.prepare_package(gemini, "gemini_3.6_flash", "not_applicable", [], self.out)

    def test_output_inside_results_root_is_rejected(self):
        build_root(self.root)
        self.out = self.root / "packages"
        with self.assertRaises(SystemExit):
            self.export()

    def test_package_directory_linked_into_the_results_root_is_rejected(self):
        build_root(self.root)
        self.out.mkdir(parents=True)
        inside = self.root / "inside"
        inside.mkdir()
        self.package_dir.symlink_to(inside, target_is_directory=True)
        with self.assertRaises(SystemExit):
            self.export()
        self.assertEqual(list(inside.iterdir()), [])

    def test_package_subdirectory_linked_elsewhere_is_rejected(self):
        build_root(self.root)
        self.package_dir.mkdir(parents=True)
        inside = self.root / "inside"
        inside.mkdir()
        (self.package_dir / "regular").symlink_to(inside, target_is_directory=True)
        with self.assertRaises(SystemExit):
            self.export()
        self.assertEqual(list(inside.iterdir()), [])
        self.assertEqual([path.name for path in self.package_dir.iterdir()], ["regular"])

    def test_eval_name_that_cannot_name_a_package_file_is_refused(self):
        build_root(self.root)
        source = rb.expected_files({"model": MODEL, "suite": "full_regular", "length": 250}, self.root)[0]
        original = json.loads(source.read_text(encoding="utf-8"))
        # A line break cannot be listed in SHA256SUMS; a name near the limit leaves no room to write it.
        for name in ("two\nlines", "tab\there", "n" * 237):
            with self.subTest(name=name[:12]):
                source.write_text(json.dumps({**original, "eval_name": name}), encoding="utf-8")
                with self.assertRaisesRegex(pr.PackageError, "eval name"):
                    pr.prepare_package(self.root, MODEL, "cloak_off", [], self.out)
                with self.assertRaises(SystemExit):
                    self.export()
                self.assertFalse(self.package_dir.exists())
        source.write_text(json.dumps({**original, "eval_name": "n" * 236}), encoding="utf-8")
        self.assertEqual(self.export(), 0)

    def test_a_failure_while_writing_is_reported_as_an_error(self):
        build_root(self.root)
        for error in (pr.PackageError("payload changed during export"), PermissionError(13, "Permission denied")):
            with (
                self.subTest(error=type(error).__name__),
                mock.patch.object(pr, "apply_package", side_effect=error),
                self.assertRaises(SystemExit) as raised,
            ):
                self.export()
            self.assertEqual(raised.exception.code, 1)

    @unittest.skipUnless(shutil.which("git"), "needs git")
    def test_bytecode_caches_do_not_mark_the_harness_dirty(self):
        repo = self.tmp / "repo"
        module = repo / "evaluation" / "module.py"
        module.parent.mkdir(parents=True)
        module.write_text("VALUE = 1\n", encoding="utf-8")

        def git(*args):
            env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
            env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
            subprocess.run(
                ["git", "-c", f"core.hooksPath={os.devnull}", "-C", str(repo), *args],
                check=True, capture_output=True, env=env,
            )

        git("init", "-q")
        git("add", "evaluation")
        git(
            "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
            "-c", "commit.gpgsign=false", "commit", "-q", "-m", "fixture",
        )
        with mock.patch.object(rb, "REPO_DIR", repo):
            self.assertIs(pr.harness_revision()["harness_dirty"], False)
            for cache in (module.parent / "__pycache__", module.parent / "nested" / "__pycache__"):
                cache.mkdir(parents=True)
                (cache / "module.cpython-313.pyc").write_bytes(b"cache")
            (module.parent / "stray.pyc").write_bytes(b"cache")
            self.assertIs(pr.harness_revision()["harness_dirty"], False)
            requirements = repo / "requirements.txt"
            requirements.write_text("example==1\n", encoding="utf-8")
            self.assertIs(pr.harness_revision()["harness_dirty"], True)
            requirements.unlink()
            # Anything else that is new or changed still counts.
            other = module.parent / "other.py"
            other.write_text("VALUE = 2\n", encoding="utf-8")
            self.assertIs(pr.harness_revision()["harness_dirty"], True)
            other.unlink()
            module.write_text("VALUE = 3\n", encoding="utf-8")
            self.assertIs(pr.harness_revision()["harness_dirty"], True)

    def test_export_lock_refuses_fifo(self):
        self.out.mkdir(exist_ok=True)
        os.mkfifo(self.out / pr.EXPORT_LOCK_NAME)
        with self.assertRaisesRegex(pr.PackageError, "not a regular file"):
            pr.hold_export_lock(self.out)

    def test_export_lock_refuses_dangling_link(self):
        outside = self.tmp / "unexpected"
        self.out.mkdir(exist_ok=True)
        (self.out / pr.EXPORT_LOCK_NAME).symlink_to(outside)
        with self.assertRaises(pr.PackageError):
            with pr.hold_export_lock(self.out):
                self.fail("followed export lock symlink")
        self.assertFalse(outside.exists())

    def test_manifest_names_excluded_files_without_their_error_text(self):
        build_root(self.root)
        long_cell = write_cell(self.root, "full_regular", 64000)
        long_cell[1].write_text("{not json", encoding="utf-8")
        classify = rb.classify_result

        def with_message(path, job):
            kind, issues, placements = classify(path, job)
            return kind, [f"{issue} FIXTURE-TOKEN in {path}" for issue in issues], placements

        with mock.patch.object(rb, "classify_result", side_effect=with_message):
            plan = pr.prepare_package(self.root, MODEL, "cloak_off", [], self.out)
            # The terminal report keeps the message.
            self.assertIn("FIXTURE-TOKEN", plan["cells"]["full_regular"][64000]["issues"][0])
            self.assertEqual(self.export(), 0)
        text = (self.package_dir / pr.MANIFEST_NAME).read_text()
        self.assertNotIn("FIXTURE-TOKEN", text)
        self.assertNotIn(str(self.root), text)
        excluded = json.loads(text)["completeness"]["excluded_cells"]["full_regular"][0]
        self.assertEqual(
            excluded["issues"],
            [f"{long_cell[1].relative_to(self.root).as_posix()}: erroneous"],
        )

    def test_dry_run_writes_nothing(self):
        build_root(self.root)
        self.assertEqual(self.export(apply=False), 0)
        self.assertFalse(self.out.exists())

    def test_identical_copy_is_unchanged(self):
        build_root(self.root)
        self.assertEqual(self.export(), 0)
        copy = self.tmp / "copy"
        shutil.copytree(self.package_dir, copy / self.package_dir.name)
        plan = pr.prepare_package(self.root, MODEL, "cloak_off", [], copy)
        self.assertEqual(plan["payload_states"]["new"], 0)
        self.assertEqual(plan["conflicts"], [])

    def test_symlinked_package_root_and_members_are_refused_at_plan_and_apply(self):
        build_root(self.root)
        outside = self.tmp / "outside_dir"
        outside.mkdir()
        self.out.mkdir(parents=True)
        # Symlinked package_dir pointing outside results_root (and outside output_dir) is rejected.
        self.package_dir.symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(pr.PackageError, "through a link"):
            pr.prepare_package(self.root, MODEL, "cloak_off", [], self.out)
        self.assertEqual(list(outside.iterdir()), [])
        self.package_dir.unlink()

        # Package root replaced by a symlink between prepare_package and apply_package is rejected.
        plan = pr.prepare_package(self.root, MODEL, "cloak_off", [], self.out)
        self.package_dir.symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(pr.PackageError, "through a link"):
            pr.apply_package(plan)
        self.assertEqual(list(outside.iterdir()), [])
        self.package_dir.unlink()

        # Dangling symlinks inside package_dir are flagged as unexpected, and linked targets conflict.
        self.assertEqual(self.export(), 0)
        dangling = self.package_dir / "dangling.json"
        dangling.symlink_to(outside / "missing.json")
        plan = pr.prepare_package(self.root, MODEL, "cloak_off", [], self.out)
        self.assertIn("dangling.json", plan["unexpected"])
        dangling.unlink()

        manifest_path = self.package_dir / pr.MANIFEST_NAME
        moved = outside / pr.MANIFEST_NAME
        shutil.move(manifest_path, moved)
        manifest_path.symlink_to(moved)
        plan = pr.prepare_package(self.root, MODEL, "cloak_off", [], self.out)
        self.assertIn(pr.MANIFEST_NAME, plan["conflicts"])

    def test_writer_starting_during_apply_stops_metadata_publication(self):
        build_root(self.root)
        plan = pr.prepare_package(self.root, MODEL, "cloak_off", [], self.out)
        calls = 0

        def writer_appears_after_payloads():
            nonlocal calls
            calls += 1
            return [] if calls == 1 else [MODEL]

        with self.assertRaisesRegex(pr.PackageError, "metadata not published"):
            pr.apply_package(plan, check_writers=writer_appears_after_payloads)
        self.assertFalse((self.package_dir / pr.MANIFEST_NAME).exists())
        self.assertFalse((self.package_dir / pr.CHECKSUM_NAME).exists())

    def test_symlinked_replaced_package_subdir_is_refused(self):
        build_root(self.root)
        self.assertEqual(self.export(), 0)
        outside = self.tmp / "outside_replaced"
        outside.mkdir()
        replaced_root = self.out / pr.REPLACED_DIR_NAME
        replaced_root.mkdir(parents=True)
        (replaced_root / self.package_dir.name).symlink_to(outside, target_is_directory=True)
        plan = pr.prepare_package(self.root, MODEL, "cloak_off", ["updated"], self.out)
        with self.assertRaisesRegex(pr.PackageError, "through a link"):
            pr.apply_package(plan)
        self.assertEqual(list(outside.iterdir()), [])

    def test_parent_swapped_for_symlink_during_apply_is_refused_by_nofollow(self):
        build_root(self.root)
        outside = self.tmp / "outside_swap"
        outside.mkdir()
        plan = pr.prepare_package(self.root, MODEL, "cloak_off", [], self.out)
        first_target = self.package_dir / plan["entries"][0]["path"]
        real_state = pr.destination_state
        swapped = False

        def swap_parent(path, sha256):
            nonlocal swapped
            result = real_state(path, sha256)
            if path == first_target and not swapped and self.package_dir.exists():
                swapped = True
                (self.package_dir / "regular").symlink_to(outside, target_is_directory=True)
            return result

        with (
            mock.patch.object(pr, "destination_state", side_effect=swap_parent),
            self.assertRaisesRegex(pr.PackageError, "through a link"),
        ):
            pr.apply_package(plan)
        self.assertEqual(list(outside.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
