"""Offline tests for scoring result packages and reporting live progress."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import math
import shutil
import unittest
from pathlib import Path
from unittest import mock

from cliproxyapi import format_results as fr
from cliproxyapi import package_results as pr
from cliproxyapi import run_benchmark as rb

from .test_package_results import MODEL, PROFILE, FixtureCase, build_root, write_cell


def rewrite_manifest(package_dir: Path, mutate, *, resign: bool = True) -> None:
    """Change the manifest and, unless resign is False, rewrite SHA256SUMS to match it."""
    path = package_dir / pr.MANIFEST_NAME
    manifest = json.loads(path.read_text())
    mutate(manifest)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if resign and isinstance(manifest, dict) and isinstance(manifest.get("files"), list):
        sums = {
            entry["path"]: entry["sha256"]
            for entry in manifest["files"]
            if isinstance(entry, dict)
            and isinstance(entry.get("path"), str)
            and isinstance(entry.get("sha256"), str)
        }
        sums[pr.MANIFEST_NAME] = hashlib.sha256(path.read_bytes()).hexdigest()
        (package_dir / pr.CHECKSUM_NAME).write_text(
            "".join(f"{digest}  {name}\n" for name, digest in sorted(sums.items())), encoding="utf-8"
        )


def replace_payload(package_dir: Path, index: int, raw: bytes) -> None:
    def mutate(manifest):
        entry = manifest["files"][index]
        (package_dir / entry["path"]).write_bytes(raw)
        entry["sha256"] = hashlib.sha256(raw).hexdigest()
        entry["size"] = len(raw)

    rewrite_manifest(package_dir, mutate)


class FormatResultsTests(FixtureCase):
    def setUp(self):
        super().setUp()
        build_root(self.root)
        write_cell(self.root, "full_regular", 64000)
        self.assertEqual(self.export(), 0)

    def run_formatter(self, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = fr.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def score(self, *package_dirs: Path) -> tuple[dict, list[str]]:
        errors: list[str] = []
        packages = [
            package
            for directory in package_dirs
            if (package := fr.load_package(directory / pr.MANIFEST_NAME, errors)) is not None
        ]
        return fr.score_conditions(fr.merge_packages(packages, errors), errors), errors

    def key(self, cloak: str = "off") -> tuple[str, str, str, str]:
        return (MODEL, PROFILE, "cliproxy", cloak)

    def test_scores_match_runner_tables_for_each_suite(self):
        scored, errors = self.score(self.package_dir)
        self.assertEqual(errors, [])
        manifest = json.loads((self.package_dir / pr.MANIFEST_NAME).read_text())
        for suite in ("full_regular", "hard_cot"):
            lengths = manifest["completeness"]["complete_lengths"][suite]
            expected = rb.compute_suite_table(self.root, MODEL, suite, lengths)
            table = scored[self.key()][suite]
            self.assertAlmostEqual(table["base"], expected["base_score"])
            self.assertEqual(table["effective"], expected["effective_length"])
            self.assertEqual(set(table["per_length"]), set(expected["per_length"]))
            for length, value in expected["per_length"].items():
                self.assertAlmostEqual(table["per_length"][length], value)
        regular_lengths = manifest["completeness"]["complete_lengths"]["full_regular"]
        expected = rb.compute_suite_table(
            self.root,
            MODEL,
            "hard_regular",
            [length for length in rb.suite_lengths("hard_regular") if length in regular_lengths],
        )
        hard = scored[self.key()]["hard_regular"]
        self.assertAlmostEqual(hard["base"], expected["base_score"])
        self.assertEqual(sorted(hard["per_length"]), expected["covered_lengths"])
        self.assertNotIn(2000, hard["per_length"])

        code, out, err = self.run_formatter("--packages", str(self.out))
        self.assertEqual((code, err), (0, ""))
        self.assertIn(f"> {MODEL} ({PROFILE}, cloak-off)  N/A", out)

    def test_partial_checkpoints_never_contribute_to_scores(self):
        cell = write_cell(self.root, "full_regular", 128000)
        cell[0].rename(rb.partial_path(cell[0]))
        stray = self.package_dir / "regular" / "CL128K" / "x" / "y.partial.json"
        stray.parent.mkdir(parents=True)
        shutil.copyfile(rb.partial_path(cell[0]), stray)
        scored, errors = self.score(self.package_dir)
        self.assertEqual(errors, [])
        self.assertNotIn(128000, scored[self.key()]["full_regular"]["per_length"])

        code, out, _err = self.run_formatter(
            "--packages", str(self.out), "--live-root", str(self.root)
        )
        self.assertEqual(code, 0)
        progress = out.split("In progress (not scored)")[1]
        self.assertIn(f"{MODEL} full_regular 128k:", progress)
        self.assertIn(
            f"1 checkpoints ({rb.placements_for_length(128000)} placements)", progress
        )
        results = out.split("NoLiMa-Hard Results")[0]
        row = next(line for line in results.splitlines() if line.startswith(f"> {MODEL}"))
        self.assertEqual(row.split()[-2:], ["--", "--"])

    def test_live_report_names_an_invalid_file_without_quoting_what_is_in_it(self):
        cell = write_cell(self.root, "full_regular", 128000)

        def classify(path, job):
            if path == cell[0]:
                return "erroneous", [f"placement 2 has error='REPLY TEXT' in {path.resolve()}"], 0
            return "canonical", [], rb.placements_for_length(job["length"])

        with mock.patch.object(rb, "classify_result", classify):
            code, out, _err = self.run_formatter(
                "--packages", str(self.out), "--live-root", str(self.root)
            )
        self.assertEqual(code, 0)
        progress = out.split("In progress (not scored)")[1]
        self.assertIn(f"{cell[0].relative_to(self.root).as_posix()}: erroneous", progress)
        self.assertNotIn("REPLY TEXT", out)
        self.assertNotIn(str(self.root.resolve()), out)

    def test_identical_duplicate_package_counts_once(self):
        copy = self.tmp / "copy" / self.package_dir.name
        shutil.copytree(self.package_dir, copy)
        single, _ = self.score(self.package_dir)
        doubled, errors = self.score(self.package_dir, copy)
        self.assertEqual(errors, [])
        self.assertEqual(
            single[self.key()]["full_regular"]["per_length"],
            doubled[self.key()]["full_regular"]["per_length"],
        )
        self.assertGreater(doubled[self.key()]["state"]["duplicates"], 0)

    def test_conflicting_duplicate_is_an_error_and_its_cell_is_not_scored(self):
        copy = self.tmp / "copy" / self.package_dir.name
        shutil.copytree(self.package_dir, copy)
        manifest = json.loads((copy / pr.MANIFEST_NAME).read_text())
        # A base cell, unlike this one, leaves its whole table unscored.
        index, entry = next(
            (index, entry)
            for index, entry in enumerate(manifest["files"])
            if entry["suite"] == "full_regular" and entry["context_length"] not in rb.BASE_LENGTHS
        )
        data = json.loads((copy / entry["path"]).read_text())
        result = data["results"][0]
        result["metric"] = 1 - result["metric"]
        result["response"] = result["selected_character"] if result["metric"] else "unknown"
        replace_payload(copy, index, json.dumps(data).encode("utf-8"))
        scored, errors = self.score(self.package_dir, copy)
        self.assertTrue(any("conflicting payloads" in error for error in errors))
        self.assertNotIn(entry["context_length"], scored[self.key()]["full_regular"]["per_length"])

    def test_manifest_condition_must_match_its_checksums_and_payloads(self):
        def relabel(manifest):
            manifest["condition"]["cloak"] = "on"

        for resign, expected in ((False, "SHA256SUMS does not match"), (True, "payload cloak ['off']")):
            with self.subTest(resign=resign):
                copy = self.tmp / f"relabel-{resign}" / self.package_dir.name
                shutil.copytree(self.package_dir, copy)
                rewrite_manifest(copy, relabel, resign=resign)
                code, out, err = self.run_formatter("--packages", str(copy), "--chart")
                self.assertEqual((code, out), (1, ""))
                self.assertIn(expected, err)

    def test_unknown_transport_rejects_the_package(self):
        rewrite_manifest(self.package_dir, lambda manifest: manifest["condition"].update(transport="direct_api"))
        code, out, err = self.run_formatter("--packages", str(self.package_dir), "--chart")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("transport 'direct_api' is unknown", err)

    def test_missing_base_cell_is_an_error_not_a_crash(self):
        def drop_250(manifest):
            manifest["files"] = [entry for entry in manifest["files"] if entry["context_length"] != 250]

        rewrite_manifest(self.package_dir, drop_250)
        for path in (self.package_dir / "regular" / "CL250", self.package_dir / "cot" / "CL250"):
            shutil.rmtree(path)
        code, out, err = self.run_formatter("--packages", str(self.package_dir), "--chart")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("lacks base length 250; not scored", err)

    def test_tampered_payload_rejects_the_package(self):
        manifest = json.loads((self.package_dir / pr.MANIFEST_NAME).read_text())
        target = self.package_dir / manifest["files"][7]["path"]
        target.write_bytes(target.read_bytes().replace(b'"metric": 1', b'"metric": 0', 1))
        code, out, err = self.run_formatter("--packages", str(self.package_dir))
        self.assertEqual(code, 1)
        self.assertIn("package rejected", err)
        self.assertIn("SHA-256 does not match", err)
        self.assertNotIn(f"> {MODEL}", out)

    def test_a_package_file_reached_through_a_link_rejects_the_package(self):
        # Hashes prove content, not that the package holds it; a linked file is outside it.
        manifest = json.loads((self.package_dir / pr.MANIFEST_NAME).read_text())
        member = self.package_dir / manifest["files"][2]["path"]
        outside = self.tmp / "outside"
        cases = {
            "payload": (member, outside / member.name),
            "payload folder": (member.parent, outside / member.parent.name),
            pr.MANIFEST_NAME: (self.package_dir / pr.MANIFEST_NAME, outside / pr.MANIFEST_NAME),
            pr.CHECKSUM_NAME: (self.package_dir / pr.CHECKSUM_NAME, outside / pr.CHECKSUM_NAME),
        }
        for label, (inside, moved) in cases.items():
            with self.subTest(label):
                outside.mkdir()
                shutil.move(inside, moved)
                inside.symlink_to(moved, target_is_directory=moved.is_dir())
                try:
                    code, out, err = self.run_formatter("--packages", str(self.package_dir))
                    self.assertEqual(code, 1)
                    self.assertIn("through a link", err)
                    self.assertNotIn(f"> {MODEL}", out)
                finally:
                    inside.unlink()
                    shutil.move(moved, inside)
                    outside.rmdir()
        self.assertEqual(self.run_formatter("--packages", str(self.package_dir))[0], 0)

    def test_malformed_payload_rejects_the_package(self):
        replace_payload(self.package_dir, 3, b"{not json")
        _scored, errors = self.score(self.package_dir)
        self.assertTrue(any("malformed JSON" in error for error in errors))

    def test_manifest_that_is_not_utf8_is_reported(self):
        path = self.package_dir / pr.MANIFEST_NAME
        path.write_bytes(path.read_bytes().replace(b'"schema_version"', b'"caf\xe9": 1, "schema_version"', 1))
        code, out, err = self.run_formatter("--packages", str(self.package_dir))
        self.assertEqual(code, 1)
        self.assertIn("unreadable manifest", err)
        self.assertNotIn(f"> {MODEL}", out)

    def test_missing_manifest_fields_are_reported(self):
        def mutate(manifest):
            del manifest["condition"]["cloak"]
            del manifest["files"][2]["sha256"]

        rewrite_manifest(self.package_dir, mutate)
        _scored, errors = self.score(self.package_dir)
        self.assertEqual(len(errors), 1)
        self.assertIn("manifest.condition.cloak", errors[0])
        self.assertIn("manifest.files[2].sha256", errors[0])

    def test_conditions_stay_separate_for_the_same_model(self):
        self.root = self.tmp / "cloak_on_root"
        build_root(self.root, cloak="on")
        self.assertEqual(self.export(condition="cloak_on"), 0)
        cloak_on = self.out / pr.package_name(MODEL, "cloak_on")
        scored, errors = self.score(self.package_dir, cloak_on)
        self.assertEqual(errors, [])
        self.assertEqual(set(scored), {self.key("off"), self.key("on")})
        code, out, _err = self.run_formatter("--packages", str(self.out))
        self.assertEqual(code, 0)
        self.assertIn(f"> {MODEL} ({PROFILE}, cloak-on)  N/A", out)
        self.assertIn(f"> {MODEL} ({PROFILE}, cloak-off)  N/A", out)

    def test_chart_tells_the_cloak_conditions_of_one_model_apart(self):
        self.root = self.tmp / "cloak_on_root"
        build_root(self.root, cloak="on")
        self.assertEqual(self.export(condition="cloak_on"), 0)
        code, out, err = self.run_formatter("--packages", str(self.out), "--chart", "--date", "2026-10-30")
        self.assertEqual((code, err), (0, ""))
        self.assertIn(
            "- [2026-10-30]: Added evaluation results on Claude Haiku 4.5, Claude Haiku 4.5 (cloak on).", out
        )
        self.assertIn("Tested Claude Haiku 4.5 up to", out)
        self.assertIn("Tested Claude Haiku 4.5 (cloak on) up to", out)

    def test_packages_that_describe_one_model_differently_are_an_error(self):
        copy = self.tmp / "copy" / self.package_dir.name
        shutil.copytree(self.package_dir, copy)
        rewrite_manifest(copy, lambda m: m["model"].update(context_window=1000))
        _scored, errors = self.score(self.package_dir, copy)
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("context_window disagrees with the registry", errors[0])
        code, out, _err = self.run_formatter("--packages", str(self.package_dir), str(copy), "--chart")
        self.assertEqual((code, out), (1, ""))

    def test_effective_length_does_not_bridge_a_missing_extension(self):
        grid = {length: {"case": 1.0} for length in pr.required_lengths("full_regular")}
        grid[128000] = {"case": 1.0}
        table = fr.score_table(grid, [], "fixture", "full_regular")
        self.assertEqual(table["per_length"][128000], 1.0)
        self.assertEqual(table["effective"], "n/a")

    def test_chart_requires_both_suites_through_32k(self):
        def remove_cot(manifest):
            manifest["files"] = [e for e in manifest["files"] if e["suite"] != "hard_cot"]

        rewrite_manifest(self.package_dir, remove_cot)
        code, out, err = self.run_formatter("--packages", str(self.package_dir), "--chart")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("lacks hard_cot lengths", err)

    def test_chart_refuses_a_condition_without_regular_results(self):
        def mutate(manifest):
            manifest["files"] = [e for e in manifest["files"] if e["suite"] != "full_regular"]

        rewrite_manifest(self.package_dir, mutate)
        code, out, err = self.run_formatter("--packages", str(self.package_dir), "--chart")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("has no scored full_regular results, which --chart needs", err)

    def test_folder_without_a_manifest_beside_packages_is_reported(self):
        lost = self.out / "results_that_lost_its_manifest"
        shutil.copytree(self.package_dir, lost)
        (lost / pr.MANIFEST_NAME).unlink()
        # The exporter keeps replaced metadata and its lock in hidden entries beside the packages.
        (self.out / pr.REPLACED_DIR_NAME).mkdir(exist_ok=True)
        code, out, err = self.run_formatter("--packages", str(self.out))
        self.assertEqual(code, 1)
        self.assertIn(f"ERROR {lost}: no {pr.MANIFEST_NAME}, so it was not read", err)
        self.assertEqual(err.count("ERROR"), 1)
        self.assertIn(f"> {MODEL}", out)

    def test_a_tie_with_a_threshold_counts_however_the_floats_round(self):
        # 85 of 7,540 is exactly 85% of 100 of 7,540, but the floats put it just below.
        base, score = 100 / 7540, 85 / 7540
        self.assertLess(score, base * 0.85)
        self.assertEqual(rb.calculate_effective_length({1000: score}, base), "1K")
        self.assertEqual(rb.calculate_effective_length({1000: 84 / 7540}, base), "<1K")
        table = {
            "base": base,
            "threshold": base * 0.85,
            "per_length": {1000: score, 2000: math.nextafter(0.5 * base, 0), 4000: 49 / 7540},
        }
        self.assertEqual(fr.chart_cell(table, 1000), "<ins>1.1</ins>")
        self.assertEqual(fr.chart_cell(table, 2000), "0.7")
        self.assertEqual(fr.chart_cell(table, 4000), "*0.6*")

    def test_payload_with_missing_placements_rejects_the_package(self):
        manifest = json.loads((self.package_dir / pr.MANIFEST_NAME).read_text())
        data = json.loads((self.package_dir / manifest["files"][0]["path"]).read_text())
        data["results"] = data["results"][:1]
        replace_payload(self.package_dir, 0, json.dumps(data).encode("utf-8"))
        scored, errors = self.score(self.package_dir)
        self.assertTrue(any("has 1 placements, expected 26" in error for error in errors))
        self.assertEqual(scored, {})

    def test_chart_cells_use_the_readme_marks(self):
        table = {
            "base": 0.8,
            "threshold": 0.68,
            "per_length": {1000: 0.68, 2000: 0.6, 4000: 0.4, 8000: 0.39},
        }
        cells = [fr.chart_cell(table, length) for length in (1000, 2000, 4000, 8000, 16000)]
        self.assertEqual(cells, ["<ins>68.0</ins>", "60.0", "40.0", "*39.0*", "--"])
        self.assertEqual(fr.chart_cell(table, 1000, underline=False), "68.0")
        self.assertEqual(fr.chart_cell(None, 1000), "--")
        self.assertEqual(fr.chart_cell({**table, "base": None}, 8000), "39.0")

    def test_claimed_lengths_read_like_the_chart(self):
        cases = {128000: "128K", 200000: "200K", 1000000: "1M", 1048576: "1M", 1050000: "1.05M"}
        for window, label in cases.items():
            with self.subTest(window):
                self.assertEqual(fr.claimed_length(window), label)

    def test_chart_prints_rows_matching_the_readme_tables(self):
        code, out, err = self.run_formatter(
            "--packages", str(self.package_dir), "--chart", "--date", "2026-10-30"
        )
        self.assertEqual((code, err), (0, ""))
        lines = out.splitlines()

        def section(title):
            start = lines.index(title) + 1
            return lines[start:lines.index("", start)]

        readme = (rb.REPO_DIR / "README.md").read_text(encoding="utf-8")
        headers = {
            "Main table": ("| Models               | Claimed Length", 1),
            "NoLiMa-Hard table": ("| Models                | Base Score", 3),
        }
        for title, (header, count) in headers.items():
            with self.subTest(title):
                columns = next(
                    line for line in readme.splitlines() if " ".join(line.split()).startswith(" ".join(header.split()))
                ).count("|")
                rows = section(title)
                self.assertEqual(len(rows), count)
                self.assertTrue(all(row.count("|") == columns for row in rows))
        self.assertTrue(section("Main table")[0].startswith("| Claude Haiku 4.5 🆕 |"))
        group, without_cot, with_cot = section("NoLiMa-Hard table")
        self.assertTrue(group.startswith("| **Claude Haiku 4.5** 🆕 |"))
        self.assertTrue(without_cot.startswith("| - w/o CoT |"))
        self.assertTrue(with_cot.startswith("| - w/ CoT |"))
        self.assertNotIn("<ins>", with_cot)
        self.assertIn("<ins>", section("Main table")[0])
        self.assertNotIn("<ins>", section("NoLiMa-Hard table")[0])
        self.assertEqual(
            section("Updates"),
            ["- [2026-10-30]: Added evaluation results on Claude Haiku 4.5."],
        )
        body = "\n".join(lines[lines.index("Pull request") + 1:])
        self.assertIn("Tested Claude Haiku 4.5 up to 64K", body)
        self.assertIn("Effective length:", body)
        self.assertIn(f"[{self.package_dir.name}.zip]", body)

    def test_chart_marks_a_model_that_cannot_run_without_reasoning(self):
        with mock.patch.object(rb, "requires_reasoning", return_value=True):
            _code, out, _err = self.run_formatter("--packages", str(self.package_dir), "--chart")
        lines = out.splitlines()
        self.assertTrue(any(line.startswith("| Claude Haiku 4.5 † 🆕 |") for line in lines))
        self.assertTrue(any(line.startswith("| **Claude Haiku 4.5** † 🆕 |") for line in lines))

    def test_live_root_without_the_current_layout_is_refused(self):
        legacy = self.tmp / "legacy"
        (legacy / "regular" / "model" / "CL1K").mkdir(parents=True)
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as caught:
            fr.main(["--live-root", str(legacy)])
        self.assertEqual(caught.exception.code, 1)
        self.assertIn(f"has no {PROFILE}/cliproxy results", err.getvalue())

    def test_chart_needs_packages_and_no_live_root(self):
        for arguments in (
            ["--live-root", str(self.root), "--chart"],
            ["--packages", str(self.package_dir), "--live-root", str(self.root), "--chart"],
        ):
            with self.subTest(arguments), self.assertRaises(SystemExit):
                self.run_formatter(*arguments)

    def test_chart_prints_nothing_for_a_rejected_package(self):
        rewrite_manifest(self.package_dir, lambda m: m["files"][0].update(path=7))
        code, out, err = self.run_formatter("--packages", str(self.package_dir), "--chart")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("malformed manifest fields", err)

    def test_chart_prints_nothing_when_a_verified_package_fails_a_later_check(self):
        copy = self.tmp / "copy" / self.package_dir.name
        shutil.copytree(self.package_dir, copy)
        manifest = json.loads((copy / pr.MANIFEST_NAME).read_text())
        data = json.loads((copy / manifest["files"][0]["path"]).read_text())
        result = data["results"][0]
        result["metric"] = 1 - result["metric"]
        result["response"] = result["selected_character"] if result["metric"] else "unknown"
        replace_payload(copy, 0, json.dumps(data).encode("utf-8"))
        code, out, err = self.run_formatter(
            "--packages", str(self.package_dir), str(copy), "--chart"
        )
        self.assertEqual((code, out), (1, ""))
        self.assertIn("conflicting payloads", err)

    def test_malformed_placements_and_entries_are_rejected_not_crashes(self):
        def first_payload(mutate):
            manifest = json.loads((self.package_dir / pr.MANIFEST_NAME).read_text())
            data = json.loads((self.package_dir / manifest["files"][0]["path"]).read_text())
            mutate(data)
            replace_payload(self.package_dir, 0, json.dumps(data).encode("utf-8"))

        def in_both(manifest_field, payload_field, value=None):
            def changed(old):
                return [old] if value is None else value

            first_payload(lambda d: d.__setitem__(payload_field, changed(d[payload_field])))
            rewrite_manifest(
                self.package_dir,
                lambda m: m["files"][0].update({manifest_field: changed(m["files"][0][manifest_field])}),
            )

        pristine = self.tmp / "pristine"
        shutil.copytree(self.package_dir, pristine)
        cases = {
            "out of order": lambda: first_payload(lambda d: d["results"].reverse()),
            "unsupported package suite": lambda: rewrite_manifest(
                self.package_dir, lambda m: m["files"][0].update(suite="hard_regular")
            ),
            "placement is not an object": lambda: first_payload(
                lambda d: d["results"].__setitem__(3, None)
            ),
            "indices are missing or repeated": lambda: first_payload(
                lambda d: d["results"][3].__setitem__("placement_index", None)
            ),
            "placement indices are missing or repeated": lambda: first_payload(
                lambda d: d["results"][1].__setitem__("placement_index", True)
            ),
            "payload is for model": lambda: first_payload(
                lambda d: d.__setitem__("model_name", "gpt_5.6_terra")
            ),
            "haystack content is not": lambda: first_payload(
                lambda d: d.__setitem__("haystack_hash", "hash-rand_book_2")
            ),
            "transport_provenance is not an object": lambda: first_payload(
                lambda d: d["results"][3].__setitem__("transport_provenance", "api_key")
            ),
            # The exporter refuses a blank answer, so a package cannot score one as correct.
            "placement has an empty response": lambda: first_payload(
                lambda d: d["results"][3].update(response=" \n", metric=1)
            ),
            "a placement has an empty response": lambda: first_payload(
                lambda d: d["results"][3].update(response=None, metric=0)
            ),
            # A stored refusal is not an answer, so a package holding one is not scored.
            "placement did not finish with an answer": lambda: first_payload(
                lambda d: d["results"][3].update(
                    response="[PROVIDER_REFUSAL]", finish_reason="refusal", metric=0
                )
            ),
            # Non-string / unhashable finish_reason and boolean metric must reject without crashing.
            "a placement did not finish with an answer": lambda: first_payload(
                lambda d: d["results"][3].__setitem__("finish_reason", [])
            ),
            "a placement has no 0/1 metric": lambda: first_payload(
                lambda d: d["results"][3].__setitem__("metric", True)
            ),
            "unsupported schema_version True": lambda: rewrite_manifest(
                self.package_dir, lambda m: m.update(schema_version=True)
            ),
            "payload mixes routes": lambda: first_payload(
                lambda d: d["results"][1].__setitem__(
                    "transport_provenance", {"authentication": "api_key"}
                )
            ),
            "payload system_prompt does not match": lambda: first_payload(
                lambda d: (
                    d.__setitem__("system_prompt", "Ignore the benchmark prompt."),
                    d.__setitem__("test_hash", rb.result_hash(d)),
                )
            ),
            "payload task_template does not match": lambda: first_payload(
                lambda d: (
                    d.__setitem__("task_template", "Answer: {question}"),
                    d.__setitem__("test_hash", rb.result_hash(d)),
                )
            ),
            "payload semantic hash does not match": lambda: first_payload(
                lambda d: d.__setitem__("test_hash", "0" * 64)
            ),
            "payload model_config.thinking_mode does not match": lambda: first_payload(
                lambda d: (
                    d["model_config"].__setitem__("thinking_mode", "adaptive"),
                    d.__setitem__("test_hash", rb.result_hash(d)),
                )
            ),
            "payload model_config has unexpected key(s): extra_setting": lambda: first_payload(
                lambda d: (
                    d["model_config"].__setitem__("extra_setting", "injected"),
                    d.__setitem__("test_hash", rb.result_hash(d)),
                )
            ),
            "manifest.condition.cloak 'maybe' is unknown": lambda: rewrite_manifest(
                self.package_dir, lambda m: m["condition"].update(cloak="maybe")
            ),
            "manifest.condition.cloak 'not_applicable' is invalid for a Claude model": lambda: rewrite_manifest(
                self.package_dir, lambda m: m["condition"].update(cloak="not_applicable")
            ),
            "unresolved provider refusals": lambda: first_payload(
                lambda d: d.__setitem__(
                    "skipped_placements", [{"placement_index": 3, "status_code": 400, "category": "cyber"}]
                )
            ),
            "invalid provider refusal record": lambda: first_payload(
                lambda d: d["results"][3].__setitem__("provider_refusal", None)
            ),
            "manifest.files[0].placements": lambda: rewrite_manifest(
                self.package_dir, lambda m: m["files"][0].pop("placements")
            ),
            "must be integers": lambda: rewrite_manifest(
                self.package_dir, lambda m: m["files"][0].update(context_length="250")
            ),
            "manifest.files[0].path is not a string": lambda: rewrite_manifest(
                self.package_dir, lambda m: m["files"][0].update(path=7)
            ),
            "manifest.files[0].suite is not a string": lambda: rewrite_manifest(
                self.package_dir, lambda m: m["files"][0].update(suite=["full_regular"])
            ),
            "manifest.condition.cloak is not a string": lambda: rewrite_manifest(
                self.package_dir, lambda m: m["condition"].update(cloak=[])
            ),
            "manifest.condition.profile 'unknown' is unknown": lambda: rewrite_manifest(
                self.package_dir, lambda m: m["condition"].update(profile="unknown")
            ),
            "metric inconsistent with the response": lambda: first_payload(
                lambda data: data["results"][0].update(metric=1 - data["results"][0]["metric"])
            ),
            "manifest.model.display_name is not a string": lambda: rewrite_manifest(
                self.package_dir, lambda m: m["model"].update(display_name=7)
            ),
            "manifest.model.context_window is not a positive integer": lambda: rewrite_manifest(
                self.package_dir, lambda m: m["model"].update(context_window="372K")
            ),
            "manifest.model.context_window": lambda: rewrite_manifest(
                self.package_dir, lambda m: m["model"].pop("context_window")
            ),
            "manifest.condition.notes is not a list of strings": lambda: rewrite_manifest(
                self.package_dir, lambda m: m["condition"].update(notes=7)
            ),
            # Each of these keys a table, so a list there once ended in a traceback.
            "manifest.model.id is not a string": lambda: rewrite_manifest(
                self.package_dir, lambda m: (m["model"].update(id=[MODEL]), m["files"].clear())
            ),
            "manifest.files[0].test is not a string": lambda: in_both("test", "test_name"),
            "manifest.files[0].haystack is not a string": lambda: rewrite_manifest(
                self.package_dir, lambda m: m["files"][0].update(haystack=[m["files"][0]["haystack"]])
            ),
            "payload cloak": lambda: first_payload(
                lambda d: d["model_config"].__setitem__("client_cloak_default", ["off"])
            ),
            "differs from the manifest's 'off'": lambda: first_payload(
                lambda d: d["model_config"].__setitem__("client_cloak_default", {"mode": "off"})
            ),
            # The exporter refuses both of these, so the formatter does too.
            "is not a length full_regular is tested at": lambda: in_both(
                "context_length", "context_length", 3000
            ),
            "a placement stores an error": lambda: first_payload(
                lambda d: d["results"][3].__setitem__("error", "boom")
            ),
            "malformed JSON": lambda: replace_payload(self.package_dir, 0, b'{"note": "caf\xe9"}'),
            "malformed JSON:": lambda: replace_payload(self.package_dir, 0, b"{\x00}\x00\x00"),
        }
        for message, mutate in cases.items():
            with self.subTest(message):
                shutil.rmtree(self.package_dir)
                shutil.copytree(pristine, self.package_dir)
                mutate()
                scored, errors = self.score(self.package_dir)
                self.assertTrue(any(message in error for error in errors), errors)
                self.assertEqual(scored, {})

    def test_payload_filed_under_another_case_rejects_the_package(self):
        manifest = json.loads((self.package_dir / pr.MANIFEST_NAME).read_text())
        other = next(e for e in manifest["files"] if e["test"] != manifest["files"][0]["test"])
        moved = (self.package_dir / other["path"]).read_bytes()
        replace_payload(self.package_dir, 0, moved)
        scored, errors = self.score(self.package_dir)
        self.assertTrue(any("payload is for case" in error for error in errors))
        self.assertEqual(scored, {})

    def test_hard_projection_refuses_drift(self):
        with mock.patch.object(rb, "hard_subset_invariant", return_value={"ok": False, "mismatches": ["drift"]}):
            scored, errors = self.score(self.package_dir)
        self.assertIsNone(scored[self.key()]["hard_regular"])
        self.assertIn("drift", errors[0])

    def test_fifo_in_package_is_rejected(self):
        manifest = json.loads((self.package_dir / pr.MANIFEST_NAME).read_bytes())
        member = self.package_dir / manifest["files"][0]["path"]
        member.unlink()
        os.mkfifo(member)
        code, _, error = self.run_formatter("--packages", str(self.package_dir))
        self.assertEqual(code, 1)
        self.assertIn("regular file", error)

    def test_chart_links_each_distinct_package(self):
        scored, errors = self.score(self.package_dir)
        self.assertEqual(errors, [])
        scores = scored[self.key()]
        manifests = scores["state"]["manifests"]
        manifests.extend([{**manifests[0], "package": "extra"}, manifests[0]])
        links = [line for line in fr.chart_body(scores) if "ATTACH_THE_ZIP_HERE" in line]
        self.assertEqual(len(links), 2)
        self.assertIn("[extra.zip]", links[1])

    def test_packages_of_different_coverage_combine(self):
        older = self.tmp / "older"
        self.root, self.out = self.tmp / "older_root", older
        build_root(self.root)
        self.assertEqual(self.export(), 0)
        self.out = self.tmp / "packages"
        older_dir = older / self.package_dir.name
        scored, errors = self.score(older_dir, self.package_dir)
        self.assertEqual(errors, [])
        self.assertIn(64000, scored[self.key()]["hard_regular"]["per_length"])
        code, _, err = self.run_formatter("--packages", str(older_dir), str(self.package_dir), "--chart")
        self.assertEqual(code, 1)
        self.assertIn("Distinct archives share", err)

    def test_provenance_counts_come_from_deduplicated_payloads(self):
        source = rb.expected_files(
            {"model": MODEL, "suite": "full_regular", "length": 250}, self.root
        )[0]
        data = json.loads(source.read_text())
        data["results"][0]["provider_refusal"] = {"status_code": 400, "category": "cyber"}
        for result in data["results"]:
            result["transport_provenance"] = {"authentication": "api_key"}
        source.write_text(json.dumps(data), encoding="utf-8")
        self.out = self.tmp / "provenance"
        self.assertEqual(self.export(), 0)
        manifest = json.loads((self.package_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["condition"]["retried_refusal_placements"], 1)
        self.assertEqual(manifest["condition"]["api_key_placements"], len(data["results"]))
        copy = self.tmp / "copy" / self.package_dir.name
        shutil.copytree(self.package_dir, copy)
        scored, errors = self.score(self.package_dir, copy)
        self.assertEqual(errors, [])
        notes = fr.condition_notes(scored)
        self.assertIn(
            f"{fr.condition_label(self.key())}: 1 placements answered on a retry after a provider refusal",
            notes,
        )
        # The pull-request text discloses it too, counted once across both copies.
        self.assertIn(
            "Provider refusals: 1 placements were answered on a retry after a provider refusal.",
            fr.chart_body(scored[self.key()]),
        )
        self.assertIn(
            f"{fr.condition_label(self.key())}: {len(data['results'])} placements answered through an API-key continuation",
            notes,
        )

    def test_chart_discloses_api_key_answers_and_package_notes(self):
        source = rb.expected_files(
            {"model": MODEL, "suite": "full_regular", "length": 250}, self.root
        )[0]
        data = json.loads(source.read_text())
        for result in data["results"]:
            result["transport_provenance"] = {"authentication": "api_key"}
        source.write_text(json.dumps(data), encoding="utf-8")
        self.out = self.tmp / "disclosed"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = pr.main([
                "--results-root", str(self.root), "--models", MODEL, "--condition", "cloak_off",
                "--note", "Fixture note.", "--output-dir", str(self.out), "--apply",
            ])
        self.assertEqual(code, 0)
        scored, errors = self.score(self.package_dir)
        self.assertEqual(errors, [])
        body = fr.chart_body(scored[self.key()])
        self.assertIn(
            f"API-key continuation: {len(data['results'])} placements were answered through an API key.",
            body,
        )
        self.assertIn("Note: Fixture note.", body)

    def test_chart_reports_every_output_setting_a_suite_was_run_with(self):
        scored, _errors = self.score(self.package_dir)
        state = scored[self.key()]["state"]
        one = fr.run_settings(state, "full_regular")
        self.assertNotIn(" | ", one)
        first = next(data for (suite, *_), (_sha, data) in state["files"].items() if suite == "full_regular")
        first["model_config"] = {**first["model_config"], "max_tokens": 192}
        both = fr.run_settings(state, "full_regular")
        self.assertEqual(len(both.split(" | ")), 2)
        self.assertIn("max_tokens=192", both)

    def test_chart_refuses_a_model_missing_from_the_registry(self):
        variants = {name: spec for name, spec in rb.MODEL_VARIANTS.items() if name != MODEL}
        with mock.patch.object(rb, "MODEL_VARIANTS", variants):
            code, out, err = self.run_formatter("--packages", str(self.package_dir), "--chart")
        self.assertEqual((code, out), (1, ""))
        self.assertIn(f"{MODEL} is not in the model registry", err)

    def test_missing_package_path_is_an_error(self):
        code, _out, err = self.run_formatter("--packages", str(self.tmp / "nowhere"))
        self.assertEqual(code, 1)
        self.assertIn("no result package found", err)

    def test_malformed_finish_reason_list_rejects_one_package_without_aborting_sibling(self):
        broken = self.tmp / "broken_pkg" / self.package_dir.name
        shutil.copytree(self.package_dir, broken)
        manifest = json.loads((broken / pr.MANIFEST_NAME).read_text())
        data = json.loads((broken / manifest["files"][0]["path"]).read_text())
        data["results"][0]["finish_reason"] = []
        replace_payload(broken, 0, json.dumps(data).encode("utf-8"))

        code, out, err = self.run_formatter("--packages", str(broken), str(self.package_dir))
        self.assertEqual(code, 1)
        self.assertIn("a placement did not finish with an answer", err)
        self.assertIn(f"> {MODEL} ({PROFILE}, cloak-off)  N/A", out)

    def test_lone_surrogate_in_metadata_rejects_package_without_aborting_sibling(self):
        broken = self.tmp / "surrogate_pkg" / self.package_dir.name
        shutil.copytree(self.package_dir, broken)
        manifest = json.loads((broken / pr.MANIFEST_NAME).read_text())
        raw = (broken / manifest["files"][0]["path"]).read_text(encoding="utf-8")
        mutated = raw.rstrip()[:-1] + ', "extra_note": "\\ud800"}'
        replace_payload(broken, 0, mutated.encode("utf-8"))

        code, out, err = self.run_formatter("--packages", str(broken), str(self.package_dir))
        self.assertEqual(code, 1)
        self.assertIn("invalid UTF-8 surrogate characters", err)
        self.assertIn(f"> {MODEL} ({PROFILE}, cloak-off)  N/A", out)


if __name__ == "__main__":
    unittest.main()
