"""
Regression tests for ``pipdeptree --path DIR`` deployment-scoped inspection.

Every check is driven through ``pipdeptree.__main__.main`` against on-disk fixture directories so
that the reported data comes from the selected directories exactly as in a real deployment audit.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from pipdeptree.__main__ import main
from pipdeptree._warning import get_warning_printer

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


def write_dist(
    site_dir: Path,
    name: str,
    version: str,
    requires: tuple[str, ...] = (),
    *,
    license_expression: str | None = None,
    classifiers: tuple[str, ...] = (),
    direct_url: dict[str, Any] | None = None,
    direct_url_text: str | None = None,
    direct_url_is_dir: bool = False,
) -> Path:
    """Create a ``.dist-info`` directory with the requested metadata files."""
    dist_dir = site_dir / f"{name.replace('.', '-')}-{version}.dist-info"
    dist_dir.mkdir(parents=True, exist_ok=True)
    lines = ["Metadata-Version: 2.3", f"Name: {name}", f"Version: {version}"]
    lines.extend(f"Requires-Dist: {requirement}" for requirement in requires)
    if license_expression is not None:
        lines.append(f"License-Expression: {license_expression}")
    lines.extend(f"Classifier: {classifier}" for classifier in classifiers)
    (dist_dir / "METADATA").write_text("\n".join(lines) + "\n", encoding="utf-8")

    direct_url_path = dist_dir / "direct_url.json"
    if direct_url_is_dir:
        direct_url_path.mkdir()
    elif direct_url is not None:
        direct_url_path.write_text(json.dumps(direct_url), encoding="utf-8")
    elif direct_url_text is not None:
        direct_url_path.write_text(direct_url_text, encoding="utf-8")
    return dist_dir


def run_cli(
    args: list[str], capsys: pytest.CaptureFixture[str]
) -> tuple[int | None, str, str]:
    code = main(args)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def json_report(out: str) -> list[dict[str, Any]]:
    return json.loads(out)


def dep_versions(report: list[dict[str, Any]]) -> dict[str, str]:
    return {
        dependency["key"]: dependency["installed_version"]
        for entry in report
        for dependency in entry["dependencies"]
    }


@pytest.fixture(autouse=True)
def _isolate_warning_printer() -> Iterator[None]:
    """Keep the shared warning printer from leaking state between test modules/calls."""
    printer = get_warning_printer()
    saved_type = printer.warning_type
    printer.reset()
    yield
    printer.reset()
    printer.warning_type = saved_type


# ---------------------------------------------------------------------------------------------------------------------
# selection and missing packages
# ---------------------------------------------------------------------------------------------------------------------


def test_path_json_only_reports_distributions_in_the_supplied_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    site = tmp_path / "site-packages"
    write_dist(site, "app", "1.0", requires=("lib>=1", "ghost>=2"))
    write_dist(site, "lib", "1.2")
    write_dist(site, "tool", "3.4")

    code, out, err = run_cli(["--json", "--path", str(site)], capsys)

    assert code == 0
    assert err == ""
    report = json_report(out)
    assert {entry["package"]["key"] for entry in report} == {"app", "lib", "tool"}
    assert dep_versions(report) == {"lib": "1.2", "ghost": "?"}


def test_path_missing_dependency_is_question_in_text_and_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    site = tmp_path / "site-packages"
    write_dist(site, "app", "1.0", requires=("ghost>=2.0",))

    code_json, out_json, _ = run_cli(["--json", "--path", str(site)], capsys)
    assert code_json == 0
    assert dep_versions(json_report(out_json))["ghost"] == "?"

    code_text, out_text, _ = run_cli(["--path", str(site)], capsys)
    assert code_text == 0
    assert "ghost [required: >=2.0, installed: ?]" in out_text


def test_path_package_present_in_runner_env_still_reports_question(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], mocker: MockerFixture
) -> None:
    # ``packaging`` is a runtime dependency of pipdeptree and therefore present in the process
    # running the tests, but it is deliberately absent from the deployment directory.
    site = tmp_path / "site-packages"
    write_dist(site, "app", "1.0", requires=("packaging", "ghost"))

    mocked_version = mocker.patch("pipdeptree._models.package.version", side_effect=AssertionError)
    mocked_import = mocker.patch("pipdeptree._models.package.import_module", side_effect=AssertionError)

    code, out, _ = run_cli(["--json", "--path", str(site)], capsys)

    assert code == 0
    assert dep_versions(json_report(out)) == {"packaging": "?", "ghost": "?"}
    mocked_version.assert_not_called()
    mocked_import.assert_not_called()


def test_path_reverse_missing_root_shows_question(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    site = tmp_path / "site-packages"
    write_dist(site, "app", "1.0", requires=("ghost>=2.0",))

    code, out, _ = run_cli(["--reverse", "--path", str(site)], capsys)

    assert code == 0
    assert "ghost==?" in out
    assert "app==1.0 [requires: ghost>=2.0]" in out


def test_path_warn_fail_text_warns_on_missing_and_exits_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    site = tmp_path / "site-packages"
    write_dist(site, "app", "1.0", requires=("ghost>=2.0",))

    code, out, err = run_cli(["--path", str(site), "--warn", "fail"], capsys)

    assert code == 1
    assert "ghost [required: >=2.0, installed: ?]" in out
    assert "Possibly conflicting dependencies found" in err
    assert "ghost" in err


def test_path_warn_silence_prints_no_stderr_and_exits_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    site = tmp_path / "site-packages"
    write_dist(site, "app", "1.0", requires=("ghost",))

    code, _, err = run_cli(["--path", str(site), "--warn", "silence"], capsys)

    assert code == 0
    assert err == ""


def test_path_warn_fail_is_ignored_for_json_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    site = tmp_path / "site-packages"
    write_dist(site, "app", "1.0", requires=("ghost",))

    code, out, err = run_cli(["--json", "--path", str(site), "--warn", "fail"], capsys)

    assert code == 0
    assert err == ""
    assert dep_versions(json_report(out))["ghost"] == "?"


# ---------------------------------------------------------------------------------------------------------------------
# multiple paths and symlinks
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("first_name", "first_version", "second_name", "second_version", "expected_version"),
    [
        ("bar", "1.0", "BAR", "9.9", "1.0"),
        ("BAR", "9.9", "bar", "1.0", "9.9"),
    ],
)
def test_multiple_paths_first_directory_wins(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    first_name: str,
    first_version: str,
    second_name: str,
    second_version: str,
    expected_version: str,
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    write_dist(first, first_name, first_version)
    write_dist(second, second_name, second_version)
    write_dist(second, "side", "0.9")

    code, out, _ = run_cli(
        ["--json", "--path", str(first), "--path", str(second)], capsys
    )

    assert code == 0
    report = json_report(out)
    by_key = {entry["package"]["key"]: entry["package"] for entry in report}
    assert set(by_key) == {"bar", "side"}
    assert by_key["bar"]["installed_version"] == expected_version


def test_path_symlink_report_equals_resolved_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    release = tmp_path / "releases" / "A"
    write_dist(release, "app", "1.0", requires=("lib>=1",))
    write_dist(release, "lib", "1.0")
    link = tmp_path / "current"
    link.symlink_to(release, target_is_directory=True)

    code_link, out_link, _ = run_cli(["--json", "--path", str(link)], capsys)
    code_real, out_real, _ = run_cli(["--json", "--path", str(release)], capsys)

    assert (code_link, code_real) == (0, 0)
    assert json_report(out_link) == json_report(out_real)

    _, text_link, _ = run_cli(["--path", str(link)], capsys)
    _, text_real, _ = run_cli(["--path", str(release)], capsys)
    assert text_link == text_real


def test_path_symlink_swap_is_recognized_by_next_call(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    release_a = tmp_path / "releases" / "A"
    release_b = tmp_path / "releases" / "B"
    write_dist(release_a, "app", "1.0", requires=("lib>=1", "ghost"))
    write_dist(release_a, "lib", "1.0")
    write_dist(release_b, "app", "2.0", requires=("lib>=2",))
    write_dist(release_b, "lib", "2.0")

    link = tmp_path / "current"
    link.symlink_to(release_a, target_is_directory=True)

    code, out, _ = run_cli(["--json", "--path", str(link)], capsys)
    assert code == 0
    assert json_report(out)[0]["package"]["installed_version"] == "1.0"

    # Atomically replace the symlink with one pointing at release B.
    new_link = tmp_path / "current-new"
    new_link.symlink_to(release_b, target_is_directory=True)
    os.replace(new_link, link)
    assert os.readlink(link) == str(release_b)

    code, out, err = run_cli(["--json", "--path", str(link)], capsys)
    assert code == 0
    assert err == ""
    report = json_report(out)
    assert report[0]["package"]["installed_version"] == "2.0"
    assert "ghost" not in dep_versions(report)


def test_discovery_pins_symlink_before_scanning(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    import pipdeptree._discovery as discovery

    target_a = tmp_path / "A"
    target_b = tmp_path / "B"
    write_dist(target_a, "app", "1.0")
    write_dist(target_b, "app", "2.0")
    link = tmp_path / "current"
    link.symlink_to(target_a, target_is_directory=True)

    real_distributions = discovery.distributions
    seen_paths: dict[str, list[str]] = {}

    def spy(path: list[str]) -> Any:
        seen_paths["path"] = list(path)
        # Simulate the deployer swapping the link while the command is reading metadata: the pin
        # was taken before this call, so the scan must still cover target A.
        link.unlink()
        link.symlink_to(target_b, target_is_directory=True)
        return real_distributions(path=path)

    mocker.patch.object(discovery, "distributions", side_effect=spy)

    dists = discovery.get_installed_distributions(supplied_paths=[str(link)])

    assert seen_paths["path"] == [str(target_a.resolve())]
    assert len(dists) == 1
    assert dists[0].version == "1.0"


# ---------------------------------------------------------------------------------------------------------------------
# licenses
# ---------------------------------------------------------------------------------------------------------------------


def test_path_license_expression_takes_precedence_over_classifier(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    site = tmp_path / "site-packages"
    write_dist(
        site,
        "app",
        "1.0",
        license_expression="MIT",
        classifiers=("License :: OSI Approved :: Apache Software License",),
    )

    _, out, _ = run_cli(["--license", "-a", "--path", str(site)], capsys)

    line = next(line for line in out.splitlines() if line.startswith("app==1.0"))
    assert line == "app==1.0 (MIT)"


def test_path_license_uses_selected_classifier(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    site = tmp_path / "site-packages"
    write_dist(site, "lib", "1.0", classifiers=("License :: OSI Approved :: BSD License",))

    _, out, _ = run_cli(["--license", "-a", "--path", str(site)], capsys)

    assert "lib==1.0 (BSD License)" in out


def test_path_license_unknown_without_expression_or_classifier(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    site = tmp_path / "site-packages"
    write_dist(site, "plain", "1.0")

    _, out, _ = run_cli(["--license", "-a", "--path", str(site)], capsys)

    assert "plain==1.0 (Unknown license)" in out


def test_path_license_reverse_missing_root_is_unknown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    site = tmp_path / "site-packages"
    write_dist(site, "app", "1.0", requires=("ghost",))

    _, out, _ = run_cli(["--reverse", "--license", "--path", str(site)], capsys)

    assert "ghost==? (Unknown license)" in out


def test_path_license_comes_from_selected_dist_not_runner_environment(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The runner environment ships its own packaging with a License-Expression; the selected
    # directory's packaging only declares a distinctive classifier.
    site = tmp_path / "site-packages"
    write_dist(
        site,
        "packaging",
        "24.1",
        classifiers=("License :: Mozilla Public License 2.0 (MPL 2.0)",),
    )

    _, out, _ = run_cli(["--license", "-a", "--path", str(site)], capsys)

    assert "packaging==24.1 (Mozilla Public License 2.0 (MPL 2.0))" in out
    assert "Apache-2.0 OR BSD-2-Clause" not in out


# ---------------------------------------------------------------------------------------------------------------------
# freeze
# ---------------------------------------------------------------------------------------------------------------------


def test_path_freeze_uses_direct_url_json_and_preserves_hashes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    site = tmp_path / "site-packages"
    write_dist(site, "urlpkg", "1.0", direct_url={"url": "https://example.com/urlpkg-1.0.tar.gz"})
    write_dist(
        site,
        "hashpkg",
        "1.0",
        direct_url={
            "url": "https://example.com/hashpkg.whl",
            "archive_info": {"hashes": {"sha256": "abcd1234"}},
        },
    )
    write_dist(
        site,
        "vcspkg",
        "1.0",
        direct_url={
            "url": "https://github.com/o/vcspkg.git",
            "vcs_info": {"vcs": "git", "commit_id": "0123456789abcdef0123456789abcdef01234567"},
        },
    )
    write_dist(site, "editpkg", "1.0", direct_url={"url": "file:///srv/src/editpkg", "dir_info": {"editable": True}})
    write_dist(site, "plainpkg", "1.0")
    write_dist(site, "badpkg", "1.0", direct_url_text="{not json")
    write_dist(site, "dirpkg", "1.0", direct_url_is_dir=True)

    code, out, err = run_cli(["--freeze", "-a", "--path", str(site)], capsys)

    assert code == 0
    assert err == ""
    lines = {line.strip() for line in out.splitlines() if line.strip()}
    assert "urlpkg @ https://example.com/urlpkg-1.0.tar.gz" in lines
    assert "hashpkg @ https://example.com/hashpkg.whl#sha256=abcd1234" in lines
    assert "vcspkg @ git+https://github.com/o/vcspkg.git@0123456789abcdef0123456789abcdef01234567" in lines
    assert "editpkg==1.0" in lines
    assert "plainpkg==1.0" in lines
    assert "badpkg==1.0" in lines
    assert "dirpkg==1.0" in lines
    assert not any(line.startswith("# Editable") or line.startswith("-e") for line in lines)


def test_path_freeze_never_falls_back_to_egg_link(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], mocker: MockerFixture
) -> None:
    site = tmp_path / "site-packages"
    write_dist(site, "eggpkg", "1.0")
    # An egg-link next to the metadata must not become the source of the freeze line.
    (site / "eggpkg.egg-link").write_text("/nowhere/egg-source\n", encoding="utf-8")
    mocked_egg_link = mocker.patch(
        "pipdeptree._freeze.egg_link_path_from_sys_path", side_effect=AssertionError
    )

    code, out, _ = run_cli(["--freeze", "-a", "--path", str(site)], capsys)

    assert code == 0
    assert "eggpkg==1.0" in {line.strip() for line in out.splitlines()}
    mocked_egg_link.assert_not_called()


def test_path_freeze_same_dist_renders_identically_everywhere(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    site = tmp_path / "site-packages"
    write_dist(site, "app", "1.0", requires=("lib",))
    write_dist(site, "lib", "1.0", direct_url={"url": "https://example.com/lib-1.0.tar.gz"})

    _, out, _ = run_cli(["--freeze", "-a", "--path", str(site)], capsys)

    lib_lines = [line.strip() for line in out.splitlines() if line.strip().startswith("lib @")]
    assert lib_lines == ["lib @ https://example.com/lib-1.0.tar.gz"] * 2


def test_path_freeze_missing_package_line_is_name_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    site = tmp_path / "site-packages"
    write_dist(site, "app", "1.0", requires=("ghost",))

    _, out, _ = run_cli(["--freeze", "-a", "--path", str(site)], capsys)

    assert "ghost" in {line.strip() for line in out.splitlines()}
    assert not any(line.strip().startswith("ghost==") for line in out.splitlines())


def test_path_freeze_same_name_in_multiple_dirs_uses_first_dir_source(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    write_dist(first, "foo-bar", "1.0", direct_url={"url": "https://example.com/first-1.0.tar.gz"})
    write_dist(second, "Foo_Bar", "9.9", direct_url={"url": "https://example.com/second-9.9.tar.gz"})

    code, out, _ = run_cli(
        ["--freeze", "-a", "--path", str(first), "--path", str(second)], capsys
    )

    assert code == 0
    lines = {line.strip() for line in out.splitlines() if line.strip()}
    assert "foo-bar @ https://example.com/first-1.0.tar.gz" in lines
    assert not any("second-9.9" in line or line.startswith("Foo_Bar") for line in lines)


# ---------------------------------------------------------------------------------------------------------------------
# process-level guarantees
# ---------------------------------------------------------------------------------------------------------------------


def test_repeated_main_calls_each_have_their_own_report_and_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing_site = tmp_path / "missing"
    write_dist(missing_site, "app", "1.0", requires=("ghost>=2",))
    clean_site = tmp_path / "clean"
    write_dist(clean_site, "app", "2.0", requires=("lib>=2",))
    write_dist(clean_site, "lib", "2.0")

    code1, out1, err1 = run_cli(["--path", str(missing_site), "--warn", "fail"], capsys)
    assert code1 == 1
    assert "app==1.0" in out1
    assert "ghost" in err1

    code2, out2, err2 = run_cli(["--path", str(clean_site), "--warn", "fail"], capsys)
    assert code2 == 0
    assert "app==2.0" in out2
    assert err2 == ""

    code3, out3, err3 = run_cli(["--path", str(missing_site)], capsys)
    assert code3 == 0
    assert "app==1.0" in out3
    assert "ghost" in err3  # default suppress still shows warnings

    code4, out4, _ = run_cli(["--json", "--path", str(clean_site), "--warn", "fail"], capsys)
    assert code4 == 0
    assert json_report(out4)[0]["package"]["installed_version"] == "2.0"


def test_path_check_does_not_mutate_sys_path(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    site = tmp_path / "site-packages"
    write_dist(site, "app", "1.0", requires=("ghost",))
    before = list(sys.path)

    code, _, _ = run_cli(["--json", "--path", str(site)], capsys)

    assert code == 0
    assert list(sys.path) == before
