from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from pipdeptree.__main__ import main
from pipdeptree._audit import (
    AuditConfigurationError,
    AuditRoot,
    AuditRootError,
    AuditRootNotFoundError,
    discover_audit_dists,
    normalize_audit_roots,
    parse_audit_root,
    render_audit_root,
    run_audit,
    validate_audit_options,
)
from pipdeptree._cli import get_options
from pipdeptree._warning import WarningType

if TYPE_CHECKING:
    from pipdeptree._models import PackageDAG


def write_dist(
    site_dir: Path,
    name: str,
    version: str,
    requires: tuple[str, ...] = (),
    extras: tuple[str, ...] = (),
) -> Path:
    """Create a ``.dist-info`` directory with a METADATA file describing the given distribution."""
    dist_dir = site_dir / f"{name.replace('.', '-')}-{version}.dist-info"
    dist_dir.mkdir(parents=True, exist_ok=True)
    lines = ["Metadata-Version: 2.3", f"Name: {name}", f"Version: {version}"]
    lines.extend(f"Requires-Dist: {requirement}" for requirement in requires)
    lines.extend(f"Provides-Extra: {extra}" for extra in extras)
    (dist_dir / "METADATA").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dist_dir


def audit_entry(report: dict[str, list[dict[str, object]]], root: str, package: str) -> dict[str, object]:
    entries = report[root]
    return next(entry for entry in entries if entry["package"]["key"] == package)  # type: ignore[index]


def edge_keys(entry: dict[str, object]) -> set[str]:
    return {dependency["key"] for dependency in entry["dependencies"]}  # type: ignore[index]


# ---------------------------------------------------------------------------------------------------------------------
# root parsing and normalization
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("app", AuditRoot(name="app", extras=frozenset())),
        ("App", AuditRoot(name="app", extras=frozenset())),
        ("foo..BAR__baz", AuditRoot(name="foo-bar-baz", extras=frozenset())),
        ("app[tls]", AuditRoot(name="app", extras=frozenset({"tls"}))),
        ("App[TLS, tls, Cert]", AuditRoot(name="app", extras=frozenset({"tls", "cert"}))),
        ("app[ b , B ]", AuditRoot(name="app", extras=frozenset({"b"}))),
        ("app[a-b.c_d]", AuditRoot(name="app", extras=frozenset({"a-b-c-d"}))),
    ],
)
def test_parse_audit_root_normalizes(raw: str, expected: AuditRoot) -> None:
    assert parse_audit_root(raw) == expected


def test_parse_audit_root_key_is_sorted_and_deduped() -> None:
    assert parse_audit_root("app[z,a,z,b]").key == "app[a,b,z]"
    assert parse_audit_root("app").key == "app"


@pytest.mark.parametrize("raw", ["bad name", "app[]", "app[x,]", "app[", "app]", "app[,x]", "app[x y]", "app[!x]"])
def test_parse_audit_root_rejects_bad_format(raw: str) -> None:
    with pytest.raises(AuditRootError):
        parse_audit_root(raw)


def test_normalize_audit_roots_deduplicates() -> None:
    roots = normalize_audit_roots(["App[TLS, tls]", "app[tls]", "other"])
    assert [root.key for root in roots] == ["app[tls]", "other"]


def test_render_audit_root() -> None:
    assert render_audit_root("app", frozenset()) == "app"
    assert render_audit_root("app", frozenset({"z", "a"})) == "app[a,z]"


# ---------------------------------------------------------------------------------------------------------------------
# metadata discovery
# ---------------------------------------------------------------------------------------------------------------------


def test_discover_audit_dists_uses_fake_dist(fake_dist: Path) -> None:
    dists = discover_audit_dists([str(fake_dist.parent)])

    assert set(dists) == {"bar"}
    assert dists["bar"].version == "2.4.5"
    assert dists["bar"].requires == ()


def test_discover_audit_dists_accepts_dist_info_path_directly(fake_dist: Path) -> None:
    dists = discover_audit_dists([str(fake_dist)])

    assert set(dists) == {"bar"}


def test_discover_audit_dists_reads_egg_info(tmp_path: Path) -> None:
    egg_info = tmp_path / "foo-1.0.egg-info"
    egg_info.mkdir()
    (egg_info / "METADATA").write_text("Metadata-Version: 2.3\nName: foo\nVersion: 1.0\n", encoding="utf-8")

    assert set(discover_audit_dists([str(tmp_path)])) == {"foo"}


def test_discover_audit_dists_first_directory_wins(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    write_dist(first, "bar", "1.0")
    write_dist(second, "BAR", "9.9")

    dists = discover_audit_dists([str(first), str(second)])

    assert dists["bar"].version == "1.0"


def test_discover_audit_dists_skips_metadata_without_name(tmp_path: Path) -> None:
    broken = tmp_path / "broken-1.0.dist-info"
    broken.mkdir()
    (broken / "METADATA").write_text("Metadata-Version: 2.3\nVersion: 1.0\n", encoding="utf-8")

    assert discover_audit_dists([str(tmp_path)]) == {}


def test_discover_audit_dists_opens_each_metadata_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    site_dir = tmp_path / "site-packages"
    write_dist(site_dir, "app", "1.0", requires=("bar",))
    write_dist(site_dir, "bar", "2.0")

    opens: list[str] = []
    original_open = Path.open

    def tracking_open(self: Path, *args: object, **kwargs: object) -> object:
        if self.name == "METADATA":
            opens.append(str(self))
        return original_open(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "open", tracking_open)

    dists = discover_audit_dists([str(site_dir), str(site_dir)])
    run_audit(normalize_audit_roots(["app"]), dists, WarningType.SILENCE)

    assert sorted(opens) == sorted(set(opens))
    assert len(opens) == 2


def test_discover_audit_dists_parses_requirements_and_extras(tmp_path: Path) -> None:
    write_dist(
        tmp_path,
        "app",
        "1.0",
        requires=("bar>=1", "certifi ; extra == 'tls'"),
        extras=("tls",),
    )

    dist = discover_audit_dists([str(tmp_path)])["app"]

    assert dist.extras == frozenset({"tls"})
    assert [requirement.name for requirement in dist.requires] == ["bar", "certifi"]


# ---------------------------------------------------------------------------------------------------------------------
# audit semantics
# ---------------------------------------------------------------------------------------------------------------------


def _basic_site(tmp_path: Path) -> Path:
    site_dir = tmp_path / "site-packages"
    write_dist(site_dir, "app", "1.0", requires=("base", "tls-lib ; extra == 'tls'"), extras=("tls",))
    write_dist(site_dir, "base", "3.0", requires=("shared>=1.0",))
    write_dist(site_dir, "tls-lib", "2.5")
    write_dist(site_dir, "shared", "1.5")
    return site_dir


def test_run_audit_without_extra_skips_extra_gated_edges(tmp_path: Path) -> None:
    site_dir = _basic_site(tmp_path)
    dists = discover_audit_dists([str(site_dir)])

    report, exit_code = run_audit(normalize_audit_roots(["app"]), dists, WarningType.SUPPRESS)
    parsed = json.loads(report)

    assert exit_code == 0
    assert set(parsed) == {"app"}
    assert {entry["package"]["key"] for entry in parsed["app"]} == {"app", "base", "shared"}
    assert edge_keys(audit_entry(parsed, "app", "app")) == {"base"}


def test_run_audit_with_extra_activates_gated_edges(tmp_path: Path) -> None:
    site_dir = _basic_site(tmp_path)
    dists = discover_audit_dists([str(site_dir)])

    report, _ = run_audit(normalize_audit_roots(["app[TLS]"]), dists, WarningType.SILENCE)
    parsed = json.loads(report)

    assert set(parsed) == {"app[tls]"}
    assert {entry["package"]["key"] for entry in parsed["app[tls]"]} == {
        "app",
        "base",
        "shared",
        "tls-lib",
    }
    assert edge_keys(audit_entry(parsed, "app[tls]", "app")) == {"base", "tls-lib"}


def test_run_audit_markers_evaluate_against_runtime(tmp_path: Path) -> None:
    site_dir = tmp_path / "site-packages"
    write_dist(
        site_dir,
        "app",
        "1.0",
        requires=(
            "always ; python_version >= '3'",
            "never ; python_version < '3'",
            "no-platform ; sys_platform == 'definitely-not-a-platform'",
        ),
    )
    write_dist(site_dir, "always", "1.0")
    write_dist(site_dir, "never", "1.0")
    write_dist(site_dir, "no-platform", "1.0")
    dists = discover_audit_dists([str(site_dir)])

    report, _ = run_audit(normalize_audit_roots(["app"]), dists, WarningType.SILENCE)
    parsed = json.loads(report)

    assert edge_keys(audit_entry(parsed, "app", "app")) == {"always"}


def test_run_audit_extra_only_activates_through_effective_incoming_edges(tmp_path: Path) -> None:
    site_dir = tmp_path / "site-packages"
    write_dist(
        site_dir,
        "app",
        "1.0",
        requires=("a[x]",),
    )
    write_dist(
        site_dir,
        "a",
        "1.0",
        requires=(
            "plain",
            "x-only ; extra == 'x'",
            "y-only ; extra == 'y'",
        ),
        extras=("x", "y"),
    )
    write_dist(site_dir, "plain", "1.0")
    write_dist(site_dir, "x-only", "1.0")
    write_dist(site_dir, "y-only", "1.0")
    dists = discover_audit_dists([str(site_dir)])

    report, _ = run_audit(normalize_audit_roots(["app"]), dists, WarningType.SILENCE)
    parsed = json.loads(report)

    assert edge_keys(audit_entry(parsed, "app", "a")) == {"plain", "x-only"}


def test_run_audit_cycle_cannot_activate_sourceless_extra(tmp_path: Path) -> None:
    site_dir = tmp_path / "site-packages"
    write_dist(site_dir, "app", "1.0", requires=("a",))
    write_dist(
        site_dir,
        "a",
        "1.0",
        requires=("b", "z-only ; extra == 'z'"),
        extras=("z",),
    )
    write_dist(site_dir, "b", "1.0", requires=("a",))
    write_dist(site_dir, "z-only", "1.0")
    dists = discover_audit_dists([str(site_dir)])

    report, _ = run_audit(normalize_audit_roots(["app"]), dists, WarningType.SILENCE)
    parsed = json.loads(report)

    assert edge_keys(audit_entry(parsed, "app", "a")) == {"b"}


def test_run_audit_extra_requested_along_another_path_counts(tmp_path: Path) -> None:
    site_dir = tmp_path / "site-packages"
    write_dist(site_dir, "app", "1.0", requires=("a", "b"))
    write_dist(
        site_dir,
        "a",
        "1.0",
        requires=("z-only ; extra == 'z'",),
        extras=("z",),
    )
    write_dist(site_dir, "b", "1.0", requires=("a[z]",))
    write_dist(site_dir, "z-only", "1.0")
    dists = discover_audit_dists([str(site_dir)])

    report, _ = run_audit(normalize_audit_roots(["app"]), dists, WarningType.SILENCE)
    parsed = json.loads(report)

    assert edge_keys(audit_entry(parsed, "app", "a")) == {"z-only"}


def test_run_audit_duplicate_edge_listed_once(tmp_path: Path) -> None:
    site_dir = tmp_path / "site-packages"
    write_dist(site_dir, "app", "1.0", requires=("bar", "bar"))
    write_dist(site_dir, "bar", "1.0")
    dists = discover_audit_dists([str(site_dir)])

    report, _ = run_audit(normalize_audit_roots(["app"]), dists, WarningType.SILENCE)
    parsed = json.loads(report)

    assert edge_keys(audit_entry(parsed, "app", "app")) == {"bar"}


def test_run_audit_missing_package_kept_with_question_mark_version(tmp_path: Path) -> None:
    site_dir = tmp_path / "site-packages"
    write_dist(site_dir, "app", "1.0", requires=("missing==5",))
    dists = discover_audit_dists([str(site_dir)])

    report, exit_code = run_audit(normalize_audit_roots(["app"]), dists, WarningType.SILENCE)
    parsed = json.loads(report)
    edge = audit_entry(parsed, "app", "app")["dependencies"][0]

    assert exit_code == 0
    assert edge == {
        "key": "missing",
        "package_name": "missing",
        "installed_version": "?",
        "required_version": "==5",
    }
    assert {entry["package"]["key"] for entry in parsed["app"]} == {"app"}


def test_run_audit_conflicting_version_is_reported(tmp_path: Path) -> None:
    site_dir = tmp_path / "site-packages"
    write_dist(site_dir, "app", "1.0", requires=("bar>=5",))
    write_dist(site_dir, "bar", "1.0")
    dists = discover_audit_dists([str(site_dir)])

    report, exit_code = run_audit(normalize_audit_roots(["app"]), dists, WarningType.FAIL)
    parsed = json.loads(report)

    assert exit_code == 1
    assert edge_keys(audit_entry(parsed, "app", "app")) == {"bar"}
    assert audit_entry(parsed, "app", "bar")["package"]["installed_version"] == "1.0"


def test_run_audit_warn_modes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    site_dir = tmp_path / "site-packages"
    write_dist(site_dir, "app", "1.0", requires=("missing",))
    dists = discover_audit_dists([str(site_dir)])
    roots = normalize_audit_roots(["app"])

    _, suppress_code = run_audit(roots, dists, WarningType.SUPPRESS)
    suppress_capture = capsys.readouterr()
    assert suppress_code == 0
    assert "app" in suppress_capture.err
    assert "missing" in suppress_capture.err

    _, fail_code = run_audit(roots, dists, WarningType.FAIL)
    fail_capture = capsys.readouterr()
    assert fail_code == 1
    assert "app" in fail_capture.err
    assert "missing" in fail_capture.err

    _, silence_code = run_audit(roots, dists, WarningType.SILENCE)
    silence_capture = capsys.readouterr()
    assert silence_code == 0
    assert not silence_capture.err


def test_run_audit_multi_root_entries_match_solo_runs(tmp_path: Path) -> None:
    site_dir = _basic_site(tmp_path)
    dists = discover_audit_dists([str(site_dir)])

    solo_report, _ = run_audit(normalize_audit_roots(["app"]), dists, WarningType.SILENCE)
    combined_report, _ = run_audit(normalize_audit_roots(["app[tls]", "app"]), dists, WarningType.SILENCE)

    solo = json.loads(solo_report)
    combined = json.loads(combined_report)
    assert combined["app"] == solo["app"]
    assert set(combined) == {"app", "app[tls]"}


def test_run_audit_root_order_does_not_change_report(tmp_path: Path) -> None:
    site_dir = tmp_path / "site-packages"
    write_dist(site_dir, "app", "1.0", requires=("shared",))
    write_dist(site_dir, "other", "1.0", requires=("shared>=2",))
    write_dist(site_dir, "shared", "1.0")
    dists = discover_audit_dists([str(site_dir)])

    first = json.loads(run_audit(normalize_audit_roots(["app", "other"]), dists, WarningType.SILENCE)[0])
    second = json.loads(run_audit(normalize_audit_roots(["other", "app"]), dists, WarningType.SILENCE)[0])

    assert first == second


def test_run_audit_unknown_root_and_undeclared_extra_fail(tmp_path: Path) -> None:
    site_dir = _basic_site(tmp_path)
    dists = discover_audit_dists([str(site_dir)])

    with pytest.raises(AuditRootNotFoundError):
        run_audit(normalize_audit_roots(["missing"]), dists, WarningType.SILENCE)
    with pytest.raises(AuditRootNotFoundError):
        run_audit(normalize_audit_roots(["app[nope]"]), dists, WarningType.SILENCE)


def test_run_audit_against_example_dag(tmp_path: Path, example_dag: PackageDAG) -> None:
    site_dir = tmp_path / "site-packages"
    for node, children in example_dag._obj.items():  # noqa: SLF001
        requires = tuple(
            f"{child.project_name}{child.version_spec}" for child in children if child.version_spec is not None
        )
        write_dist(site_dir, node.project_name, node.version, requires=requires)
    dists = discover_audit_dists([str(site_dir)])

    report, exit_code = run_audit(normalize_audit_roots(["a", "g"]), dists, WarningType.FAIL)
    parsed = json.loads(report)

    assert exit_code == 0
    assert {entry["package"]["key"] for entry in parsed["a"]} == {"a", "b", "c", "d", "e"}
    assert {entry["package"]["key"] for entry in parsed["g"]} == {"b", "d", "e", "f", "g"}


# ---------------------------------------------------------------------------------------------------------------------
# command line integration
# ---------------------------------------------------------------------------------------------------------------------


def _audit_argv(site_dir: Path, *extra: str) -> list[str]:
    return ["--path", str(site_dir), "--json", *extra]


def test_cli_audit_default_suppress_warns_but_exits_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    site_dir = tmp_path / "site-packages"
    write_dist(site_dir, "app", "1.0", requires=("missing",))

    exit_code = main(_audit_argv(site_dir, "--audit-root", "app"))
    captured = capsys.readouterr()

    assert exit_code == 0
    parsed = json.loads(captured.out)
    assert set(parsed) == {"app"}
    assert "app" in captured.err
    assert "missing" in captured.err


def test_cli_audit_fail_keeps_full_json_and_exits_one(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    site_dir = tmp_path / "site-packages"
    write_dist(site_dir, "app", "1.0", requires=("missing",))

    exit_code = main(_audit_argv(site_dir, "--warn", "fail", "--audit-root", "app"))
    captured = capsys.readouterr()

    assert exit_code == 1
    parsed = json.loads(captured.out)
    assert edge_keys(audit_entry(parsed, "app", "app")) == {"missing"}
    assert "app" in captured.err
    assert "missing" in captured.err


def test_cli_audit_silence_prints_nothing_on_stderr(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    site_dir = tmp_path / "site-packages"
    write_dist(site_dir, "app", "1.0", requires=("missing",))

    exit_code = main(_audit_argv(site_dir, "--warn", "silence", "--audit-root", "app"))
    captured = capsys.readouterr()

    assert exit_code == 0
    assert json.loads(captured.out)
    assert not captured.err


def test_cli_audit_normalizes_root_key(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    site_dir = _basic_site(tmp_path)

    exit_code = main(_audit_argv(site_dir, "--audit-root", "App[TLS, tls]"))
    captured = capsys.readouterr()

    assert exit_code == 0
    assert set(json.loads(captured.out)) == {"app[tls]"}


@pytest.mark.parametrize(
    "arguments",
    [
        ["--audit-root", "bad name"],
        ["--audit-root", "app[]"],
        ["--audit-root", "missing"],
        ["--audit-root", "app[unknown]"],
    ],
)
def test_cli_audit_bad_root_exits_two_with_empty_stdout(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
) -> None:
    site_dir = _basic_site(tmp_path)

    exit_code = main(_audit_argv(site_dir, *arguments))
    captured = capsys.readouterr()

    assert exit_code == 2
    assert not captured.out
    assert captured.err


def test_cli_audit_requires_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    site_dir = _basic_site(tmp_path)

    exit_code = main(["--path", str(site_dir), "--audit-root", "app"])
    captured = capsys.readouterr()

    assert exit_code == 2
    assert not captured.out


def test_cli_audit_requires_path(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["--json", "--audit-root", "app"])
    captured = capsys.readouterr()

    assert exit_code == 2
    assert not captured.out


@pytest.mark.parametrize(
    "arguments",
    [
        ["--freeze"],
        ["--packages", "app"],
        ["--exclude", "app"],
        ["--reverse"],
        ["--all"],
        ["--depth", "1"],
    ],
)
def test_cli_audit_rejects_other_options(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
) -> None:
    site_dir = _basic_site(tmp_path)

    exit_code = main(_audit_argv(site_dir, "--audit-root", "app", *arguments))
    captured = capsys.readouterr()

    assert exit_code == 2
    assert not captured.out


@pytest.mark.parametrize("arguments", [["--json-tree"], ["--mermaid"]])
def test_cli_audit_rejects_conflicting_render_options(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
) -> None:
    site_dir = _basic_site(tmp_path)

    with pytest.raises(SystemExit, match="2"):
        main(_audit_argv(site_dir, "--audit-root", "app", *arguments))
    assert not capsys.readouterr().out


def test_cli_audit_multiple_roots_and_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    write_dist(first, "app", "1.0", requires=("bar",))
    write_dist(second, "bar", "1.0")

    exit_code = main([
        "--path",
        str(first),
        "--path",
        str(second),
        "--json",
        "--audit-root",
        "app",
        "--audit-root",
        "bar",
    ])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert set(json.loads(captured.out)) == {"app", "bar"}


def test_cli_audit_rejects_local_only_via_parser(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    site_dir = _basic_site(tmp_path)

    with pytest.raises(SystemExit, match="2"):
        main(_audit_argv(site_dir, "--audit-root", "app", "--local-only"))
    assert not capsys.readouterr().out


def test_cli_audit_rejects_user_only_via_parser(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    site_dir = _basic_site(tmp_path)

    with pytest.raises(SystemExit, match="2"):
        main(_audit_argv(site_dir, "--audit-root", "app", "--user-only"))
    assert not capsys.readouterr().out


def test_cli_audit_rejects_custom_python(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    site_dir = _basic_site(tmp_path)

    exit_code = main(_audit_argv(site_dir, "--audit-root", "app", "--python", "/custom/python"))
    captured = capsys.readouterr()

    assert exit_code == 2
    assert not captured.out


def test_cli_audit_help_mentions_audit_root() -> None:
    with pytest.raises(SystemExit, match="0"):
        main(["--help"])


def test_validate_audit_options_directly() -> None:
    valid = get_options(["--path", "site-packages", "--json", "--audit-root", "app"])
    validate_audit_options(valid)

    without_json = get_options(["--path", "site-packages", "--audit-root", "app"])
    with pytest.raises(AuditConfigurationError):
        validate_audit_options(without_json)

    without_path = get_options(["--json", "--audit-root", "app"])
    with pytest.raises(AuditConfigurationError):
        validate_audit_options(without_path)


def test_parser_audit_root_defaults_to_none() -> None:
    assert get_options([]).audit_root is None
    options = get_options(["--audit-root", "a", "--audit-root", "b[c]"])
    assert options.audit_root == ["a", "b[c]"]
