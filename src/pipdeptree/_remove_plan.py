"""
Simulate the impact of uninstalling the first-ranked copy of named distributions.

The ``--remove-plan LABEL=NAME[,NAME...]`` mode answers, for every repeated plan label, two questions:

* ``broken`` -- ``[.dist-info path, original Requires-Dist string]`` pairs for dependencies of the post-uninstall
  first-ranked distributions whose first-ranked endpoint changed and are then unsatisfied;
* ``shared`` -- RECORD file paths registered both by a removed distribution and by a distribution that remains
  (later-ranked same-name copies count as remaining owners).

Only the ``.dist-info`` directories directly inside the supplied ``--path`` directories are considered. Distribution
code is never imported and the environment is never modified. Each ``METADATA`` and ``RECORD`` file is read at most
once; the discovered list and the file index are built once and shared by every plan.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from dataclasses import dataclass, field
from email.errors import MessageError
from email.parser import BytesParser
from typing import TYPE_CHECKING

from packaging.markers import default_environment
from packaging.requirements import InvalidRequirement, Requirement
from packaging.version import InvalidVersion, Version

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pipdeptree._cli import Options

# A plan package name: an alphanumeric first character followed by alphanumerics, dots, underscores or hyphens.
_PLAN_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
# Consecutive ``-``, ``_`` and ``.`` characters fold into a single ``-`` after lowercasing.
_NAME_FOLD_RE = re.compile(r"[-_.]+")


class RemovePlanError(Exception):
    """Base class for ``--remove-plan`` rejections, all of which map to process exit code 2 with empty stdout."""


class RemovePlanParseError(RemovePlanError):
    """A ``--remove-plan`` value is malformed or repeats a label or normalized package name."""


class RemovePlanOptionsError(RemovePlanError):
    """The command line option combination or a ``--path`` value does not match the required interface."""


class RemovePlanDiscoveryError(RemovePlanError):
    """A scanned ``.dist-info`` is duplicated in its directory or its METADATA/RECORD is missing or invalid."""


class RemovePlanTargetError(RemovePlanError):
    """A package named by a plan has no discovered distribution in the supplied directories."""


def normalize_package_name(name: str) -> str:
    """Lowercase ``name`` and fold every run of ``-``/``_``/``.`` into a single ``-``."""
    return _NAME_FOLD_RE.sub("-", name.lower())


@dataclass(frozen=True)
class RemovePlan:
    """A parsed ``LABEL=NAME[,NAME...]`` argument with canonicalized, de-duplicated-within-plan names."""

    label: str
    names: tuple[str, ...]


@dataclass(frozen=True)
class PlanRequirement:
    """One ``Requires-Dist`` header: the original string as written in METADATA and its parsed form."""

    raw: str
    requirement: Requirement


@dataclass(frozen=True)
class RemovePlanDist:
    """The metadata of one ``.dist-info`` directory needed by plan analysis."""

    path: str
    name: str
    version: str
    requires: tuple[PlanRequirement, ...]
    #: Normalized absolute paths of every first-column entry of the distribution's RECORD.
    record_files: frozenset[str]


@dataclass(frozen=True)
class RemovePlanIndex:
    """
    The single discovery result shared by all plans.

    ``dists`` follows ``--path`` order and, within each directory, raw directory entry order. ``by_name`` references
    the same :class:`RemovePlanDist` instances in that order, and ``file_owners`` maps each RECORD path to the
    distributions registering it.
    """

    dists: tuple[RemovePlanDist, ...]
    by_name: dict[str, list[RemovePlanDist]] = field(default_factory=dict)
    file_owners: dict[str, list[RemovePlanDist]] = field(default_factory=dict)

    def original_first(self, name: str) -> RemovePlanDist | None:
        """Return the original first-ranked distribution for ``name`` (before any plan removals)."""
        entries = self.by_name.get(name)
        return entries[0] if entries else None


@dataclass(frozen=True)
class PlanView:
    """The identity and replacement result of one plan, shared by the broken-dependency and shared-file analyses."""

    plan: RemovePlan
    removed: tuple[RemovePlanDist, ...]
    removed_paths: frozenset[str]
    #: Post-uninstall first distribution for every discovered canonical name (``None`` when all copies are removed).
    post_first: Mapping[str, RemovePlanDist | None]


@dataclass
class PlanReport:
    """The JSON-ready result of one plan."""

    broken: list[list[str]]
    shared: dict[str, list[str]]

    @property
    def has_risk(self) -> bool:
        """Whether this plan produced at least one broken dependency or shared-file finding."""
        return bool(self.broken) or bool(self.shared)

    def as_json(self) -> dict[str, object]:
        """Return the JSON-serializable shape of the report (``broken`` and ``shared``)."""
        return {"broken": self.broken, "shared": self.shared}


def parse_remove_plans(values: Sequence[str]) -> list[RemovePlan]:
    """
    Parse repeated ``--remove-plan`` values.

    Labels must be non-empty and unique as given. Each comma-separated package name must match
    ``[A-Za-z0-9][A-Za-z0-9._-]*``; names are lowercased and runs of ``-_.`` folded to ``-``, and two names that
    normalize to the same key inside one plan are rejected.
    """
    plans: list[RemovePlan] = []
    seen_labels: set[str] = set()
    for value in values:
        if "=" not in value:
            msg = f"invalid --remove-plan value {value!r}: expected LABEL=NAME[,NAME...]"
            raise RemovePlanParseError(msg)
        label, name_list = value.split("=", 1)
        if not label:
            msg = f"invalid --remove-plan value {value!r}: label must be non-empty"
            raise RemovePlanParseError(msg)
        if label in seen_labels:
            msg = f"duplicate --remove-plan label {label!r}"
            raise RemovePlanParseError(msg)
        seen_labels.add(label)

        names: list[str] = []
        seen_names: set[str] = set()
        for raw_name in name_list.split(","):
            if _PLAN_NAME_RE.fullmatch(raw_name) is None:
                msg = (
                    f"invalid package name {raw_name!r} in plan {label!r}: "
                    "it must match [A-Za-z0-9][A-Za-z0-9._-]*"
                )
                raise RemovePlanParseError(msg)
            name = normalize_package_name(raw_name)
            if name in seen_names:
                msg = f"duplicate package name {raw_name!r} (normalizes to {name!r}) in plan {label!r}"
                raise RemovePlanParseError(msg)
            seen_names.add(name)
            names.append(name)
        plans.append(RemovePlan(label=label, names=tuple(names)))
    return plans


def validate_remove_plan_options(options: Options) -> None:
    """
    Ensure a remove-plan invocation uses exactly ``--remove-plan``, ``--path`` and ``--json``.

    :raises RemovePlanOptionsError: if ``--json`` or ``--path`` is missing or any other option deviates from its
        default (explicit ``--warn`` counts as an extra option even though the default namespace value is the string
        ``"suppress"``).
    """
    if not options.json:
        msg = "--remove-plan requires --json"
        raise RemovePlanOptionsError(msg)
    if not options.path:
        msg = "--remove-plan requires at least one --path"
        raise RemovePlanOptionsError(msg)

    # The default namespace value of --warn is the plain string "suppress"; an explicit flag converts it to an enum.
    defaults: dict[str, object] = {
        "python": sys.executable,
        "warn": "suppress",
        "encoding": sys.stdout.encoding,
        "all": False,
        "local_only": False,
        "user_only": False,
        "reverse": False,
        "packages": None,
        "exclude": None,
        "exclude_dependencies": False,
        "json_tree": False,
        "mermaid": False,
        "output_format": None,
        "depth": float("inf"),
        "license": False,
        "freeze": False,
        "audit_root": None,
    }
    for attribute, expected in defaults.items():
        if getattr(options, attribute) != expected:
            msg = "--remove-plan may only be combined with --path and --json"
            raise RemovePlanOptionsError(msg)


def normalize_site_dirs(raw_paths: Sequence[str]) -> list[str]:
    """
    Validate and collapse repeated ``--path`` directories.

    Every path must be absolute and an existing directory. ``.`` and ``..`` components are collapsed with
    :func:`os.path.normpath` (symlinks are not resolved), and after collapsing only the first occurrence is kept.
    """
    site_dirs: list[str] = []
    seen: set[str] = set()
    for raw_path in raw_paths:
        if not os.path.isabs(raw_path):
            msg = f"--path must be an existing absolute directory, got {raw_path!r}"
            raise RemovePlanOptionsError(msg)
        site_dir = os.path.normpath(raw_path)
        if site_dir in seen:
            continue
        if not os.path.isdir(site_dir):
            msg = f"--path directory does not exist or is not a directory: {raw_path!r}"
            raise RemovePlanOptionsError(msg)
        seen.add(site_dir)
        site_dirs.append(site_dir)
    if not site_dirs:
        msg = "--remove-plan requires at least one --path"
        raise RemovePlanOptionsError(msg)
    return site_dirs


def discover_remove_plan_index(site_dirs: Sequence[str]) -> RemovePlanIndex:
    """
    Discover every direct ``*.dist-info`` child of the supplied directories.

    Directories are processed in argument order (collapsed duplicates count once); within a directory entries are
    taken in raw directory order, never sorted. Two ``.dist-info`` directories carrying the same canonical
    distribution name inside one directory are a hard error. ``METADATA`` and ``RECORD`` are each opened once per
    distribution; missing, unreadable or structurally invalid files raise :class:`RemovePlanDiscoveryError`.
    """
    dists: list[RemovePlanDist] = []
    by_name: dict[str, list[RemovePlanDist]] = {}
    file_owners: dict[str, list[RemovePlanDist]] = {}
    seen_site_dirs: set[str] = set()
    names_per_dir: dict[str, set[str]] = {}

    for raw_site_dir in site_dirs:
        site_dir = os.path.normpath(raw_site_dir)
        if site_dir in seen_site_dirs:
            continue
        seen_site_dirs.add(site_dir)
        try:
            entries = list(os.scandir(site_dir))
        except OSError as exc:
            msg = f"cannot list --path directory {site_dir!r}: {exc}"
            raise RemovePlanDiscoveryError(msg) from exc

        dir_names = names_per_dir.setdefault(site_dir, set())
        for entry in entries:
            if not entry.name.endswith(".dist-info"):
                continue
            dist_path = os.path.normpath(entry.path)
            dist = _load_remove_plan_dist(dist_path)
            if dist.name in dir_names:
                msg = f"duplicate distribution {dist.name!r} in directory {site_dir!r}"
                raise RemovePlanDiscoveryError(msg)
            dir_names.add(dist.name)

            dists.append(dist)
            by_name.setdefault(dist.name, []).append(dist)
            for record_file in dist.record_files:
                file_owners.setdefault(record_file, []).append(dist)

    return RemovePlanIndex(dists=tuple(dists), by_name=by_name, file_owners=file_owners)


def _load_remove_plan_dist(dist_path: str) -> RemovePlanDist:
    metadata_path = os.path.join(dist_path, "METADATA")
    try:
        with open(metadata_path, "rb") as handle:
            message = BytesParser().parse(handle)
    except OSError as exc:
        msg = f"cannot read METADATA for {dist_path!r}: {exc}"
        raise RemovePlanDiscoveryError(msg) from exc
    except MessageError as exc:
        msg = f"invalid METADATA for {dist_path!r}: {exc}"
        raise RemovePlanDiscoveryError(msg) from exc

    raw_name = message.get("Name")
    raw_version = message.get("Version")
    if not raw_name or not raw_name.strip() or not raw_version or not raw_version.strip():
        msg = f"METADATA for {dist_path!r} is missing a non-empty Name or Version"
        raise RemovePlanDiscoveryError(msg)
    name = normalize_package_name(raw_name.strip())
    version = raw_version.strip()
    try:
        Version(version)
    except InvalidVersion as exc:
        msg = f"METADATA for {dist_path!r} has invalid Version {version!r}"
        raise RemovePlanDiscoveryError(msg) from exc

    requires: list[PlanRequirement] = []
    for raw_requirement in message.get_all("Requires-Dist", ()):
        try:
            parsed_requirement = Requirement(raw_requirement)
        except InvalidRequirement:
            # An unparseable requirement line cannot be evaluated and is not a structural METADATA failure.
            continue
        requires.append(PlanRequirement(raw=raw_requirement, requirement=parsed_requirement))

    record_files = _load_record_files(dist_path)
    return RemovePlanDist(
        path=dist_path,
        name=name,
        version=version,
        requires=tuple(requires),
        record_files=frozenset(record_files),
    )


def _load_record_files(dist_path: str) -> set[str]:
    record_path = os.path.join(dist_path, "RECORD")
    record_files: set[str] = set()
    try:
        with open(record_path, "r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            for row in reader:
                if not row or not row[0]:
                    msg = f"invalid RECORD for {dist_path!r}: every row must have a non-empty first column path"
                    raise RemovePlanDiscoveryError(msg)
                # RECORD paths are relative to the parent of the .dist-info directory. Collapse . and .. without
                # resolving symlinks and without touching the referenced files.
                absolute_path = os.path.normpath(os.path.join(os.path.dirname(dist_path), row[0]))
                record_files.add(absolute_path)
    except RemovePlanDiscoveryError:
        raise
    except OSError as exc:
        msg = f"cannot read RECORD for {dist_path!r}: {exc}"
        raise RemovePlanDiscoveryError(msg) from exc
    except UnicodeError as exc:
        msg = f"invalid RECORD encoding for {dist_path!r}: {exc}"
        raise RemovePlanDiscoveryError(msg) from exc
    except csv.Error as exc:
        msg = f"invalid RECORD CSV for {dist_path!r}: {exc}"
        raise RemovePlanDiscoveryError(msg) from exc
    return record_files


def build_plan_view(plan: RemovePlan, index: RemovePlanIndex) -> PlanView:
    """
    Resolve a plan against the original index.

    Each listed name contributes its *original* first distribution to the simultaneous removal set; the post-uninstall
    first for every name is then the first remaining same-name distribution.
    """
    removed: list[RemovePlanDist] = []
    removed_paths: set[str] = set()
    for name in plan.names:
        first = index.original_first(name)
        if first is None:
            msg = f"package {name!r} in plan {plan.label!r} is not installed in the supplied --path directories"
            raise RemovePlanTargetError(msg)
        removed.append(first)
        removed_paths.add(first.path)

    post_first: dict[str, RemovePlanDist | None] = {}
    for name, entries in index.by_name.items():
        post_first[name] = next((dist for dist in entries if dist.path not in removed_paths), None)

    return PlanView(
        plan=plan,
        removed=tuple(removed),
        removed_paths=frozenset(removed_paths),
        post_first=post_first,
    )


def current_marker_environment() -> dict[str, str]:
    """Build the packaging marker environment for the running interpreter with an empty extra."""
    environment = default_environment()
    environment["extra"] = ""
    return environment


def _is_satisfied(requirement: Requirement, dist: RemovePlanDist | None) -> bool:
    """A missing first distribution or a version outside the specifier set is unsatisfied."""
    if dist is None:
        return False
    return requirement.specifier.contains(dist.version, prereleases=True)


def collect_broken(view: PlanView, index: RemovePlanIndex, environment: dict[str, str]) -> list[list[str]]:
    """
    Collect ``[requirer .dist-info path, original requirement string]`` findings for one plan.

    Only no-URL ``Requires-Dist`` edges of post-uninstall first distributions are reconsidered, and only when the
    first-ranked distribution at the requirer end or the target end changed. Markers are evaluated against the current
    environment with ``extra`` empty. A failure that already existed for an unchanged original-first requirer whose
    original-first target was already unsatisfied is suppressed.
    """
    findings: set[tuple[str, str]] = set()

    for requirer_name, requirer in view.post_first.items():
        if requirer is None:
            continue
        original_requirer = index.original_first(requirer_name)
        requirer_changed = original_requirer is not None and original_requirer.path != requirer.path

        for plan_requirement in requirer.requires:
            requirement = plan_requirement.requirement
            if requirement.url is not None:
                continue
            if requirement.marker is not None and not requirement.marker.evaluate(environment):
                continue

            target_name = normalize_package_name(requirement.name)
            target_post = view.post_first.get(target_name)
            target_original = index.original_first(target_name)
            target_changed = target_post is not target_original

            if not requirer_changed and not target_changed:
                continue

            if _is_satisfied(requirement, target_post):
                continue

            # The requirer is the same distribution that was originally first; if the edge was already unsatisfied
            # against the original first target, the plan does not introduce a new break.
            if not requirer_changed and not _is_satisfied(requirement, target_original):
                continue

            findings.add((requirer.path, plan_requirement.raw))

    return [[dist_path, raw] for dist_path, raw in sorted(findings)]


def collect_shared(view: PlanView, index: RemovePlanIndex) -> dict[str, list[str]]:
    """
    Collect RECORD paths registered by a removed distribution and at least one remaining distribution.

    Every remaining owner is reported, including later-ranked same-name copies. Values are sorted absolute
    ``.dist-info`` paths; file keys are absolute normalized RECORD paths.
    """
    shared: dict[str, set[str]] = {}
    for removed_dist in view.removed:
        for record_file in removed_dist.record_files:
            owners = index.file_owners.get(record_file)
            if not owners:
                continue
            remaining_owners = [owner.path for owner in owners if owner.path not in view.removed_paths]
            if remaining_owners:
                shared.setdefault(record_file, set()).update(remaining_owners)
    return {record_file: sorted(owner_paths) for record_file, owner_paths in sorted(shared.items())}


def evaluate_plan(plan: RemovePlan, index: RemovePlanIndex, environment: dict[str, str]) -> PlanReport:
    """Build the JSON report for a single parsed plan using one shared :class:`PlanView`."""
    view = build_plan_view(plan, index)
    return PlanReport(broken=collect_broken(view, index, environment), shared=collect_shared(view, index))


def run_remove_plans(
    plans: Sequence[RemovePlan], index: RemovePlanIndex
) -> tuple[dict[str, PlanReport], bool]:
    """Evaluate every plan against the shared index; return the label-keyed reports and whether any risk exists."""
    environment = current_marker_environment()
    reports: dict[str, PlanReport] = {}
    has_risk = False
    for plan in plans:
        report = evaluate_plan(plan, index, environment)
        reports[plan.label] = report
        has_risk = has_risk or report.has_risk
    return reports, has_risk


def render_remove_plan_json(reports: dict[str, PlanReport]) -> str:
    """Render the label-keyed JSON document (``broken`` arrays and ``shared`` maps)."""
    payload = {label: report.as_json() for label, report in reports.items()}
    return json.dumps(payload, indent=2)


def run_remove_plan(options: Options) -> int:
    """
    CLI entry point for ``--remove-plan``.

    :returns: ``0`` when no plan reports risk, ``1`` when any ``broken``/``shared`` finding exists, ``2`` for any
        usage, parsing or metadata problem (in which case stdout stays empty and the error is written to stderr).
    """
    try:
        plans = parse_remove_plans(options.remove_plan or [])
        validate_remove_plan_options(options)
        site_dirs = normalize_site_dirs(options.path or [])
        index = discover_remove_plan_index(site_dirs)
        reports, has_risk = run_remove_plans(plans, index)
    except RemovePlanError as exc:
        print(str(exc), file=sys.stderr)  # noqa: T201
        return 2

    print(render_remove_plan_json(reports))  # noqa: T201
    return 1 if has_risk else 0


__all__ = [
    "PlanReport",
    "PlanRequirement",
    "PlanView",
    "RemovePlanDist",
    "RemovePlanError",
    "RemovePlanOptionsError",
    "RemovePlanParseError",
    "RemovePlanDiscoveryError",
    "RemovePlanTargetError",
    "RemovePlanIndex",
    "RemovePlan",
    "build_plan_view",
    "collect_broken",
    "collect_shared",
    "current_marker_environment",
    "discover_remove_plan_index",
    "evaluate_plan",
    "normalize_package_name",
    "normalize_site_dirs",
    "parse_remove_plans",
    "render_remove_plan_json",
    "run_remove_plan",
    "run_remove_plans",
    "validate_remove_plan_options",
]
