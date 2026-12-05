"""
Audit the dependencies implied by one or more distribution roots and their extras.

Unlike the rest of pipdeptree, auditing never imports the audited packages. Only distribution metadata discovered in
the directories supplied through ``--path`` is read, and every ``METADATA`` file is opened at most once per command.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from email.parser import BytesParser
from pathlib import Path
from typing import TYPE_CHECKING

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name

from pipdeptree._warning import WarningType

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from pipdeptree._cli import Options

# A PEP 508 distribution name, optionally followed by a non-empty list of PEP 685 extras in square brackets.
_AUDIT_ROOT_RE = re.compile(r"^([A-Z0-9][A-Z0-9._-]*)(?:\[([^\[\]]+)\])?$", re.IGNORECASE)
_EXTRA_RE = re.compile(r"^[A-Z0-9]([A-Z0-9._-]*[A-Z0-9])?$", re.IGNORECASE)
_DIST_DIR_SUFFIXES = (".dist-info", ".egg-info")


class AuditRootError(ValueError):
    """An ``--audit-root`` argument does not have the expected ``name[extra,extra]`` format."""


class AuditConfigurationError(Exception):
    """The combination of command line options is not valid for an audit run."""


class AuditRootNotFoundError(Exception):
    """An audit root (or one of its requested extras) cannot be resolved in the supplied paths."""


@dataclass(frozen=True)
class AuditRoot:
    """A parsed and normalized ``--audit-root`` argument."""

    name: str
    extras: frozenset[str]

    @property
    def key(self) -> str:
        """Canonical key used in the JSON object and when looking the root up among distributions."""
        return render_audit_root(self.name, self.extras)


@dataclass(frozen=True)
class AuditDist:
    """The subset of a distribution's metadata that an audit needs."""

    name: str
    version: str
    requires: tuple[Requirement, ...]
    extras: frozenset[str]
    metadata_path: Path


@dataclass
class _AuditResult:
    entries: list[dict[str, object]]
    problems: list[tuple[str, str, str]]


def parse_audit_root(value: str) -> AuditRoot:
    """
    Parse an ``--audit-root`` value into a normalized :class:`AuditRoot`.

    The value must be a distribution name, optionally followed by square brackets containing one or more comma
    separated extras. Names and extras are lowercased and runs of ``-``, ``_`` and ``.`` are folded into a single
    ``-``. Extras are deduplicated and sorted.

    :raises AuditRootError: if the value does not match the expected format.
    """
    match = _AUDIT_ROOT_RE.fullmatch(value.strip())
    if match is None:
        msg = f"invalid --audit-root value {value!r}, expected 'name' or 'name[extra,extra]'"
        raise AuditRootError(msg)

    name = canonicalize_name(match.group(1))
    raw_extras = match.group(2)
    if raw_extras is None:
        return AuditRoot(name=name, extras=frozenset())

    extras = {part.strip() for part in raw_extras.split(",")}
    if any(not part or not _EXTRA_RE.fullmatch(part) for part in extras):
        msg = f"invalid --audit-root value {value!r}, expected 'name' or 'name[extra,extra]'"
        raise AuditRootError(msg)
    return AuditRoot(name=name, extras=frozenset(canonicalize_name(extra) for extra in extras))


def render_audit_root(name: str, extras: Iterable[str]) -> str:
    """Render a normalized root back into its ``name`` or ``name[extra,extra]`` textual form."""
    ordered_extras = sorted(extras)
    if not ordered_extras:
        return name
    return f"{name}[{','.join(ordered_extras)}]"


def discover_audit_dists(paths: Sequence[str]) -> dict[str, AuditDist]:
    """
    Discover distribution metadata in the supplied directories.

    Each directory is searched in order. Direct children whose name ends in ``.dist-info`` or ``.egg-info`` and a
    supplied path that itself ends in one of those suffixes are treated as distribution metadata directories. When
    several directories provide metadata for the same distribution name, the first one wins, including when the
    versions differ.

    Every ``METADATA`` file is opened at most once.
    """
    metadata_cache: dict[Path, AuditDist | None] = {}

    def load(metadata_path: Path) -> AuditDist | None:
        if metadata_path not in metadata_cache:
            metadata_cache[metadata_path] = _load_metadata(metadata_path)
        return metadata_cache[metadata_path]

    dists: dict[str, AuditDist] = {}
    seen_metadata_paths: set[Path] = set()
    for raw_path in paths:
        base = Path(raw_path)
        candidates: list[Path]
        if base.suffix in _DIST_DIR_SUFFIXES:
            candidates = [base]
        elif base.is_dir():
            candidates = sorted(child for child in base.iterdir() if child.suffix in _DIST_DIR_SUFFIXES)
        else:
            continue
        for candidate in candidates:
            metadata_path = candidate / "METADATA"
            if metadata_path in seen_metadata_paths or not metadata_path.is_file():
                continue
            seen_metadata_paths.add(metadata_path)
            dist = load(metadata_path)
            if dist is not None and dist.name not in dists:
                dists[dist.name] = dist
    return dists


def _load_metadata(metadata_path: Path) -> AuditDist | None:
    try:
        with metadata_path.open("rb") as fp:
            message = BytesParser().parse(fp)
    except OSError:
        return None

    raw_name = message.get("Name")
    if not raw_name:
        return None

    requirements = [
        requirement
        for requirement_string in message.get_all("Requires-Dist", ())
        if (requirement := _parse_requirement(requirement_string)) is not None
    ]
    raw_version = message.get("Version")

    return AuditDist(
        name=canonicalize_name(raw_name),
        version=raw_version or "",
        requires=tuple(requirements),
        extras=frozenset(canonicalize_name(extra) for extra in message.get_all("Provides-Extra", ())),
        metadata_path=metadata_path,
    )


def _parse_requirement(requirement_string: str) -> Requirement | None:
    try:
        return Requirement(requirement_string)
    except InvalidRequirement:
        # Invalid requirement strings cannot produce an edge, so they are ignored.
        return None


def run_audit(roots: Sequence[AuditRoot], dists: dict[str, AuditDist], warn: WarningType) -> tuple[str, int]:
    """
    Audit every root and render the combined JSON report.

    :returns: the rendered JSON document and the process exit code implied by the warning mode.
    """
    report: dict[str, list[dict[str, object]]] = {}
    problems: list[tuple[str, str, str]] = []
    for root in roots:
        result = _audit_root(root, dists)
        report[root.key] = result.entries
        problems.extend(result.problems)

    if warn != WarningType.SILENCE:
        for root_key, parent_name, dependency_name in sorted(set(problems)):
            print(  # noqa: T201
                f"Warning!!! audit root {root_key!r}: {parent_name!r} has a missing or conflicting requirement "
                f"for {dependency_name!r}",
                file=sys.stderr,
            )

    exit_code = 1 if warn == WarningType.FAIL and problems else 0
    return json.dumps(report, indent=4), exit_code


def _audit_root(root: AuditRoot, dists: dict[str, AuditDist]) -> _AuditResult:
    root_dist = dists.get(root.name)
    if root_dist is None:
        msg = f"audit root {root.key!r} was not found in the supplied --path directories"
        raise AuditRootNotFoundError(msg)
    undeclared = sorted(root.extras - root_dist.extras)
    if undeclared:
        msg = f"audit root {root.key!r} requests extras not declared by {root_dist.name!r}: {', '.join(undeclared)}"
        raise AuditRootNotFoundError(msg)

    active_extras = _collect_reachable_extras(root, dists)
    return _materialize_entries(root, dists, active_extras)


def _collect_reachable_extras(root: AuditRoot, dists: dict[str, AuditDist]) -> dict[str, set[str]]:
    """
    Walk the effective edges to collect the reachable nodes and their active extras.

    The active extras of a node are the extras that any effective incoming edge requested for it, plus the extras
    requested on the command line for the root itself. A node is reprocessed whenever it gains a new active extra.
    Missing packages cannot be traversed and simply don't enter the reachable set.
    """
    active_extras: dict[str, set[str]] = {root.name: set(root.extras)}
    queue = [root.name]
    while queue:
        parent = dists[queue.pop()]
        node_extras = active_extras[parent.name]
        for requirement in parent.requires:
            if not _requirement_is_active(requirement, node_extras):
                continue
            child = dists.get(canonicalize_name(requirement.name))
            if child is None:
                continue
            requested = {canonicalize_name(extra) for extra in requirement.extras}
            if child.name not in active_extras:
                # First discovery: the node must be traversed even when the edge carries no extras.
                active_extras[child.name] = set(requested)
                queue.append(child.name)
            elif not requested <= active_extras[child.name]:
                # Reprocess when the edge brings an extra the node did not have yet. A cycle that only feeds back
                # already active extras cannot introduce new ones, so the walk still terminates.
                active_extras[child.name].update(requested)
                queue.append(child.name)
    return active_extras


def _materialize_entries(
    root: AuditRoot,
    dists: dict[str, AuditDist],
    active_extras: dict[str, set[str]],
) -> _AuditResult:
    """Build the JSON entries and conflict list of every reachable package against the full distribution index."""
    entries: list[dict[str, object]] = []
    problems: list[tuple[str, str, str]] = []
    for key in sorted(active_extras):
        parent = dists[key]
        edges: set[tuple[str, str, str]] = set()
        for requirement in parent.requires:
            if not _requirement_is_active(requirement, active_extras[key]):
                continue
            child = dists.get(canonicalize_name(requirement.name))
            child_name = child.name if child is not None else requirement.name
            edge = (canonicalize_name(requirement.name), child_name, _render_specifier(requirement))
            if edge in edges:
                continue
            edges.add(edge)
            if child is None or not requirement.specifier.contains(child.version, prereleases=True):
                # A package that another path installs is still resolved here, which is why missing and conflicting
                # edges are reported against the full index rather than the view during the reachability walk.
                problems.append((root.key, parent.name, child_name))

        dependencies = [
            _dependency_dict(child_key, child_name, specifier, dists)
            for child_key, child_name, specifier in sorted(edges)
        ]
        entries.append({
            "package": {
                "key": parent.name,
                "package_name": parent.name,
                "installed_version": parent.version,
            },
            "dependencies": dependencies,
        })
    return _AuditResult(entries=entries, problems=problems)


def _requirement_is_active(requirement: Requirement, active_extras: set[str]) -> bool:
    if requirement.marker is None:
        return True
    # An empty extra models the case where no extra is being evaluated; packaging treats an absent extra marker as
    # matching the empty string.
    if requirement.marker.evaluate({"extra": ""}):
        return True
    return any(requirement.marker.evaluate({"extra": extra}) for extra in sorted(active_extras))


def _render_specifier(requirement: Requirement) -> str:
    specs = sorted(map(str, requirement.specifier), reverse=True)
    return ",".join(specs)


def _dependency_dict(
    child_key: str,
    child_name: str,
    specifier: str,
    dists: dict[str, AuditDist],
) -> dict[str, str]:
    child = dists.get(child_key)
    return {
        "key": child_key,
        "package_name": child_name,
        "installed_version": child.version if child else "?",
        "required_version": specifier or "Any",
    }


def normalize_audit_roots(values: Sequence[str]) -> list[AuditRoot]:
    """Parse raw ``--audit-root`` values, dropping duplicates that normalize to the same root."""
    roots: list[AuditRoot] = []
    seen: set[str] = set()
    for value in values:
        root = parse_audit_root(value)
        if root.key not in seen:
            seen.add(root.key)
            roots.append(root)
    return roots


def validate_audit_options(options: Options) -> None:
    """
    Ensure an audit invocation only combines ``--audit-root`` with ``--json``, ``--path`` and ``--warn``.

    :raises AuditConfigurationError: if any other option deviates from its default value.
    """
    disallowed = {
        "python": sys.executable,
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
    }
    for attribute, default in disallowed.items():
        if getattr(options, attribute) != default:
            msg = "--audit-root may only be combined with --json, --path and --warn"
            raise AuditConfigurationError(msg)
    if not options.json:
        msg = "--audit-root requires --json"
        raise AuditConfigurationError(msg)
    if not options.path:
        msg = "--audit-root requires at least one --path"
        raise AuditConfigurationError(msg)


__all__ = [
    "AuditConfigurationError",
    "AuditDist",
    "AuditRoot",
    "AuditRootError",
    "AuditRootNotFoundError",
    "discover_audit_dists",
    "normalize_audit_roots",
    "parse_audit_root",
    "render_audit_root",
    "run_audit",
    "validate_audit_options",
]
