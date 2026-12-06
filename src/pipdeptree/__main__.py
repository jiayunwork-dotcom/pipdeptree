"""The main entry point used for CLI."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from pipdeptree._audit import (
    AuditConfigurationError,
    AuditRootError,
    AuditRootNotFoundError,
    discover_audit_dists,
    normalize_audit_roots,
    run_audit,
    validate_audit_options,
)
from pipdeptree._cli import get_options
from pipdeptree._detect_env import detect_active_interpreter
from pipdeptree._discovery import InterpreterQueryError, get_installed_distributions
from pipdeptree._models import PackageDAG
from pipdeptree._models.dag import IncludeExcludeOverlapError, IncludePatternNotFoundError
from pipdeptree._render import render
from pipdeptree._validate import validate
from pipdeptree._warning import WarningPrinter, WarningType, get_warning_printer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pipdeptree._cli import Options


def main(args: Sequence[str] | None = None) -> int | None:
    """CLI - The main function called as entry point."""
    options = get_options(args)

    if options.audit_root:
        return _run_audit(options)

    # Start every invocation with a clean warning state so repeated calls in one process (e.g.
    # tests invoking main([...]) back to back) cannot inherit a failure exit code from a prior run.
    warning_printer = get_warning_printer()
    warning_printer.reset()

    # Warnings are only enabled when using text output.
    is_text_output = not any([options.json, options.json_tree, options.output_format])
    if not is_text_output:
        options.warn = WarningType.SILENCE
    warning_printer.warning_type = options.warn

    if options.python == "auto":
        resolved_path = detect_active_interpreter()
        options.python = resolved_path
        print(f"(resolved python: {resolved_path})", file=sys.stderr)  # noqa: T201

    try:
        pkgs = get_installed_distributions(
            interpreter=options.python,
            supplied_paths=options.path or None,
            local_only=options.local_only,
            user_only=options.user_only,
        )
    except InterpreterQueryError as e:
        print(f"Failed to query custom interpreter: {e}", file=sys.stderr)  # noqa: T201
        return 1

    # A non-empty --path selects a deployment-scoped view: only metadata from the supplied
    # directories is authoritative (symlinks are pinned during discovery). Without --path the
    # historical environment-wide behavior is preserved.
    tree = PackageDAG.from_pkgs(pkgs, scoped=bool(options.path))

    validate(tree)

    # Reverse the tree (if applicable) before filtering, thus ensuring, that the filter will be applied on ReverseTree
    if options.reverse:
        tree = tree.reverse()

    include = options.packages.split(",") if options.packages else None
    exclude = set(options.exclude.split(",")) if options.exclude else None

    if include is not None or exclude is not None:
        try:
            tree = tree.filter_nodes(include, exclude, exclude_deps=options.exclude_dependencies)
        except IncludeExcludeOverlapError:
            print("Cannot have --packages and --exclude contain the same entries", file=sys.stderr)  # noqa: T201
            return 1
        except IncludePatternNotFoundError as e:
            if warning_printer.should_warn():
                warning_printer.print_single_line(str(e))
            return _determine_return_code(warning_printer)

    render(options, tree)

    return _determine_return_code(warning_printer)


def _determine_return_code(warning_printer: WarningPrinter) -> int:
    return 1 if warning_printer.has_warned_with_failure() else 0


def _run_audit(options: Options) -> int:
    """Run an audit, returning the process exit code (2 for usage or resolution errors, nothing on stdout)."""
    try:
        validate_audit_options(options)
        roots = normalize_audit_roots(options.audit_root or [])
    except (AuditConfigurationError, AuditRootError) as e:
        print(str(e), file=sys.stderr)  # noqa: T201
        return 2

    dists = discover_audit_dists(options.path or [])

    # argparse keeps the default as its string value because the EnumAction is only invoked when --warn is passed.
    warn = options.warn if isinstance(options.warn, WarningType) else WarningType[str(options.warn).upper()]
    try:
        report, exit_code = run_audit(roots, dists, warn)
    except AuditRootNotFoundError as e:
        print(str(e), file=sys.stderr)  # noqa: T201
        return 2
    print(report)  # noqa: T201
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
