from __future__ import annotations

import json
import locale
from collections.abc import Mapping
from json import JSONDecodeError
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pip._internal.models.direct_url import (
    DirectUrl,  # noqa: PLC2701
    DirectUrlValidationError,  # noqa: PLC2701
)
from pip._internal.utils.egg_link import egg_link_path_from_sys_path  # noqa: PLC2701
from pip._vendor.packaging.version import Version  # noqa: PLC2701

if TYPE_CHECKING:
    from importlib.metadata import Distribution


DIRECT_URL_METADATA_NAME = "direct_url.json"


def dist_to_frozen_repr(dist: Distribution) -> str:
    """Return the frozen requirement repr of a `importlib.metadata.Distribution` object."""
    from pip._internal.operations.freeze import FrozenRequirement  # noqa: PLC0415, PLC2701

    adapter = PipBaseDistributionAdapter(dist)
    fr = FrozenRequirement.from_dist(adapter)  # type: ignore[arg-type]

    return str(fr).strip()


def dist_to_selected_frozen_repr(dist: Distribution) -> str:
    """
    Return the frozen requirement repr of a distribution selected via ``--path``.

    Only the distribution's own ``direct_url.json`` is consulted. A valid, non-editable direct URL
    is rendered as ``NAME @ URL`` with the hash notation preserved (VCS ``@<commit>`` pins and
    archive ``#<algorithm>=<hash>`` fragments). When the file is missing, unreadable, invalid or
    marked editable, the result is ``NAME==VERSION``. Egg-links and the process ``sys.path`` are
    never consulted.
    """
    raw_name = dist.metadata["Name"]
    version = dist.version
    direct_url_data = _read_selected_direct_url(dist)
    if direct_url_data is None:
        return f"{raw_name}=={version}"
    return render_selected_direct_url_repr(raw_name, version, direct_url_data)


def render_selected_direct_url_repr(raw_name: str, version: str, data: Mapping[str, Any]) -> str:
    """Format a parsed ``direct_url.json`` mapping as a freeze requirement.

    Falls back to ``NAME==VERSION`` whenever the mapping does not describe a usable non-editable URL.
    """
    url = data.get("url")
    if not isinstance(url, str) or not url:
        return f"{raw_name}=={version}"

    dir_info = data.get("dir_info")
    if isinstance(dir_info, Mapping) and dir_info.get("editable"):
        return f"{raw_name}=={version}"

    fragments: list[str] = []

    vcs_info = data.get("vcs_info")
    if isinstance(vcs_info, Mapping):
        vcs = vcs_info.get("vcs")
        commit_id = vcs_info.get("commit_id")
        if isinstance(vcs, str) and vcs and isinstance(commit_id, str) and commit_id:
            # pip stores the bare repository URL in direct_url.json and renders it as
            # '<vcs>+<url>@<commit>'. Tolerate a URL that already carries the scheme/pin.
            scheme_prefix = f"{vcs}+"
            if not url.startswith(scheme_prefix):
                url = f"{scheme_prefix}{url}"
            if f"@{commit_id}" not in url:
                url = f"{url}@{commit_id}"

    archive_info = data.get("archive_info")
    if isinstance(archive_info, Mapping):
        hashes = archive_info.get("hashes")
        if isinstance(hashes, Mapping) and hashes:
            hash_algorithm, hash_value = next(iter(hashes.items()))
            fragments.append(f"{hash_algorithm}={hash_value}")
        else:
            legacy_hash = archive_info.get("hash")
            if isinstance(legacy_hash, str) and "=" in legacy_hash:
                fragments.append(legacy_hash)

    subdirectory = data.get("subdirectory")
    if isinstance(subdirectory, str) and subdirectory:
        fragments.append(f"subdirectory={subdirectory}")

    if fragments:
        url = f"{url}#{'&'.join(fragments)}"

    return f"{raw_name} @ {url}"


def _read_selected_direct_url(dist: Distribution) -> dict[str, Any] | None:
    """Read and parse the selected distribution's ``direct_url.json``.

    :returns: the parsed JSON object, or ``None`` when the file is absent, unreadable or invalid.
    """
    try:
        json_str = dist.read_text(DIRECT_URL_METADATA_NAME)
    except OSError:
        return None
    if not json_str:
        return None
    try:
        data = json.loads(json_str)
    except (JSONDecodeError, UnicodeDecodeError, TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return data


class PipBaseDistributionAdapter:
    """
    An adapter class for pip's `pip._internal.metadata.BaseDistribution` abstract class.

    It essentially wraps over an importlib.metadata.Distribution object and provides just enough fields/methods found in
    pip's `BaseDistribution` so that we can use `pip._internal.operations.freeze.FrozenRequirement.from_dist()`.

    :param dist: Represents an `importlib.metadata.Distribution` object.
    """

    def __init__(self, dist: Distribution) -> None:
        self._dist = dist
        self._raw_name = dist.metadata["Name"]
        self._version = Version(dist.version)

    @property
    def raw_name(self) -> str | Any:
        return self._raw_name

    @property
    def version(self) -> Version:
        return self._version

    @property
    def editable(self) -> bool:
        return self.editable_project_location is not None

    @property
    def direct_url(self) -> DirectUrl | None:
        result = None
        json_str = self._dist.read_text(DIRECT_URL_METADATA_NAME)
        try:
            if json_str:
                result = DirectUrl.from_json(json_str)
        except (
            UnicodeDecodeError,
            JSONDecodeError,
            DirectUrlValidationError,
        ):
            return result
        return result

    @property
    def editable_project_location(self) -> str | None:
        direct_url = self.direct_url
        if direct_url and direct_url.is_local_editable():
            from pip._internal.utils.urls import url_to_path  # noqa: PLC2701, PLC0415

            return url_to_path(direct_url.url)

        result = None
        egg_link_path = egg_link_path_from_sys_path(self.raw_name)
        if egg_link_path:
            with Path(egg_link_path).open("r", encoding=locale.getpreferredencoding(False)) as f:  # noqa: FBT003
                result = f.readline().rstrip()
        return result


__all__ = [
    "PipBaseDistributionAdapter",
    "dist_to_frozen_repr",
    "dist_to_selected_frozen_repr",
    "render_selected_direct_url_repr",
]
