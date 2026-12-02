"""Manifest-backed v0.3 runtime discovery, loading, and inference adapter.

v0.3 uses CPD-native generated runtime artifacts under::

    knowledge/bundles/vestibular/clinical_v0_3/generated/active_<family>_cpd_native_bn_v0_3.json

This module loads those artifacts and runs ``infer_cpd_native_family``
without requiring the v0.2 bundle structure (``project_manifest.json``,
``modules/``, ``registries/``, etc.).  The default path remains the
vestibular reference bundle for backward compatibility; callers that use a
different domain must pass its ``knowledge_root`` explicitly.
"""

from __future__ import annotations

import json
from importlib.resources import files as resource_files
import os
import re
from pathlib import Path
from typing import Any, Iterable

from .cpd_inference import (
    CaseInputError,
    CpdFamilyResult,
    disableable_policy_rule_ids,
    infer_cpd_native_family,
)
from .prior_profiles import (
    PriorProfileError,
    family_prior_metadata,
    family_root_state_prior,
    load_prior_profile,
)

# ------------------------------------------------------------------
# Path helpers
# ------------------------------------------------------------------

_V03_GENERATED_DIR = (
    Path(__file__).resolve().parents[2] / "knowledge" / "bundles" / "vestibular" / "clinical_v0_3" / "generated"
)
_CANONICAL_RUNTIME_FILENAME = re.compile(r"^active_.+_cpd_native_bn_v0_3\.json$")
_ACTIVE_RUNTIME_GLOB = "active_*cpd_native_bn_v0_3*.json"

def _repository_root(knowledge_root: Path) -> Path:
    """Return the repository root for a source-backed knowledge bundle."""
    resolved = knowledge_root.resolve()
    for parent in (resolved, *resolved.parents):
        if parent.name.lower() == "knowledge":
            return parent.parent
    return resolved.parent.parent


class V03ArtifactDiscoveryError(ValueError):
    """Base error for manifest/artifact parity violations."""


class V03ArtifactDuplicateError(V03ArtifactDiscoveryError):
    """Raised when one active family resolves to multiple artifacts."""


class V03ArtifactMismatchError(V03ArtifactDiscoveryError):
    """Raised when an artifact's family metadata disagrees with its manifest."""


class V03ArtifactMissingError(FileNotFoundError):
    """Raised when an active manifest's declared artifact is absent."""


def _v03_knowledge_path() -> Path:
    """Return the root of the clinical_v0_3 knowledge bundle.

    Respects the ``CLINKBE_V03_KNOWLEDGE_PATH`` environment
    variable so deployments can point at an alternative directory.
    """
    env_v03 = os.environ.get("CLINKBE_V03_KNOWLEDGE_PATH")  # noqa: F821
    if env_v03:
        return Path(env_v03)
    repository_root = _V03_GENERATED_DIR.parent
    if repository_root.is_dir():
        return repository_root
    packaged_root = Path(str(resource_files("clinkbe") / "data" / "bundles" / "vestibular" / "clinical_v0_3"))
    if packaged_root.is_dir():
        return packaged_root
    raise V03ArtifactDiscoveryError(
        "clinical_v0_3 runtime data is unavailable; install the core package data "
        "or set CLINKBE_V03_KNOWLEDGE_PATH"
    )


def _v03_generated_dir() -> Path:
    """Return the ``generated/`` directory for v0.3 runtimes."""
    return _v03_knowledge_path() / "generated"


def _resolve_manifest_runtime_path(
    knowledge_root: Path,
    runtime_file: str,
) -> Path:
    """Resolve a manifest filename using repository-relative bundle paths."""
    raw_path = Path(runtime_file)
    if raw_path.is_absolute():
        return raw_path.resolve()

    lowered = tuple(part.lower() for part in raw_path.parts)
    if lowered[:1] == ("knowledge",):
        try:
            version_index = lowered.index("clinical_v0_3")
        except ValueError:
            version_index = -1
        if version_index >= 0:
            return (knowledge_root.joinpath(*raw_path.parts[version_index + 1 :])).resolve()
    if lowered[:1] == ("generated",):
        return (knowledge_root / raw_path).resolve()
    return (knowledge_root / "generated" / raw_path).resolve()

def _resolve_source_spec_path(
    knowledge_root: Path,
    source_spec_dir: str,
) -> Path:
    """Resolve an artifact provenance path relative to its knowledge bundle."""
    normalized = source_spec_dir.replace("\\", "/")
    raw_path = Path(normalized)
    repo_root = _repository_root(knowledge_root)
    if raw_path.is_absolute():
        return raw_path.resolve()

    lowered = tuple(part.lower() for part in raw_path.parts)
    if lowered[:1] == ("knowledge",):
        try:
            version_index = lowered.index("clinical_v0_3")
        except ValueError:
            version_index = -1
        if version_index >= 0:
            return (knowledge_root.joinpath(*raw_path.parts[version_index + 1 :])).resolve()
    if lowered[:1] == ("clinical_v0_3",):
        return (knowledge_root.parent / raw_path).resolve()
    if lowered[:1] == ("families",):
        return (knowledge_root / raw_path).resolve()
    return (repo_root / raw_path).resolve()

def _manifest_error_context(
    *,
    family_id: str,
    manifest_path: Path,
    expected_path: Path | str | list[Path],
    conflict_paths: list[Path] | None = None,
    metadata: Any = None,
) -> str:
    conflicts = ", ".join(str(path) for path in (conflict_paths or [])) or "<none>"
    context = (
        f"family ID={family_id!r}; manifest path={manifest_path}; "
        f"expected artifact path={expected_path}; "
        f"discovered conflict artifact path(s)={conflicts}"
    )
    if metadata is not None:
        context += f"; mismatched artifact metadata={metadata!r}"
    return context


def _load_json_artifact(path: Path, *, context: str) -> dict[str, Any]:
    expected_metadata = (
        "top-level JSON object with non-empty string family_id and "
        "non-empty string source_spec_dir"
    )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise V03ArtifactDiscoveryError(
            f"Invalid generated artifact JSON ({context}; artifact={path}; "
            f"expected metadata={expected_metadata}): {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise V03ArtifactDiscoveryError(
            f"Generated artifact must contain a JSON object ({context}; artifact={path}; "
            f"expected metadata={expected_metadata})"
        )
    return data


def _validate_active_artifact_metadata(
    artifact: dict[str, Any],
    artifact_path: Path,
    *,
    context: str,
) -> tuple[str, str]:
    """Validate the minimum metadata required of every active-looking file."""
    expected_metadata = "non-empty string family_id and non-empty string source_spec_dir"
    family_id = artifact.get("family_id")
    if not isinstance(family_id, str) or not family_id.strip():
        raise V03ArtifactMismatchError(
            f"Active artifact metadata failure ({context}; artifact={artifact_path}; "
            f"family ID={family_id!r}; expected metadata={expected_metadata})"
        )
    source_spec_dir = artifact.get("source_spec_dir")
    if not isinstance(source_spec_dir, str) or not source_spec_dir.strip():
        raise V03ArtifactMismatchError(
            f"Active artifact metadata failure ({context}; artifact={artifact_path}; "
            f"family ID={family_id!r}; expected metadata={expected_metadata}; "
            f"source_spec_dir={source_spec_dir!r})"
        )
    return family_id, source_spec_dir


def _validate_source_provenance(
    *,
    knowledge_root: Path,
    artifact_path: Path,
    family_id: str,
    source_spec_dir: str,
    expected_source_dir: Path,
    manifest_path: Path,
) -> None:
    """Require artifact provenance to resolve to its manifest's source dir."""
    actual_source_dir = _resolve_source_spec_path(knowledge_root, source_spec_dir)
    repo_root = _repository_root(knowledge_root)
    try:
        actual_source_dir.relative_to(repo_root)
    except ValueError as exc:
        raise V03ArtifactMismatchError(
            _manifest_error_context(
                family_id=family_id,
                manifest_path=manifest_path,
                expected_path=artifact_path,
                conflict_paths=[artifact_path],
                metadata={
                    "expected_source_spec_dir": str(expected_source_dir.resolve()),
                    "artifact_source_spec_dir": source_spec_dir,
                    "resolved_artifact_source_dir": str(actual_source_dir),
                },
            )
            + "; artifact provenance escapes the repository root"
        ) from exc
    if not actual_source_dir.is_dir():
        raise V03ArtifactMismatchError(
            _manifest_error_context(
                family_id=family_id,
                manifest_path=manifest_path,
                expected_path=artifact_path,
                conflict_paths=[artifact_path],
                metadata={
                    "expected_source_spec_dir": str(expected_source_dir.resolve()),
                    "artifact_source_spec_dir": source_spec_dir,
                    "resolved_artifact_source_dir": str(actual_source_dir),
                },
            )
            + "; artifact source_spec_dir does not resolve to an existing source directory"
        )
    if actual_source_dir != expected_source_dir.resolve():
        raise V03ArtifactMismatchError(
            _manifest_error_context(
                family_id=family_id,
                manifest_path=manifest_path,
                expected_path=artifact_path,
                conflict_paths=[artifact_path],
                metadata={
                    "expected_source_spec_dir": str(expected_source_dir.resolve()),
                    "artifact_source_spec_dir": source_spec_dir,
                    "resolved_artifact_source_dir": str(actual_source_dir),
                },
            )
            + "; artifact source provenance does not match the manifest source directory"
        )


def _discover_v03_runtime_records(knowledge_root: Path) -> list[dict[str, Any]]:
    """Read and validate all active manifest-to-artifact records.

    Only files matching the production active-artifact naming surface are
    inspected for duplicate family IDs.  Backups, fixtures, and temporary
    files outside this generated directory are intentionally out of scope.
    """
    families_dir = knowledge_root / "families"
    records: list[dict[str, Any]] = []
    manifest_ids: dict[str, list[Path]] = {}
    for manifest_path in sorted(families_dir.glob("*/family_manifest.json")):
        manifest = _load_json_artifact(manifest_path, context="manifest")
        family_id = manifest.get("family_id")
        runtime_file = manifest.get("generated_runtime_file")
        if not isinstance(family_id, str) or not family_id.strip():
            raise V03ArtifactDiscoveryError(
                f"Active manifest is missing family_id; manifest path={manifest_path}; "
                "expected artifact path=<unknown>; discovered conflict artifact path(s)=<none>"
            )
        if not isinstance(runtime_file, str) or not runtime_file:
            raise V03ArtifactDiscoveryError(
                _manifest_error_context(
                    family_id=family_id,
                    manifest_path=manifest_path,
                    expected_path="<manifest did not declare generated_runtime_file>",
                )
            )

        expected_path = _resolve_manifest_runtime_path(knowledge_root, runtime_file)
        if expected_path.parent != (knowledge_root / "generated").resolve():
            raise V03ArtifactDiscoveryError(
                _manifest_error_context(
                    family_id=family_id,
                    manifest_path=manifest_path,
                    expected_path=expected_path,
                )
                + "; declared artifact is outside the production generated directory"
            )
        if not _CANONICAL_RUNTIME_FILENAME.fullmatch(expected_path.name):
            raise V03ArtifactDiscoveryError(
                _manifest_error_context(
                    family_id=family_id,
                    manifest_path=manifest_path,
                    expected_path=expected_path,
                )
                + "; declared artifact filename does not follow canonical _v0_3.json naming"
            )

        manifest_ids.setdefault(family_id, []).append(manifest_path)
        records.append(
            {
                "source_key": manifest_path.parent.name,
                "family_id": family_id,
                "manifest_path": manifest_path,
                "expected_path": expected_path,
                "source_dir": manifest_path.parent.resolve(),
            }
        )

    for family_id, paths in sorted(manifest_ids.items()):
        if len(paths) > 1:
            expected_paths = [
                record["expected_path"] for record in records if record["family_id"] == family_id
            ]
            raise V03ArtifactDuplicateError(
                _manifest_error_context(
                    family_id=family_id,
                    manifest_path=paths[0],
                    expected_path=expected_paths,
                    conflict_paths=paths[1:],
                )
                + "; multiple active manifests declare the same family ID"
            )

    generated_dir = (knowledge_root / "generated").resolve()
    artifact_paths_by_family: dict[str, list[Path]] = {}
    for artifact_path in sorted(generated_dir.glob(_ACTIVE_RUNTIME_GLOB)):
        if not artifact_path.is_file():
            continue
        artifact = _load_json_artifact(
            artifact_path,
            context=(
                "active artifact scan; expected metadata="
                "non-empty string family_id and non-empty string source_spec_dir"
            ),
        )
        artifact_family_id, source_spec_dir = _validate_active_artifact_metadata(
            artifact,
            artifact_path,
            context="active artifact scan",
        )
        artifact_path = artifact_path.resolve()
        artifact_paths_by_family.setdefault(artifact_family_id, []).append(artifact_path)
        try:
            resolved_source = _resolve_source_spec_path(knowledge_root, source_spec_dir)
            resolved_source.relative_to(knowledge_root.parent.parent.resolve())
        except ValueError as exc:
            raise V03ArtifactMismatchError(
                f"Active artifact provenance failure; artifact path={artifact_path}; "
                f"family ID={artifact_family_id!r}; source_spec_dir={source_spec_dir!r}; "
                "expected metadata=source_spec_dir resolving inside the repository"
            ) from exc
        if not resolved_source.is_dir():
            raise V03ArtifactMismatchError(
                f"Active artifact provenance failure; artifact path={artifact_path}; "
                f"family ID={artifact_family_id!r}; source_spec_dir={source_spec_dir!r}; "
                f"resolved source directory={resolved_source}; expected metadata=existing source directory"
            )

    manifest_family_ids = set(manifest_ids)
    declared_artifact_paths = {record["expected_path"].resolve() for record in records}
    for artifact_family_id, artifact_paths in sorted(artifact_paths_by_family.items()):
        undeclared_paths = [path for path in artifact_paths if path not in declared_artifact_paths]
        if artifact_family_id not in manifest_family_ids and undeclared_paths:
            artifact_text = ", ".join(str(path) for path in undeclared_paths)
            raise V03ArtifactMismatchError(
                f"Orphan active generated artifact; artifact path(s)={artifact_text}; "
                f"family ID={artifact_family_id!r}; manifest path=<none>; "
                f"expected artifact path=<none>; expected active manifest family IDs="
                f"{sorted(manifest_family_ids)!r}; discovered conflict artifact path(s)={artifact_text}"
            )

    for record in sorted(records, key=lambda item: item["family_id"]):
        family_id = record["family_id"]
        manifest_path = record["manifest_path"]
        expected_path = record["expected_path"]
        family_artifacts = artifact_paths_by_family.get(family_id, [])
        if len(family_artifacts) > 1:
            raise V03ArtifactDuplicateError(
                _manifest_error_context(
                    family_id=family_id,
                    manifest_path=manifest_path,
                    expected_path=expected_path,
                    conflict_paths=family_artifacts,
                )
                + "; more than one active generated artifact has this family ID"
            )
        if not expected_path.is_file():
            raise V03ArtifactMissingError(
                _manifest_error_context(
                    family_id=family_id,
                    manifest_path=manifest_path,
                    expected_path=expected_path,
                    conflict_paths=family_artifacts,
                )
                + "; manifest-declared generated artifact is missing"
            )

        artifact = _load_json_artifact(
            expected_path,
            context=_manifest_error_context(
                family_id=family_id,
                manifest_path=manifest_path,
                expected_path=expected_path,
                conflict_paths=family_artifacts,
            ),
        )
        artifact_family_id_value = artifact.get("family_id")
        if artifact_family_id_value != family_id:
            conflicting_paths = artifact_paths_by_family.get(str(artifact_family_id_value), [])
            raise V03ArtifactMismatchError(
                _manifest_error_context(
                    family_id=family_id,
                    manifest_path=manifest_path,
                    expected_path=expected_path,
                    conflict_paths=conflicting_paths,
                    metadata={
                        "manifest_family_id": family_id,
                        "artifact_family_id": artifact_family_id_value,
                        "artifact_family": artifact.get("family"),
                    },
                )
                + "; manifest and generated artifact family IDs differ"
            )
        artifact_source_spec_dir = artifact.get("source_spec_dir")
        if not isinstance(artifact_source_spec_dir, str) or not artifact_source_spec_dir.strip():
            raise V03ArtifactMismatchError(
                _manifest_error_context(
                    family_id=family_id,
                    manifest_path=manifest_path,
                    expected_path=expected_path,
                    conflict_paths=family_artifacts,
                    metadata={"source_spec_dir": artifact_source_spec_dir},
                )
                + "; generated artifact source_spec_dir is missing"
            )
        _validate_source_provenance(
            knowledge_root=knowledge_root,
            artifact_path=expected_path,
            family_id=family_id,
            source_spec_dir=artifact_source_spec_dir,
            expected_source_dir=record["source_dir"],
            manifest_path=manifest_path,
        )

    return sorted(records, key=lambda item: item["family_id"])


def discover_v03_runtime_artifacts(
    knowledge_root: Path | None = None,
) -> dict[str, Path]:
    """Return a deterministic family-ID to canonical-artifact mapping.

    Active families are defined by ``family_manifest.json`` files.  The
    manifest-declared artifact must exist, use the canonical ``_v0_3.json``
    suffix, and contain the same ``family_id``.  Multiple active artifacts or
    duplicate manifest IDs fail before any inference is attempted.
    """
    root = Path(knowledge_root) if knowledge_root is not None else _v03_knowledge_path()
    records = _discover_v03_runtime_records(root.resolve())
    return {record["family_id"]: record["expected_path"] for record in records}


# ------------------------------------------------------------------
# Runtime loading
# ------------------------------------------------------------------


def load_v03_runtime(
    family: str,
    knowledge_root: Path | None = None,
) -> dict[str, Any]:
    """Load a single v0.3 generated runtime design.

    Parameters
    ----------
    family:
        Family identifier, e.g. ``"bppv"`` or ``"md_hydrops"``.

    Returns
    -------
    dict
        The parsed runtime design (same structure consumed by
        ``infer_cpd_native_family``).

    The argument may be either a manifest ``family_id`` or the source family
    directory name, preserving compatibility with existing Streamlit callers.
    """
    root = Path(knowledge_root) if knowledge_root is not None else _v03_knowledge_path()
    root = root.resolve()
    records = _discover_v03_runtime_records(root)
    family_text = str(family)
    record = next(
        (
            item
            for item in records
            if item["family_id"] == family_text or item["source_key"] == family_text
        ),
        None,
    )
    if record is None:
        raise FileNotFoundError(
            f"No active v0.3 family manifest found for family ID/source key={family_text!r}; "
            f"knowledge root={root}"
        )
    return _load_json_artifact(
        record["expected_path"],
        context=(
            f"family ID={record['family_id']!r}; manifest path={record['manifest_path']}; "
            f"expected artifact path={record['expected_path']}; "
            "discovered conflict artifact path(s)=<none>"
        ),
    )


# Case keys that describe the case rather than observations.
CASE_METADATA_KEYS = frozenset({"case_id", "family"})


def _all_v03_runtimes(root: Path) -> list[dict[str, Any]]:
    runtimes = []
    for record in _discover_v03_runtime_records(root):
        runtimes.append(
            _load_json_artifact(
                record["expected_path"],
                context=(
                    f"family ID={record['family_id']!r}; manifest path={record['manifest_path']}; "
                    f"expected artifact path={record['expected_path']}; "
                    "discovered conflict artifact path(s)=<none>"
                ),
            )
        )
    return runtimes


def _observation_keys(case: dict[str, Any]) -> set[str]:
    return {str(key) for key in case} - CASE_METADATA_KEYS


def _check_case_keys(case: dict[str, Any], accepted: set[str], runtimes: list[dict[str, Any]], scope: str) -> None:
    """Reject observation names that the selected family (or families) cannot use."""

    unknown = sorted(_observation_keys(case) - accepted)
    if not unknown:
        return
    owners = {
        key: sorted(
            str(rt.get("family_id", rt.get("family")))
            for rt in runtimes
            if key in set(rt.get("observed_evidence_nodes", []))
        )
        for key in unknown
    }
    details = [f"{key} (belongs to {', '.join(owners[key])})" if owners[key] else key for key in unknown]
    raise CaseInputError(
        f"Unrecognized observation name(s) for {scope}: {', '.join(details)}. "
        f"Accepted names are the family's raw observations plus {sorted(CASE_METADATA_KEYS)}."
    )


def load_v03_runtime_for_case(
    case: dict[str, Any],
    knowledge_root: Path | None = None,
) -> dict[str, Any]:
    """Load the v0.3 runtime that matches the family declared in *case*.

    The *case* dict may contain a ``family`` key.  If not, the family is
    inferred from the observation names; a case whose names match more than
    one family is rejected (use :func:`run_v03_inference_all_families`).
    Observation names that the selected family does not accept are rejected
    rather than ignored.
    """
    root = Path(knowledge_root) if knowledge_root is not None else _v03_knowledge_path()
    root = root.resolve()
    runtimes = _all_v03_runtimes(root)
    family = case.get("family")
    if family:
        runtime = load_v03_runtime(family, root)
        _check_case_keys(case, set(runtime.get("observed_evidence_nodes", [])), runtimes, f"family {family!r}")
        return runtime

    case_keys = _observation_keys(case)
    matches = [rt for rt in runtimes if set(rt.get("observed_evidence_nodes", [])) & case_keys]
    if len(matches) > 1:
        names = sorted(str(rt.get("family_id")) for rt in matches)
        raise CaseInputError(
            f"Case contains observations for several families {names}. Pass 'family' to choose one, "
            "or use run_v03_inference_all_families() to infer each family."
        )
    if not matches:
        _check_case_keys(case, set(), runtimes, "any family")
        raise CaseInputError("Case contains no observations; pass 'family' to run on the prior alone.")
    runtime = matches[0]
    _check_case_keys(case, set(runtime.get("observed_evidence_nodes", [])), runtimes, f"family {runtime.get('family_id')!r}")
    return runtime


# ------------------------------------------------------------------
# Prior-profile resolution
# ------------------------------------------------------------------


def _resolve_family_prior_profile(
    design: dict[str, Any],
    prior_profile: dict[str, Any] | Path | str | None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Resolve an explicit root-state prior and provenance for one family.

    ``None`` loads the bundled illustrative reference profile.  That profile is
    intentionally not clinically calibrated; callers performing deployment
    inference should supply a target-population profile explicitly.
    """
    profile = prior_profile if isinstance(prior_profile, dict) else load_prior_profile(prior_profile)
    family_id = str(design.get("family_id", design.get("family", "")))
    metadata = family_prior_metadata(profile, family_id)
    spec = design.get("prior_profile_spec") or {}
    for key in ("root_node", "reference_state"):
        expected = spec.get(key)
        if expected is not None and str(metadata.get(key)) != str(expected):
            raise PriorProfileError(
                f"Prior profile {metadata.get('profile_id')!r} declares {key}={metadata.get(key)!r} for family "
                f"{family_id!r}, but the model uses {expected!r}"
            )
    return family_root_state_prior(profile, family_id), metadata


# ------------------------------------------------------------------
# Inference
# ------------------------------------------------------------------


def run_v03_inference(
    case: dict[str, Any],
    *,
    prior_profile: dict[str, Any] | Path | str | None = None,
    root_state_prior: dict[str, float] | None = None,
    use_illustrative_reference: bool = False,
    priors: dict[str, float] | None = None,
    knowledge_root: Path | None = None,
    disabled_policy_rules: Iterable[str] = (),
) -> CpdFamilyResult:
    """Run CPD-native family inference against the v0.3 runtime for *case*.

    Parameters
    ----------
    case:
        Raw case dict with evidence values keyed by node ID.
    prior_profile:
        Explicit publication prior profile. No clinical default prior is assumed.
        The bundled ``illustrative_reference_v1`` profile is available only via
        ``use_illustrative_reference=True`` for deterministic reproduction/testing.
    root_state_prior:
        Direct root-state distribution for advanced callers. Mutually exclusive
        with ``prior_profile`` when ``prior_profile`` is supplied explicitly.
    use_illustrative_reference:
        Explicitly opt into the bundled non-clinical reference prior used for
        publication reproduction and regression testing. The default is False,
        so posterior inference cannot silently assume a clinical prevalence.
    priors:
        Legacy disease-target prior overrides retained for backward compatibility.
        Publication analyses do not use this path.
    disabled_policy_rules:
        IDs of modeling-policy evidence rules to switch off for this run, e.g.
        ``["md_exclude_negative_optional_tests"]`` to condition on negative
        optional MD tests instead of excluding them. Structural correlation
        rules cannot be disabled. Default: the released policy.

    Exact inference and Bayes factors apply to the evidence retained after the
    family's evidence rules; ``evidence_trace`` lists every excluded
    observation with its ``rule_id`` and reason.

    Returns
    -------
    CpdFamilyResult
        The inference result with ``target_posteriors``,
        ``consumed_evidence``, and ``evidence_trace``.
    """
    design = load_v03_runtime_for_case(case, knowledge_root)
    if priors is not None and (prior_profile is not None or root_state_prior is not None or use_illustrative_reference):
        raise ValueError("Legacy priors cannot be combined with publication prior-profile overrides")
    if prior_profile is not None and root_state_prior is not None:
        raise ValueError("Specify either prior_profile or root_state_prior, not both")
    if use_illustrative_reference and (prior_profile is not None or root_state_prior is not None):
        raise ValueError("use_illustrative_reference cannot be combined with another prior specification")
    provenance: dict[str, Any] = {}
    resolved_root_prior = root_state_prior
    if priors is None and prior_profile is not None:
        resolved_root_prior, provenance = _resolve_family_prior_profile(design, prior_profile)
    elif priors is None and use_illustrative_reference:
        resolved_root_prior, provenance = _resolve_family_prior_profile(design, None)
    elif priors is None and resolved_root_prior is None:
        raise ValueError(
            "No prior specified. Supply prior_profile or root_state_prior for deployment, "
            "or set use_illustrative_reference=True only for publication reproduction/testing."
        )
    if resolved_root_prior is not None and not provenance:
        provenance = {
            "profile_id": "direct_root_state_prior",
            "clinical_calibration": None,
            "root_node": (design.get("prior_profile_spec") or {}).get("root_node"),
            "reference_state": (design.get("prior_profile_spec") or {}).get("reference_state", "none"),
        }
    return infer_cpd_native_family(
        design,
        case,
        priors=priors,
        root_state_prior=resolved_root_prior,
        prior_provenance=provenance,
        validate_design=False,
        disabled_policy_rules=disabled_policy_rules,
    )


def run_v03_inference_all_families(
    case: dict[str, Any],
    *,
    prior_profile: dict[str, Any] | Path | str | None = None,
    use_illustrative_reference: bool = False,
    priors: dict[str, float] | None = None,
    knowledge_root: Path | None = None,
    disabled_policy_rules: Iterable[str] = (),
) -> dict[str, CpdFamilyResult]:
    """Run CPD-native inference for every v0.3 family that matches *case*.

    Returns a mapping from family_id to ``CpdFamilyResult``.
    ``disabled_policy_rules`` is applied to each family that defines the
    named rule.
    """
    if isinstance(disabled_policy_rules, (str, bytes)):
        raise TypeError("disabled_policy_rules must be a list of rule IDs, not a single string")
    requested_disabled = set(disabled_policy_rules)
    known_disableable: set[str] = set()
    all_runtimes = _all_v03_runtimes(Path(knowledge_root).resolve() if knowledge_root is not None else _v03_knowledge_path().resolve())
    _check_case_keys(
        case,
        {node for rt in all_runtimes for node in rt.get("observed_evidence_nodes", [])},
        all_runtimes,
        "any family",
    )
    root = Path(knowledge_root) if knowledge_root is not None else _v03_knowledge_path()
    root = root.resolve()
    results: dict[str, CpdFamilyResult] = {}
    for record in _discover_v03_runtime_records(root):
        runtime = _load_json_artifact(
            record["expected_path"],
            context=(
                f"family ID={record['family_id']!r}; manifest path={record['manifest_path']}; "
                f"expected artifact path={record['expected_path']}; "
                "discovered conflict artifact path(s)=<none>"
            ),
        )
        family_rules = set(disableable_policy_rule_ids(runtime))
        known_disableable |= family_rules
        observed = set(runtime.get("observed_evidence_nodes", []))
        case_keys = set(case.keys())
        if not (observed & case_keys):
            continue
        family_id = record["family_id"]
        if family_id in results:
            raise V03ArtifactDuplicateError(
                _manifest_error_context(
                    family_id=family_id,
                    manifest_path=record["manifest_path"],
                    expected_path=record["expected_path"],
                    conflict_paths=[record["expected_path"]],
                )
                + "; inference result would overwrite an existing family ID"
            )
        if priors is None:
            if prior_profile is not None:
                root_prior, provenance = _resolve_family_prior_profile(runtime, prior_profile)
            elif use_illustrative_reference:
                root_prior, provenance = _resolve_family_prior_profile(runtime, None)
            else:
                raise ValueError(
                    "No prior specified. Supply prior_profile for deployment or set "
                    "use_illustrative_reference=True for publication reproduction/testing."
                )
        else:
            if prior_profile is not None or use_illustrative_reference:
                raise ValueError("Legacy priors cannot be combined with publication prior-profile overrides")
            root_prior, provenance = None, {}
        result = infer_cpd_native_family(
            runtime,
            case,
            priors=priors,
            root_state_prior=root_prior,
            prior_provenance=provenance,
            validate_design=False,
            disabled_policy_rules=requested_disabled & family_rules,
        )
        results[family_id] = result
    unknown = requested_disabled - known_disableable
    if unknown:
        raise ValueError(f"Unknown or non-disableable policy rule(s): {sorted(unknown)}")
    return results


# ------------------------------------------------------------------
# Posterior extraction helpers
# ------------------------------------------------------------------


def extract_v03_disease_posteriors(result: CpdFamilyResult) -> dict[str, float]:
    """Extract disease posterior targets from a ``CpdFamilyResult``.

    ``target_posteriors`` is a ``dict[str, CpdTargetPosterior]`` keyed
    by target node ID.
    """
    posteriors: dict[str, float] = {}
    for target_node, target in result.target_posteriors.items():
        posteriors[target_node] = target.posterior
    return posteriors


def extract_v03_family_inference(
    results: dict[str, CpdFamilyResult],
) -> dict[str, Any]:
    """Build a ``cpd_native_family_inference`` dict compatible with
    the v0.2 API response format."""
    inference: dict[str, Any] = {}
    for family_id, result in results.items():
        inference[family_id] = {
            "target_posteriors": {
                node: {"posterior": t.posterior, "prior": t.prior}
                for node, t in result.target_posteriors.items()
            },
            "evidence_trace": [
                {
                    "node": e.node,
                    "observed_state": e.observed_state,
                    "status": e.status,
                    "reason": e.reason,
                    "rule_id": e.rule_id,
                }
                for e in result.evidence_trace
            ],
            "disabled_policy_rules": list(result.disabled_policy_rules),
            "state_bayes_factors_vs_reference": dict(result.state_bayes_factors_vs_reference),
            "bayes_factor_unavailable": dict(result.bayes_factor_unavailable),
            "graph_prior_marginals": dict(result.graph_prior_marginals),
            "graph_posterior_marginals": dict(result.graph_posterior_marginals),
            "normalizing_constant": result.normalizing_constant,
        }
    return inference
