"""Explicit root-state prior profiles for publication-focused ClinKBE models.

The generative evidence model and the deployment prior are deliberately
separated.  The bundled ``illustrative_reference_v1`` profile exists only for
deterministic reproduction and software regression testing.  Clinical
applications should provide a target-population prior profile derived from the
population in which the model is deployed.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


class PriorProfileError(ValueError):
    """Raised when a prior profile is malformed or incompatible with a family."""


def _knowledge_root() -> Path:
    from .clinical_v0_3_runtime import _v03_knowledge_path
    return _v03_knowledge_path()


def default_illustrative_prior_profile_path() -> Path:
    return _knowledge_root() / "config" / "prior_profiles" / "illustrative_reference_v1.json"


def load_prior_profile(path: Path | str | None = None) -> dict[str, Any]:
    """Load and minimally validate a publication prior profile."""
    profile_path = Path(path) if path is not None else default_illustrative_prior_profile_path()
    profile = json.loads(profile_path.read_text(encoding="utf-8-sig"))
    validate_prior_profile(profile)
    return profile


def validate_state_distribution(state_probabilities: dict[str, Any]) -> dict[str, float]:
    if not isinstance(state_probabilities, dict) or not state_probabilities:
        raise PriorProfileError("state_probabilities must be a non-empty object")
    try:
        probs = {str(k): float(v) for k, v in state_probabilities.items()}
    except (TypeError, ValueError) as exc:
        raise PriorProfileError(f"prior probabilities must be numbers: {exc}") from None
    if not all(math.isfinite(v) for v in probs.values()):
        raise PriorProfileError("prior probabilities must be finite numbers (NaN and infinity are not allowed)")
    if any(v < 0 or v > 1 for v in probs.values()):
        raise PriorProfileError("prior probabilities must lie in [0, 1]")
    total = sum(probs.values())
    if abs(total - 1.0) > 1e-9:
        raise PriorProfileError(f"prior probabilities must sum to 1; got {total:.12g}")
    return probs


def validate_prior_profile(profile: dict[str, Any]) -> None:
    if not isinstance(profile, dict):
        raise PriorProfileError("prior profile must be a JSON object")
    if not str(profile.get("profile_id", "")).strip():
        raise PriorProfileError("prior profile must declare profile_id")
    families = profile.get("families")
    if not isinstance(families, dict) or not families:
        raise PriorProfileError("prior profile must declare families")
    for family_id, spec in families.items():
        if not isinstance(spec, dict):
            raise PriorProfileError(f"family {family_id!r} prior spec must be an object")
        if not str(spec.get("root_node", "")).strip():
            raise PriorProfileError(f"family {family_id!r} must declare root_node")
        probs = validate_state_distribution(spec.get("state_probabilities", {}))
        reference = str(spec.get("reference_state", "none"))
        if reference not in probs:
            raise PriorProfileError(
                f"family {family_id!r} reference_state {reference!r} is absent from state_probabilities"
            )


def family_root_state_prior(profile: dict[str, Any], family_id: str) -> dict[str, float]:
    """Return a normalized root-state distribution for one family."""
    validate_prior_profile(profile)
    families = profile["families"]
    if family_id not in families:
        raise PriorProfileError(f"prior profile has no entry for family {family_id!r}")
    return validate_state_distribution(families[family_id]["state_probabilities"])


def family_prior_metadata(profile: dict[str, Any], family_id: str) -> dict[str, Any]:
    """Return provenance metadata suitable for recording with an inference result."""
    validate_prior_profile(profile)
    spec = profile["families"].get(family_id)
    if spec is None:
        raise PriorProfileError(f"prior profile has no entry for family {family_id!r}")
    return {
        "profile_id": profile["profile_id"],
        "profile_version": profile.get("version"),
        "clinical_calibration": bool(profile.get("clinical_calibration", False)),
        "root_node": spec["root_node"],
        "reference_state": spec.get("reference_state", "none"),
    }


def prior_with_family_prevalence(
    profile: dict[str, Any],
    family_id: str,
    family_prevalence: float,
) -> dict[str, float]:
    """Vary total non-reference family prevalence while preserving composition.

    This utility is intended for prior-sensitivity analysis.  It keeps the
    conditional distribution among non-reference family states exactly as in
    the supplied reference profile and varies only the total probability mass
    assigned to those states.
    """
    q = float(family_prevalence)
    if not 0 < q < 1:
        raise PriorProfileError("family_prevalence must be strictly between 0 and 1")
    validate_prior_profile(profile)
    spec = profile["families"].get(family_id)
    if spec is None:
        raise PriorProfileError(f"prior profile has no entry for family {family_id!r}")
    base = validate_state_distribution(spec["state_probabilities"])
    ref = str(spec.get("reference_state", "none"))
    nonref_total = 1.0 - base[ref]
    if nonref_total <= 0:
        raise PriorProfileError(f"family {family_id!r} has no non-reference prior mass")
    out = {ref: 1.0 - q}
    for state, p in base.items():
        if state == ref:
            continue
        out[state] = q * p / nonref_total
    # Avoid accumulated floating point drift.
    out[ref] = 1.0 - sum(v for k, v in out.items() if k != ref)
    return out
