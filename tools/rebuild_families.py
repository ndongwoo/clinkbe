#!/usr/bin/env python3
"""Build focused clinical_v0.3 CPD-native runtimes for BPPV or Ménière disease.

Usage:
    python tools/rebuild_families.py bppv
    python tools/rebuild_families.py md_hydrops
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
POLICY_PATH = BASE_DIR / "knowledge" / "bundles" / "vestibular" / "clinical_v0_3" / "policies" / "no_legacy_policy.json"
FAMILIES_DIR = BASE_DIR / "knowledge" / "bundles" / "vestibular" / "clinical_v0_3" / "families"

SUPPORTED_FAMILIES = {"bppv", "md_hydrops"}

FORBIDDEN_IDS = {
    "unilateral_abnormal_head_impulse_test",
    "unilateral_vhit_gain_reduction_or_corrective_saccades",
    "bilateral_vhit_gain_reduction",
    "vhit_normal_or_preserved",
}

FORBIDDEN_TERMS = ["legacy", "retired", "shadow", "alias", "compatibility", "migration"]
CANONICAL_RUNTIME_FILENAME = re.compile(
    r"^active_.+_cpd_native_bn_v0_3\.json$"
)
ACTIVE_RUNTIME_GLOB = "active_*cpd_native_bn_v0_3*.json"

# Per-family canonical observation requirements
FAMILY_CANONICAL_OBS = {
    "bppv": {
        "hx_positional_trigger",
        "dh_torsional_upbeating_nystagmus",
        "positional_nystagmus_latency_present",
        "positional_nystagmus_duration_less_than_60s",
        "roll_test_horizontal_nystagmus",
        "horizontal_geotropic_nystagmus",
        "horizontal_apogeotropic_nystagmus",
        "positional_vertigo_without_visible_nystagmus",
    },
    "md_hydrops": {
        "hx_two_or_more_vertigo_episodes",
        "hx_spontaneous_vertigo",
        "hx_attack_duration_20min_to_12h",
        "hx_attack_duration_20min_to_24h",
        "hx_fluctuating_hearing_loss",
        "hx_tinnitus_affected_ear",
        "hx_aural_fullness_affected_ear",
        "hx_aural_symptom_temporal_relation_to_vertigo",
        "audiometry_low_mid_freq_snhl_affected_ear",
        "audiometry_fluctuating_thresholds",
        "vhit_caloric_dissociation_md_like",
        "vemp_abnormality",
        "ecochg_abnormality",
        "delayed_gad_mri_eh_ple",
    },
}


def _has_forbidden_term(s: str) -> bool:
    s_lower = s.lower()
    return any(t in s_lower for t in FORBIDDEN_TERMS)


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _manifest_output_path(manifest: dict) -> Path:
    """Resolve the manifest-declared output path using the runtime policy."""
    family_id = manifest.get("family_id")
    runtime_file = manifest.get("generated_runtime_file")
    if not isinstance(family_id, str) or not family_id:
        raise ValueError("Builder manifest is missing family_id")
    if not isinstance(runtime_file, str) or not runtime_file:
        raise ValueError(
            f"Builder manifest for family ID={family_id!r} is missing generated_runtime_file"
        )

    raw_path = Path(runtime_file)
    if raw_path.is_absolute():
        return raw_path.resolve()
    if raw_path.parts and raw_path.parts[0].lower() == "knowledge":
        return (BASE_DIR / raw_path).resolve()
    if raw_path.parts and raw_path.parts[0].lower() == "generated":
        return (BASE_DIR / "knowledge" / "bundles" / "vestibular" / "clinical_v0_3" / raw_path).resolve()
    return (
        BASE_DIR / "knowledge" / "bundles" / "vestibular" / "clinical_v0_3" / "generated" / raw_path
    ).resolve()


def _resolve_source_spec_path(source_spec_dir: str) -> Path:
    """Resolve builder provenance using the same repository conventions."""
    normalized = source_spec_dir.replace("\\", "/")
    raw_path = Path(normalized)
    if raw_path.is_absolute():
        return raw_path.resolve()
    if raw_path.parts and raw_path.parts[0].lower() == "knowledge":
        return (BASE_DIR / raw_path).resolve()
    if raw_path.parts and raw_path.parts[0].lower() == "clinical_v0_3":
        return (BASE_DIR / "knowledge" / raw_path).resolve()
    if raw_path.parts and raw_path.parts[0].lower() == "families":
        return (BASE_DIR / "knowledge" / "bundles" / "vestibular" / "clinical_v0_3" / raw_path).resolve()
    return (BASE_DIR / raw_path).resolve()


def _production_manifest_sources(
    generated_dir: Path,
) -> dict[str, dict[str, Path]]:
    """Return active family IDs and their declared production locations."""
    families_dir = generated_dir.parent / "families"
    sources: dict[str, dict[str, Path]] = {}
    if not families_dir.is_dir():
        return sources
    for manifest_path in sorted(families_dir.glob("*/family_manifest.json")):
        try:
            manifest = _load_json(manifest_path)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"active manifest parse failure; manifest path={manifest_path}; reason={exc}"
            ) from exc
        family_id = manifest.get("family_id") if isinstance(manifest, dict) else None
        if not isinstance(family_id, str) or not family_id.strip():
            raise ValueError(
                f"active manifest metadata failure; manifest path={manifest_path}; "
                "expected metadata=non-empty string family_id"
            )
        source_dir = manifest_path.parent.resolve()
        try:
            expected_path = _manifest_output_path(manifest)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"active manifest output metadata failure; manifest path={manifest_path}; "
                f"family ID={family_id!r}; reason={exc}"
            ) from exc
        if expected_path.parent != generated_dir:
            raise ValueError(
                f"active manifest output path mismatch; manifest path={manifest_path}; "
                f"family ID={family_id!r}; expected artifact path={expected_path}; "
                f"production generated directory={generated_dir}"
            )
        if not CANONICAL_RUNTIME_FILENAME.fullmatch(expected_path.name):
            raise ValueError(
                f"active manifest output filename mismatch; manifest path={manifest_path}; "
                f"family ID={family_id!r}; expected artifact path={expected_path}; "
                "canonical _v0_3.json filename required"
            )
        if family_id in sources and sources[family_id]["source_dir"] != source_dir:
            raise ValueError(
                f"duplicate active manifest family ID={family_id!r}; "
                f"manifest source directories={sources[family_id]['source_dir']}, {source_dir}"
            )
        sources[family_id] = {
            "source_dir": source_dir,
            "expected_path": expected_path,
            "manifest_path": manifest_path,
        }
    return sources


def _scan_production_active_artifacts(
    generated_dir: Path,
    *,
    output_path: Path,
    family_id: str,
    context: str,
) -> list[Path]:
    """Strictly validate every production active-looking artifact."""
    manifest_sources = _production_manifest_sources(generated_dir)
    repo_root = BASE_DIR.resolve()
    artifact_paths_by_family: dict[str, list[Path]] = {}
    for artifact_path in sorted(generated_dir.glob(ACTIVE_RUNTIME_GLOB)):
        if not artifact_path.is_file():
            continue
        artifact_path = artifact_path.resolve()
        try:
            artifact = _load_json(artifact_path)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"active artifact parse failure; artifact path={artifact_path}; "
                f"{context}; expected metadata=JSON object with non-empty string "
                f"family_id and source_spec_dir; reason={exc}"
            ) from exc
        if not isinstance(artifact, dict):
            raise ValueError(
                f"active artifact metadata failure; artifact path={artifact_path}; "
                f"{context}; expected metadata=JSON object with non-empty string "
                "family_id and source_spec_dir"
            )
        artifact_family_id = artifact.get("family_id")
        if not isinstance(artifact_family_id, str) or not artifact_family_id.strip():
            raise ValueError(
                f"active artifact metadata failure; artifact path={artifact_path}; "
                f"{context}; family_id={artifact_family_id!r}; expected metadata="
                "non-empty string family_id"
            )
        source_spec_dir = artifact.get("source_spec_dir")
        if not isinstance(source_spec_dir, str) or not source_spec_dir.strip():
            raise ValueError(
                f"active artifact metadata failure; artifact path={artifact_path}; "
                f"{context}; family ID={artifact_family_id!r}; source_spec_dir="
                f"{source_spec_dir!r}; expected metadata=non-empty string source_spec_dir"
            )
        resolved_source = _resolve_source_spec_path(source_spec_dir)
        try:
            resolved_source.relative_to(repo_root)
        except ValueError as exc:
            raise ValueError(
                f"active artifact provenance failure; artifact path={artifact_path}; "
                f"family ID={artifact_family_id!r}; source_spec_dir={source_spec_dir!r}; "
                f"expected metadata=source directory inside repository {repo_root}"
            ) from exc
        manifest_record = manifest_sources.get(artifact_family_id)
        if manifest_record is None:
            raise ValueError(
                f"orphan active artifact; artifact path={artifact_path}; "
                f"family ID={artifact_family_id!r}; manifest path=<none>; "
                f"expected active manifest family IDs={sorted(manifest_sources)!r}"
            )
        expected_source = manifest_record["source_dir"]
        if not resolved_source.is_dir() or resolved_source != expected_source:
            raise ValueError(
                f"active artifact provenance mismatch; artifact path={artifact_path}; "
                f"family ID={artifact_family_id!r}; source_spec_dir={source_spec_dir!r}; "
                f"manifest path={manifest_record['manifest_path']}; "
                f"expected source directory={expected_source}"
            )
        expected_artifact_path = manifest_record["expected_path"]
        if artifact_path != expected_artifact_path:
            raise ValueError(
                f"active artifact path mismatch/duplicate; artifact path={artifact_path}; "
                f"family ID={artifact_family_id!r}; manifest path={manifest_record['manifest_path']}; "
                f"expected artifact path={expected_artifact_path}; "
                "another active artifact with the same family ID cannot coexist"
            )
        artifact_paths_by_family.setdefault(artifact_family_id, []).append(artifact_path)

    for artifact_family_id, artifact_paths in sorted(artifact_paths_by_family.items()):
        if len(artifact_paths) > 1:
            conflict_text = ", ".join(str(path) for path in artifact_paths)
            raise ValueError(
                f"duplicate active production artifacts; family ID={artifact_family_id!r}; "
                f"artifact paths={conflict_text}; expected active artifact exactly one"
            )
    return artifact_paths_by_family.get(family_id, [])


def _is_within_directory(path: Path, directory: Path) -> bool:
    """Return whether a resolved path is the directory or one of its children."""
    try:
        path.relative_to(directory)
    except ValueError:
        return False
    return True


def _validate_output_before_write(
    output_path: Path,
    manifest: dict,
    runtime: dict,
    *,
    manifest_path: Path,
    generated_dir: Path | None = None,
) -> None:
    """Validate naming, family parity, and duplicate artifacts before write."""
    family_id = manifest.get("family_id")
    expected_path = _manifest_output_path(manifest)
    output_path = output_path.resolve()
    generated_dir = (
        generated_dir
        if generated_dir is not None
        else BASE_DIR / "knowledge" / "bundles" / "vestibular" / "clinical_v0_3" / "generated"
    ).resolve()

    context = (
        f"family ID={family_id!r}; manifest path={manifest_path}; "
        f"expected artifact path={expected_path}; "
    )
    if expected_path.parent != generated_dir:
        raise ValueError(
            context
            + f"declared output is outside production generated directory {generated_dir}"
        )
    if not CANONICAL_RUNTIME_FILENAME.fullmatch(expected_path.name):
        raise ValueError(
            context
            + "manifest output filename must use canonical _v0_3.json naming"
        )
    if runtime.get("family_id") != family_id:
        raise ValueError(
            context
            + f"builder artifact metadata family_id={runtime.get('family_id')!r} "
            + f"does not match manifest family_id={family_id!r}"
        )

    source_spec_dir = runtime.get("source_spec_dir")
    if not isinstance(source_spec_dir, str) or not source_spec_dir.strip():
        raise ValueError(
            context
            + "builder artifact metadata source_spec_dir must be a non-empty string"
        )
    resolved_source = _resolve_source_spec_path(source_spec_dir)
    expected_source = manifest_path.parent.resolve()
    try:
        resolved_source.relative_to(BASE_DIR.resolve())
    except ValueError as exc:
        raise ValueError(
            context
            + f"builder artifact source_spec_dir={source_spec_dir!r} escapes repository root"
        ) from exc
    if resolved_source != expected_source:
        raise ValueError(
            context
            + f"builder artifact source_spec_dir={source_spec_dir!r} resolves to "
            + f"{resolved_source}, expected source directory {expected_source}"
        )

    # Production integrity is always scanned, regardless of the destination.
    # A single valid canonical artifact is allowed to coexist with an external
    # validation output; duplicate active artifacts have already failed above.
    family_artifacts = _scan_production_active_artifacts(
        generated_dir,
        output_path=output_path,
        family_id=family_id,
        context=context,
    )
    is_production_output = _is_within_directory(output_path, generated_dir)
    if not is_production_output:
        return
    if output_path != expected_path:
        raise ValueError(
            context
            + f"production active output {output_path} must equal the canonical manifest path"
        )
    conflicts = [path for path in family_artifacts if path != output_path]
    if conflicts:
        conflict_text = ", ".join(str(path) for path in conflicts)
        raise ValueError(
            context
            + "another active artifact with the same family ID already exists: "
            + conflict_text
            + "; refusing to create a second active filename"
        )


def _validate(policy: dict, nodes: list[dict], cpds: list[dict], obs: list[str],
              family: str) -> list[str]:
    """Return list of validation violation strings."""
    violations: list[str] = []
    node_ids = {n["id"] for n in nodes}
    node_by_id = {n["id"]: n for n in nodes}

    # Node IDs unique
    if len(node_ids) != len(nodes):
        violations.append("Node IDs are not unique")

    # No forbidden node IDs
    for nid in node_ids:
        if nid in FORBIDDEN_IDS:
            violations.append(f"Forbidden node ID: {nid}")

    # No forbidden terms
    for n in nodes:
        if _has_forbidden_term(n["id"]):
            violations.append(f"Forbidden term in node ID: {n['id']}")
    for c in cpds:
        if _has_forbidden_term(c["id"]):
            violations.append(f"Forbidden term in CPD ID: {c['id']}")
        if _has_forbidden_term(c["node"]):
            violations.append(f"Forbidden term in CPD child: {c['node']}")
        for p in c["parents"]:
            if _has_forbidden_term(p):
                violations.append(f"Forbidden term in CPD parent: {p}")
    for o in obs:
        if _has_forbidden_term(o):
            violations.append(f"Forbidden term in observed evidence: {o}")

    # CPD children exist in nodes
    for c in cpds:
        if c["node"] not in node_ids:
            violations.append(f"CPD child '{c['node']}' not in nodes")

    # CPD parents exist in nodes
    for c in cpds:
        for p in c["parents"]:
            if p not in node_ids:
                violations.append(f"CPD parent '{p}' not in nodes")

    # CPD rows sum to 1.0
    for c in cpds:
        for row in c["probability_rows"]:
            total = sum(row["probabilities"].values())
            if abs(total - 1.0) > 1e-9:
                violations.append(
                    f"CPD '{c['id']}' row sums to {total:.12f} (expected 1.0)"
                )

    # Observed evidence nodes exist in nodes
    for o in obs:
        if o not in node_ids:
            violations.append(f"Observed evidence '{o}' not in nodes")

    # Observed evidence nodes are raw_observation
    for o in obs:
        n = node_by_id.get(o)
        if n and n["node_type"] != "raw_observation":
            violations.append(f"Observed evidence '{o}' is not raw_observation (is {n['node_type']})")

    # Required canonical observed nodes present (per-family)
    family_canon = FAMILY_CANONICAL_OBS.get(family, set())
    obs_set = set(obs)
    for canon in family_canon:
        if canon not in obs_set:
            violations.append(f"Missing canonical observation: {canon}")

    return violations


def build_runtime(nodes: list[dict], cpds: list[dict], obs: list[str],
                  rules: list[dict], manifest: dict, family: str) -> dict:
    """Build the generated runtime JSON."""
    # Copy nodes with only essential fields
    graph_nodes = []
    for n in nodes:
        entry = {"id": n["id"], "node_type": n["node_type"], "states": n["states"]}
        if "label" in n:
            entry["label"] = n["label"]
        if "clinical_scope" in n:
            entry["clinical_scope"] = n["clinical_scope"]
        if "value_type" in n:
            entry["value_type"] = n["value_type"]
        graph_nodes.append(entry)

    # Copy CPDs with only essential fields
    graph_cpds = []
    for c in cpds:
        entry = {
            "id": c["id"],
            "node": c["node"],
            "parents": c["parents"],
            "probability_rows": c["probability_rows"],
        }
        for optional_key in ("prior_role", "prior_profile_id", "clinical_calibration"):
            if optional_key in c:
                entry[optional_key] = c[optional_key]
        graph_cpds.append(entry)

    # Build posterior_projections from manifest disease_posterior_targets.
    # Use actual family_state states from the manifest (not derived from
    # disease names) so that family-state nodes remain generic.
    # states are present/absent work correctly.
    family_state_nodes = manifest.get("family_state_nodes", [])
    disease_posterior_targets = manifest.get("disease_posterior_targets", [])
    root_prior = manifest.get("root_prior_from_disease_priors", {})
    state_to_disease = root_prior.get("state_to_disease_prior", {})
    # Invert: disease -> state
    disease_to_state = {v: k for k, v in state_to_disease.items()}
    # Extract the first family state ID (handle both string and dict formats)
    if family_state_nodes:
        first = family_state_nodes[0]
        source_node = first["id"] if isinstance(first, dict) else first
    else:
        source_node = None
    posterior_projections = []
    for disease in disease_posterior_targets:
        # Use the manifest-inverted mapping when available; fall back to
        # stripping the dx_ prefix for families that don't declare
        # root_prior_from_disease_priors.
        if disease in disease_to_state:
            family_state = disease_to_state[disease]
        else:
            family_state = disease[3:] if disease.startswith("dx_") else disease
        if source_node:
            posterior_projections.append({
                "target_node": disease,
                "source_node": source_node,
                "state_weights": [{"state": family_state, "weight": 1.0}],
            })
        else:
            posterior_projections.append({
                "target_node": disease,
                "state_weights": [{"state": family_state, "weight": 1.0}],
            })

    # If the manifest declares posterior_projections directly (e.g. BPPV
    # with partial weights), use them verbatim.  This preserves families
    # where a single family_state contributes with weight != 1.0.
    manifest_projections = manifest.get("posterior_projections")
    if manifest_projections:
        posterior_projections = manifest_projections

    runtime = {
        "family_id": manifest["family_id"],
        "family": manifest["family_id"],
        "cpd_design_id": manifest.get(
            "cpd_design_id",
            f"active_{manifest['family_id'].replace(' ', '_')}_cpd_native_bn_v0_3",
        ),
        "clinical_version": manifest["clinical_version"],
        "artifact_role": manifest.get("artifact_role", "generated_runtime")
        if manifest.get("artifact_role") == "safety_overlay"
        else "generated_runtime",
        "source_spec_dir": f"knowledge/bundles/vestibular/clinical_v0_3/families/{family}",
        "source_policy": manifest.get("source_policy", "clinkbe_bppv_md_focused_policy"),
        "graph": {
            "nodes": graph_nodes,
            "cpds": graph_cpds,
        },
        "observed_evidence_nodes": obs,
        "evidence_suppression_rules": rules,
        "family_state_nodes": family_state_nodes,
        "disease_posterior_targets": disease_posterior_targets,
        "posterior_projections": posterior_projections,
    }

    # Publication-focused priors are supplied directly at the family root.
    # The manifest records the root node, reference state, and default
    # illustrative profile.  This keeps target-population prevalence separate
    # from the evidence model.
    if "prior_profile_spec" in manifest:
        runtime["prior_profile_spec"] = manifest["prior_profile_spec"]

    # Legacy disease-target-derived overrides are retained only for backward
    # compatibility with non-publication bundles.
    if "root_prior_from_disease_priors" in manifest:
        runtime["root_prior_from_disease_priors"] = manifest["root_prior_from_disease_priors"]

    # Include acceptance_criteria if present in manifest (BPPV-specific).
    if "acceptance_criteria" in manifest:
        runtime["acceptance_criteria"] = manifest["acceptance_criteria"]

    # Include root_prior if present in manifest (used by safety overlays
    # that declare a simple hardcoded root prior rather than disease-derived).
    if "root_prior" in manifest:
        runtime["root_prior"] = manifest["root_prior"]

    return runtime


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate a focused BPPV/MD clinical_v0.3 runtime from source specs."
    )
    parser.add_argument(
        "family",
        help="Family name: bppv or md_hydrops.",
    )
    parser.add_argument(
        "--output",
        help="Output path for the generated runtime JSON.",
    )
    args = parser.parse_args()

    # Check supported families
    if args.family not in SUPPORTED_FAMILIES:
        print(f"ERROR: Family '{args.family}' is not supported. Supported: {sorted(SUPPORTED_FAMILIES)}", file=sys.stderr)
        return 1

    family_dir = FAMILIES_DIR / args.family

    # Load source specs
    manifest = _load_json(family_dir / "family_manifest.json")
    nodes_doc = _load_json(family_dir / "nodes.json")
    cpds_doc = _load_json(family_dir / "cpds.json")
    obs_doc = _load_json(family_dir / "observed_evidence.json")
    corr_doc = _load_json(family_dir / "correlation_policy.json")

    nodes = nodes_doc["nodes"]
    cpds = cpds_doc["cpds"]
    obs = obs_doc["observed_evidence_nodes"]
    rules = corr_doc["rules"]

    # Load policy
    policy = _load_json(POLICY_PATH)

    # Validate
    violations = _validate(policy, nodes, cpds, obs, args.family)
    if violations:
        print("FAIL: validation violations:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    # Evidence rules may only refer to accepted raw observations; a rule that
    # names any other node could never act on a case.
    rule_violations = []
    accepted = set(obs)
    for rule in rules:
        referenced = []
        for key in ("node", "aggregate_node", "inner_node", "outer_node"):
            if rule.get(key):
                referenced.append(rule[key])
        for key in ("nodes", "specific_nodes", "cluster_nodes"):
            referenced.extend(rule.get(key, []) or [])
        for node in referenced:
            if node not in accepted:
                rule_violations.append(
                    f"rule {rule.get('rule_id') or rule.get('rule_type')!r} references {node!r}, "
                    "which is not an accepted raw observation"
                )
    if rule_violations:
        print("FAIL: evidence-rule violations:", file=sys.stderr)
        for v in rule_violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    # Build runtime
    runtime = build_runtime(nodes, cpds, obs, rules, manifest, args.family)

    # Determine and validate output path before creating directories or
    # writing bytes.  Production active output uses the manifest's canonical
    # filename; external explicit paths remain available for isolated builds.
    manifest_path = family_dir / "family_manifest.json"
    try:
        declared_output_path = _manifest_output_path(manifest)
        if args.output is None:
            output_path = declared_output_path
        else:
            output_path = Path(args.output)
            if not output_path.is_absolute():
                output_path = (Path.cwd() / output_path).resolve()
        _validate_output_before_write(
            output_path,
            manifest,
            runtime,
            manifest_path=manifest_path,
        )
    except ValueError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    # Create output directory if needed
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write atomically so a failed or interrupted build cannot leave a partial
    # active artifact behind.
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")
    try:
        with open(temporary_path, "w", encoding="utf-8") as fh:
            json.dump(runtime, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    print(f"PASS: generated {output_path}")
    print(f"  Nodes    : {len(nodes)}")
    print(f"  CPDs     : {len(cpds)}")
    print(f"  Observed : {len(obs)}")
    print(f"  Rules    : {len(rules)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
