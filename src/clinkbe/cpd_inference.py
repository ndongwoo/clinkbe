from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any, Iterable
import json
import math


UNKNOWN_VALUES = {
    None,
    "",
    "unknown",
    "Unknown",
    "UNKNOWN",
    "na",
    "n/a",
    "NA",
    "not_available",
    "not_tested",
    "not_asked",
    "not_yet_observed",
}


@dataclass(slots=True)
class CpdEvidenceItem:
    """One observed node that was consumed or ignored by a CPD-native family graph."""

    node: str
    observed_state: str
    status: str
    reason: str = ""
    rule_id: str = ""


@dataclass(slots=True)
class CpdTargetPosterior:
    """Projected posterior surface from a family-scoped CPD-native graph."""

    target_node: str
    prior: float
    posterior: float
    source_marginals: dict[str, float]
    evidence_trace: list[CpdEvidenceItem] = field(default_factory=list)
    inference_mode: str = "cpd_native_family_scoped_exact_enumeration"
    cpd_design_id: str = ""
    family: str = ""


@dataclass(slots=True)
class CpdFamilyResult:
    """Inference result for one CPD-native family design."""

    design_id: str
    family: str
    target_posteriors: dict[str, CpdTargetPosterior]
    evidence_trace: list[CpdEvidenceItem]
    graph_prior_marginals: dict[str, dict[str, float]]
    graph_posterior_marginals: dict[str, dict[str, float]]
    normalizing_constant: float
    root_node: str = ""
    reference_state: str = "none"
    state_bayes_factors_vs_reference: dict[str, float] = field(default_factory=dict)
    prior_provenance: dict[str, Any] = field(default_factory=dict)
    # Modeling-policy rules that the caller switched off for this run (e.g. for
    # a sensitivity analysis).  Empty for the released default policy.
    disabled_policy_rules: list[str] = field(default_factory=list)
    # Root states whose Bayes factor cannot be computed from prior and
    # posterior odds (e.g. a zero prior gives 0/0), with the reason.
    bayes_factor_unavailable: dict[str, str] = field(default_factory=dict)


class CpdInferenceError(ValueError):
    """Raised when a CPD-native family design is invalid or not inferable."""


class CaseInputError(ValueError):
    """Raised when a case contains unrecognized observation names or values."""


def validate_case_values(design: dict[str, Any], observed_values: dict[str, Any]) -> None:
    """Reject values that are not a state of their observation node.

    Accepted values are the node's states (``yes``/``no``), booleans, and the
    unknown spellings in ``UNKNOWN_VALUES`` (case-insensitive).  Anything else
    (``1``, ``"true"``, ``"positive"``, typos) raises :class:`CaseInputError`
    instead of being dropped, so a result never silently omits an entered value.
    """

    node_states = _node_state_map(design)
    observed = set(design.get("observed_evidence_nodes") or node_states)
    problems = []
    for node in sorted(set(observed_values) & observed):
        try:
            state = _normalize_state(observed_values[node])
        except CaseInputError as exc:
            problems.append(f"{node}: {exc}")
            continue
        if state != "unknown" and state not in node_states.get(node, []):
            allowed = sorted(node_states.get(node, [])) + ["unknown"]
            problems.append(f"{node}={observed_values[node]!r} is not one of {allowed}")
    if problems:
        raise CaseInputError("Invalid observation value(s): " + "; ".join(problems))


_PRIOR_MARGINAL_CACHE: dict[str, tuple[float, dict[str, dict[str, float]]]] = {}
_ACTIVE_DESIGN_CACHE: dict[tuple[tuple[str, float], ...], list[dict[str, Any]]] = {}


_UNKNOWN_TOKENS = {str(item).strip().lower() for item in UNKNOWN_VALUES if item is not None}


def _normalize_state(value: Any) -> str:
    if value is None:
        return "unknown"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if not isinstance(value, str):
        raise CaseInputError(
            f"Observation values must be strings, booleans or None; got {type(value).__name__} {value!r}"
        )
    state = value.strip().lower()
    return "unknown" if state in _UNKNOWN_TOKENS else state


def _clamp_probability(value: float, eps: float = 1e-12) -> float:
    return min(max(float(value), eps), 1.0 - eps)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def active_cpd_native_design_paths(bundle: Any) -> list[Path]:
    """Return manifest-declared active CPD-native family design files.

    The loader does not need a new bundle field for every future CPD-native
    migration.  Any manifest ``core_files`` key ending in
    ``_cpd_native_bn_design`` is treated as a family-scoped CPD design that can
    be consumed by this generic engine.
    """

    root = Path(getattr(bundle, "root"))
    core_files = (getattr(bundle, "manifest", {}) or {}).get("core_files", {}) or {}
    paths: list[Path] = []
    for key, relative_path in sorted(core_files.items()):
        if not str(key).endswith("_cpd_native_bn_design"):
            continue
        path = root / str(relative_path)
        if path.exists():
            paths.append(path)
    return paths


def load_active_cpd_native_designs(bundle: Any) -> list[dict[str, Any]]:
    paths = active_cpd_native_design_paths(bundle)
    cache_key = tuple((str(path), path.stat().st_mtime) for path in paths)
    cached = _ACTIVE_DESIGN_CACHE.get(cache_key)
    if cached is not None:
        return cached
    designs = [_read_json(path) for path in paths]
    for design in designs:
        validate_cpd_native_design(design)
    _ACTIVE_DESIGN_CACHE[cache_key] = designs
    return designs


def _node_state_map(design: dict[str, Any]) -> dict[str, list[str]]:
    nodes = design.get("graph", {}).get("nodes", [])
    out: dict[str, list[str]] = {}
    for node in nodes:
        node_id = str(node["id"])
        states = [str(state) for state in node.get("states", [])]
        if not states:
            raise CpdInferenceError(f"Node {node_id!r} has no states")
        if node_id in out:
            raise CpdInferenceError(f"Duplicate CPD node: {node_id}")
        out[node_id] = states
    return out


def _cpd_node_id(cpd: dict[str, Any]) -> str:
    return str(cpd.get("node", cpd.get("child_node", "")))


def _cpd_parent_ids(cpd: dict[str, Any]) -> list[str]:
    return [str(parent) for parent in cpd.get("parents", cpd.get("parent_nodes", []))]


def _probability_rows(cpd: dict[str, Any]) -> list[dict[str, Any]]:
    rows = cpd.get("probability_rows")
    if rows is not None:
        return list(rows)
    # Compact root-CPD fallback: {"probabilities": {state: p}}
    if "probabilities" in cpd:
        return [{"when": {}, "probabilities": dict(cpd["probabilities"])}]
    raise CpdInferenceError(f"CPD {_cpd_node_id(cpd)!r} has no probability_rows")


def _topological_order(node_states: dict[str, list[str]], cpds: list[dict[str, Any]]) -> list[str]:
    children = {_cpd_node_id(cpd) for cpd in cpds}
    missing_cpds = set(node_states) - children
    if missing_cpds:
        raise CpdInferenceError(
            "Every node in a CPD-native exact graph needs a CPD; missing: "
            + ", ".join(sorted(missing_cpds))
        )

    parents_by_node = {_cpd_node_id(cpd): set(_cpd_parent_ids(cpd)) for cpd in cpds}
    for node, parents in parents_by_node.items():
        for parent in parents:
            if parent not in node_states:
                raise CpdInferenceError(f"CPD for {node!r} references unknown parent {parent!r}")

    remaining = set(node_states)
    order: list[str] = []
    while remaining:
        ready = sorted(node for node in remaining if not (parents_by_node[node] & remaining))
        if not ready:
            cycle = ", ".join(sorted(remaining))
            raise CpdInferenceError(f"CPD graph is cyclic or has unresolved parents: {cycle}")
        order.extend(ready)
        remaining -= set(ready)
    return order


def validate_cpd_native_design(design: dict[str, Any]) -> None:
    """Validate the generic CPD-native design schema used by exact enumeration."""

    graph = design.get("graph")
    if not isinstance(graph, dict):
        raise CpdInferenceError("CPD-native design requires a graph object")
    node_states = _node_state_map(design)
    cpds = list(graph.get("cpds", []))
    if not cpds:
        raise CpdInferenceError("CPD-native design requires graph.cpds")
    _topological_order(node_states, cpds)

    seen_cpd_nodes: set[str] = set()
    for cpd in cpds:
        child = _cpd_node_id(cpd)
        if child not in node_states:
            raise CpdInferenceError(f"CPD child {child!r} is not declared as a graph node")
        if child in seen_cpd_nodes:
            raise CpdInferenceError(f"Duplicate CPD for node {child!r}")
        seen_cpd_nodes.add(child)
        parents = _cpd_parent_ids(cpd)
        rows = _probability_rows(cpd)
        parent_state_count = 1
        for parent in parents:
            parent_state_count *= len(node_states[parent])
        if len(rows) != parent_state_count:
            raise CpdInferenceError(
                f"CPD {child!r} has {len(rows)} rows but expected {parent_state_count} "
                "parent-state combinations"
            )
        seen_when: set[tuple[tuple[str, str], ...]] = set()
        for row in rows:
            when = {str(k): str(v) for k, v in (row.get("when") or {}).items()}
            if set(when) != set(parents):
                raise CpdInferenceError(
                    f"CPD {child!r} row has parents {sorted(when)} but expected {parents}"
                )
            key = tuple(sorted(when.items()))
            if key in seen_when:
                raise CpdInferenceError(f"CPD {child!r} has duplicate row for {dict(key)}")
            seen_when.add(key)
            probabilities = {str(k): float(v) for k, v in row.get("probabilities", {}).items()}
            if set(probabilities) != set(node_states[child]):
                raise CpdInferenceError(
                    f"CPD {child!r} probabilities cover {sorted(probabilities)} but "
                    f"node states are {node_states[child]}"
                )
            total = sum(probabilities.values())
            if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
                raise CpdInferenceError(f"CPD {child!r} row probabilities sum to {total}, not 1")

    projections = design.get("posterior_projections", [])
    if not projections:
        raise CpdInferenceError("CPD-native design requires posterior_projections")
    for projection in projections:
        source_node = str(projection.get("source_node", ""))
        if source_node not in node_states:
            raise CpdInferenceError(
                f"Projection for {projection.get('target_node')!r} uses unknown source node {source_node!r}"
            )
        for item in projection.get("state_weights", []):
            if str(item.get("state")) not in node_states[source_node]:
                raise CpdInferenceError(
                    f"Projection for {projection.get('target_node')!r} uses unknown state "
                    f"{item.get('state')!r} on node {source_node!r}"
                )


def _cpd_probability(cpd: dict[str, Any], assignment: dict[str, str], state: str) -> float:
    parents = _cpd_parent_ids(cpd)
    for row in _probability_rows(cpd):
        when = {str(k): str(v) for k, v in (row.get("when") or {}).items()}
        if all(assignment.get(parent) == when[parent] for parent in parents):
            return float(row["probabilities"][state])
    raise CpdInferenceError(f"No matching CPD row for {_cpd_node_id(cpd)!r}")


def _all_assignments(node_order: list[str], node_states: dict[str, list[str]]) -> Iterable[dict[str, str]]:
    for states in product(*(node_states[node] for node in node_order)):
        yield dict(zip(node_order, states))


def _assignment_probability(
    assignment: dict[str, str], cpd_by_node: dict[str, dict[str, Any]], node_order: list[str]
) -> float:
    prob = 1.0
    for node in node_order:
        prob *= _cpd_probability(cpd_by_node[node], assignment, assignment[node])
    return prob


def _compiled_cpd_tables(
    cpds: list[dict[str, Any]]
) -> dict[str, tuple[list[str], dict[tuple[str, ...], dict[str, float]]]]:
    compiled: dict[str, tuple[list[str], dict[tuple[str, ...], dict[str, float]]]] = {}
    for cpd in cpds:
        child = _cpd_node_id(cpd)
        parents = _cpd_parent_ids(cpd)
        table: dict[tuple[str, ...], dict[str, float]] = {}
        for row in _probability_rows(cpd):
            when = {str(k): str(v) for k, v in (row.get("when") or {}).items()}
            key = tuple(when[parent] for parent in parents)
            table[key] = {str(state): float(prob) for state, prob in row["probabilities"].items()}
        compiled[child] = (parents, table)
    return compiled


def _prior_cache_key(design: dict[str, Any], cpds: list[dict[str, Any]]) -> str:
    root_rows: list[tuple[str, tuple[tuple[str, float], ...]]] = []
    for cpd in cpds:
        if _cpd_parent_ids(cpd):
            continue
        rows = _probability_rows(cpd)
        if rows:
            root_rows.append(
                (
                    _cpd_node_id(cpd),
                    tuple(sorted((str(k), float(v)) for k, v in rows[0]["probabilities"].items())),
                )
            )
    return repr((design.get("cpd_design_id", design.get("design_id", "")), tuple(sorted(root_rows))))


def _enumerate_marginals(
    *,
    node_order: list[str],
    node_states: dict[str, list[str]],
    compiled_tables: dict[str, tuple[list[str], dict[tuple[str, ...], dict[str, float]]]],
    evidence: dict[str, str] | None = None,
) -> tuple[float, dict[str, dict[str, float]]]:
    evidence = evidence or {}
    marginals = {node: {state: 0.0 for state in states} for node, states in node_states.items()}
    assignment: dict[str, str] = {}
    total = 0.0

    def rec(index: int, weight: float) -> None:
        nonlocal total
        if index == len(node_order):
            total += weight
            for node, state in assignment.items():
                marginals[node][state] += weight
            return
        node = node_order[index]
        parents, table = compiled_tables[node]
        parent_key = tuple(assignment[parent] for parent in parents)
        probabilities = table[parent_key]
        states = [evidence[node]] if node in evidence else node_states[node]
        for state in states:
            p = probabilities[state]
            if p <= 0:
                continue
            assignment[node] = state
            rec(index + 1, weight * p)
            del assignment[node]

    rec(0, 1.0)
    return total, marginals


MODELING_POLICY_CLASS = "modeling_policy"


def disableable_policy_rule_ids(design: dict[str, Any]) -> list[str]:
    """Return the IDs of rules that express a modeling policy and may be disabled.

    Structural correlation rules (aggregate/specific, nested windows) prevent
    the same clinical event from being counted twice and are never disableable.
    Rules tagged ``policy_class == "modeling_policy"`` (for example, excluding
    selected negative optional tests) are a deliberate choice rather than a
    consequence of the CPDs, so callers may switch them off to see what full
    conditioning on all recorded evidence would give.
    """

    return [
        str(rule["rule_id"])
        for rule in design.get("evidence_suppression_rules", []) or []
        if rule.get("rule_id") and rule.get("policy_class") == MODELING_POLICY_CLASS
    ]


def _check_disabled_policy_rules(design: dict[str, Any], disabled: Iterable[str]) -> frozenset[str]:
    if isinstance(disabled, (str, bytes)):
        raise TypeError("disabled_policy_rules must be a list of rule IDs, not a single string")
    requested = frozenset(str(item) for item in disabled)
    allowed = set(disableable_policy_rule_ids(design))
    unknown = sorted(requested - allowed)
    if unknown:
        raise ValueError(
            f"Cannot disable rule(s) {unknown} for family {design.get('family')!r}; "
            f"only modeling-policy rules can be disabled: {sorted(allowed)}"
        )
    return requested


def _observed_state(observed_values: dict[str, Any], node_states: dict[str, list[str]], node: str) -> str:
    """Return the normalized observed state of *node*, or ``unknown``."""

    if node not in node_states:
        return "unknown"
    state = _normalize_state(observed_values.get(node, "unknown"))
    return state if state in node_states[node] else "unknown"


def _suppressed_observed_evidence_nodes(
    design: dict[str, Any],
    observed_values: dict[str, Any],
    node_states: dict[str, list[str]],
    disabled_rule_ids: frozenset[str] = frozenset(),
) -> dict[str, tuple[str, str]]:
    """Return observed evidence nodes suppressed by generic design-level policies.

    The result maps each suppressed node to ``(reason, rule_id)``.

    This is intentionally small and family-agnostic.  Some modules contain a
    broad aggregate raw observation plus more specific child observations.  In
    those cases, consuming both as independent CPD children would recreate the
    double-counting problem that CPD-native migration is meant to reduce.
    """

    suppressed_reasons: dict[str, str] = {}
    suppressed: dict[str, tuple[str, str]] = {}
    for rule in design.get("evidence_suppression_rules", []) or []:
        rule_type = str(rule.get("rule_type", ""))
        rule_id = str(rule.get("rule_id", ""))
        if rule_id and rule_id in disabled_rule_ids:
            continue
        # Each branch below records reasons in ``suppressed_reasons``; they are
        # tagged with this rule's ID once the branch finishes.
        before = dict(suppressed_reasons)
        _apply_suppression_rule(rule, rule_type, observed_values, node_states, suppressed_reasons)
        for node, reason in suppressed_reasons.items():
            if before.get(node) != reason:
                suppressed[node] = (reason, rule_id)
    return suppressed


def _apply_suppression_rule(
    rule: dict[str, Any],
    rule_type: str,
    observed_values: dict[str, Any],
    node_states: dict[str, list[str]],
    suppressed: dict[str, str],
) -> None:
    # The branches below predate this helper and end with ``continue``; the
    # single-pass loop keeps that control flow unchanged ("stop this rule").
    for _once in (None,):
        if rule_type == "suppress_aggregate_when_specific_present":
            aggregate = str(rule.get("aggregate_node", ""))
            if not aggregate:
                continue
            specific_nodes = [str(node) for node in rule.get("specific_nodes", [])]
            any_specific_observed = False
            for node in specific_nodes:
                if node not in node_states:
                    continue
                state = _normalize_state(observed_values.get(node, "unknown"))
                if state != "unknown" and state in node_states[node]:
                    any_specific_observed = True
                    break
            if not any_specific_observed:
                continue
            aggregate_state = _normalize_state(observed_values.get(aggregate, "unknown"))
            if aggregate_state != "unknown":
                suppressed[aggregate] = str(
                    rule.get("reason", "aggregate_evidence_suppressed_by_specific_observation")
                )
            continue

        if rule_type == "suppress_specific_when_aggregate_present":
            aggregate_nodes = [str(node) for node in rule.get("aggregate_nodes", [])]
            specific_nodes = [str(node) for node in rule.get("specific_nodes", [])]
            reason = str(rule.get("reason", "specific_evidence_suppressed_by_aggregate_observation"))
            aggregate_present = False
            for aggregate in aggregate_nodes:
                if aggregate not in node_states:
                    continue
                state = _normalize_state(observed_values.get(aggregate, "unknown"))
                if state != "unknown" and state in node_states[aggregate]:
                    aggregate_present = True
                    break
            if not aggregate_present:
                continue
            for node in specific_nodes:
                if node not in node_states:
                    continue
                state = _normalize_state(observed_values.get(node, "unknown"))
                if state != "unknown" and state in node_states[node]:
                    suppressed[node] = reason
            continue

        if rule_type == "suppress_observed_states":
            nodes = [str(node) for node in rule.get("nodes", [])]
            states = {str(state).lower() for state in rule.get("states", [])}
            reason = str(rule.get("reason", "observed_state_suppressed_by_design_policy"))
            for node in nodes:
                if node not in node_states:
                    continue
                state = _normalize_state(observed_values.get(node, "unknown"))
                if state == "unknown" or state not in node_states[node]:
                    continue
                if state in states:
                    suppressed[node] = reason
            continue

        if rule_type == "suppress_node_unless_any_specific_present":
            node = str(rule.get("node", ""))
            if not node:
                continue
            node_state = _normalize_state(observed_values.get(node, "unknown"))
            if node_state == "unknown":
                continue
            specific_nodes = [str(item) for item in rule.get("specific_nodes", [])]
            specific_states = {str(item).lower() for item in rule.get("specific_states", [])}
            any_specific_observed = False
            for specific_node in specific_nodes:
                if specific_node not in node_states:
                    continue
                state = _normalize_state(observed_values.get(specific_node, "unknown"))
                if state == "unknown" or state not in node_states[specific_node]:
                    continue
                if specific_states and state not in specific_states:
                    continue
                any_specific_observed = True
                break
            if not any_specific_observed:
                suppressed[node] = str(
                    rule.get("reason", "node_suppressed_without_required_specific_context")
                )
            continue

        if rule_type == "suppress_correlated_sibling_nodes_except_one":
            cluster_nodes = [str(node) for node in rule.get("cluster_nodes", [])]
            priority_order = [str(node) for node in rule.get("priority_order", cluster_nodes)]
            priority = {node: index for index, node in enumerate(priority_order)}
            observed: list[tuple[str, str]] = []
            for node in cluster_nodes:
                if node not in node_states:
                    continue
                state = _normalize_state(observed_values.get(node, "unknown"))
                if state != "unknown" and state in node_states[node]:
                    observed.append((node, state))
            if len(observed) <= 1:
                continue
            if bool(rule.get("apply_only_when_observed_states_same", False)):
                observed_states = {state for _node, state in observed}
                if len(observed_states) != 1:
                    continue
            allowed_same_states = {
                str(state).lower() for state in rule.get("apply_only_when_all_observed_states_are", [])
            }
            if allowed_same_states:
                observed_states = {state for _node, state in observed}
                if len(observed_states) != 1 or not observed_states <= allowed_same_states:
                    continue
            positive_nodes = [item for item in observed if item[1] == "yes"]
            candidates = positive_nodes or observed
            retained_node, _ = min(
                candidates, key=lambda item: priority.get(item[0], len(priority) + cluster_nodes.index(item[0]))
            )
            reason = str(
                rule.get(
                    "reason",
                    "correlated_sibling_evidence_suppressed_by_dominant_observation",
                )
            )
            for node, _state in observed:
                if node != retained_node:
                    suppressed[node] = reason
            continue

        if rule_type == "nested_window_observation_pair":
            _apply_nested_window_pair(rule, observed_values, node_states, suppressed)
            continue


class EvidenceConflictError(CpdInferenceError):
    """Raised when observations that describe the same event contradict each other."""


def _apply_nested_window_pair(
    rule: dict[str, Any],
    observed_values: dict[str, Any],
    node_states: dict[str, list[str]],
    suppressed: dict[str, str],
) -> None:
    """Keep only the informative member of a nested pair of window observations.

    ``inner_node`` asks whether a quantity lies in a narrow window and
    ``outer_node`` asks about a wider window that contains it (for example,
    attack duration 20 min-12 h inside 20 min-24 h).  When both describe the
    same event, a positive inner answer implies a positive outer answer, and a
    negative outer answer implies a negative inner answer.  The implied answer
    adds no information, so it is dropped:

    * inner yes, outer yes -> keep inner (same result as entering inner yes alone)
    * inner no,  outer no  -> keep outer (same result as entering outer no alone)
    * inner no,  outer yes -> keep both (together they place the value between
      the two windows; neither is implied by the other)
    * inner yes, outer no  -> logically impossible for the same event; rejected
    """

    inner = str(rule["inner_node"])
    outer = str(rule["outer_node"])
    inner_state = _observed_state(observed_values, node_states, inner)
    outer_state = _observed_state(observed_values, node_states, outer)
    if inner_state == "unknown" or outer_state == "unknown":
        return
    reason = str(rule.get("reason", "nested_window_observation_implied_by_partner"))
    if inner_state == "yes" and outer_state == "yes":
        suppressed[outer] = reason + ":outer_yes_implied_by_inner_yes"
    elif inner_state == "no" and outer_state == "no":
        suppressed[inner] = reason + ":inner_no_implied_by_outer_no"
    elif inner_state == "yes" and outer_state == "no":
        raise EvidenceConflictError(
            f"Contradictory nested observations for the same event: {inner}=yes but {outer}=no "
            f"(rule {rule.get('rule_id', '')!r}). The narrower window lies inside the wider one, "
            "so a value inside the narrower window cannot fall outside the wider window. "
            "Correct the input or enter the doubtful field as unknown."
        )


def _virtual_observed_evidence_nodes(
    design: dict[str, Any], observed_values: dict[str, Any], node_states: dict[str, list[str]]
) -> list[CpdEvidenceItem]:
    """No-op compatibility shim.

    v0.2.225 removed runtime virtual evidence creation. Context-dependent
    symptom strength must be represented inside CPD graph structure and
    probability rows, not by inference-time evidence rewriting.
    """

    return []

def _consumed_evidence(
    design: dict[str, Any],
    observed_values: dict[str, Any],
    node_states: dict[str, list[str]],
    disabled_rule_ids: frozenset[str] = frozenset(),
) -> tuple[dict[str, str], list[CpdEvidenceItem]]:
    observed_node_ids = set(design.get("observed_evidence_nodes") or node_states.keys())
    suppressed_nodes = _suppressed_observed_evidence_nodes(
        design, observed_values, node_states, disabled_rule_ids
    )
    evidence: dict[str, str] = {}
    trace: list[CpdEvidenceItem] = []
    for node in sorted(observed_node_ids):
        if node not in node_states:
            trace.append(
                CpdEvidenceItem(
                    node=node,
                    observed_state="unknown",
                    status="ignored",
                    reason="observed_evidence_node_not_in_graph",
                )
            )
            continue
        raw_value = observed_values.get(node, "unknown")
        state = _normalize_state(raw_value)
        if state == "unknown":
            continue
        if node in suppressed_nodes:
            trace.append(
                CpdEvidenceItem(
                    node=node,
                    observed_state=state,
                    status="ignored",
                    reason=suppressed_nodes[node][0],
                    rule_id=suppressed_nodes[node][1],
                )
            )
            continue
        if state not in node_states[node]:
            trace.append(
                CpdEvidenceItem(
                    node=node,
                    observed_state=state,
                    status="ignored",
                    reason="observed_state_not_in_node_states",
                )
            )
            continue
        evidence[node] = state
        trace.append(
            CpdEvidenceItem(
                node=node,
                observed_state=state,
                status="consumed",
                reason="matched_cpd_graph_evidence_node",
            )
        )
    for virtual_item in _virtual_observed_evidence_nodes(design, observed_values, node_states):
        if virtual_item.node in evidence:
            continue
        evidence[virtual_item.node] = virtual_item.observed_state
        trace.append(virtual_item)
    return evidence, trace


def _state_distribution_from_disease_priors(
    design: dict[str, Any], base_probabilities: dict[str, float], priors: dict[str, float]
) -> dict[str, float]:
    policy = design.get("root_prior_from_disease_priors") or {}
    root_node = str(policy.get("root_node", ""))
    if not root_node:
        return dict(base_probabilities)

    state_to_disease = {
        str(state): str(disease) for state, disease in (policy.get("state_to_disease_prior") or {}).items()
    }
    fixed_state_priors = {
        str(state): float(value) for state, value in (policy.get("fixed_state_prior") or {}).items()
    }
    remainder_state = policy.get("remainder_state")
    minimum_remainder = float(policy.get("minimum_remainder_probability", 1e-6))

    probabilities = dict(base_probabilities)
    for state, disease in state_to_disease.items():
        if disease in priors:
            probabilities[state] = _clamp_probability(float(priors[disease]))
    for state, value in fixed_state_priors.items():
        probabilities[state] = _clamp_probability(value)
    if remainder_state:
        used = sum(prob for state, prob in probabilities.items() if state != remainder_state)
        probabilities[str(remainder_state)] = max(minimum_remainder, 1.0 - used)
    total = sum(probabilities.values())
    if total <= 0:
        raise CpdInferenceError(f"Root prior policy for {root_node!r} produced zero total probability")
    return {state: float(prob) / total for state, prob in probabilities.items()}


def _direct_root_state_distribution(
    base_probabilities: dict[str, float], root_state_prior: dict[str, float]
) -> dict[str, float]:
    """Validate and normalize a direct root-state prior override."""
    base_states = {str(state) for state in base_probabilities}
    supplied_states = {str(state) for state in root_state_prior}
    if supplied_states != base_states:
        missing = sorted(base_states - supplied_states)
        extra = sorted(supplied_states - base_states)
        raise CpdInferenceError(
            f"Direct root-state prior must specify exactly the root states; missing={missing}; extra={extra}"
        )
    probabilities = {str(state): float(value) for state, value in root_state_prior.items()}
    if not all(math.isfinite(value) for value in probabilities.values()):
        raise CpdInferenceError("Direct root-state prior probabilities must be finite numbers")
    if any(value < 0.0 or value > 1.0 for value in probabilities.values()):
        raise CpdInferenceError("Direct root-state prior probabilities must lie in [0, 1]")
    total = sum(probabilities.values())
    if total <= 0.0:
        raise CpdInferenceError("Direct root-state prior has zero total probability")
    if abs(total - 1.0) > 1e-9:
        raise CpdInferenceError(f"Direct root-state prior must sum to 1; got {total:.12g}")
    return {state: value / total for state, value in probabilities.items()}


def _root_node_from_design(design: dict[str, Any]) -> str:
    profile_spec = design.get("prior_profile_spec") or {}
    if profile_spec.get("root_node"):
        return str(profile_spec["root_node"])
    legacy = design.get("root_prior_from_disease_priors") or {}
    if legacy.get("root_node"):
        return str(legacy["root_node"])
    projections = design.get("posterior_projections", [])
    if projections and projections[0].get("source_node"):
        return str(projections[0]["source_node"])
    return ""


def _cpds_with_runtime_prior_overrides(
    design: dict[str, Any],
    priors: dict[str, float] | None,
    root_state_prior: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    cpds = [dict(cpd) for cpd in design.get("graph", {}).get("cpds", [])]
    if priors is not None and root_state_prior is not None:
        raise CpdInferenceError(
            "Specify either legacy disease-target priors or a direct root_state_prior, not both"
        )
    # ``is not None`` rather than truthiness: an empty prior is an invalid
    # prior, not a request to fall back to the bundled root distribution.
    if root_state_prior is not None:
        root_node = _root_node_from_design(design)
        if not root_node:
            raise CpdInferenceError("Design does not declare a root node for direct prior override")
        for index, cpd in enumerate(cpds):
            if _cpd_node_id(cpd) != root_node:
                continue
            if _cpd_parent_ids(cpd):
                raise CpdInferenceError("Direct prior override can only target a root CPD")
            rows = _probability_rows(cpd)
            if len(rows) != 1:
                raise CpdInferenceError("Direct prior override expected a single root CPD row")
            new_probs = _direct_root_state_distribution(rows[0]["probabilities"], root_state_prior)
            new_cpd = dict(cpd)
            new_cpd["probability_rows"] = [{"when": {}, "probabilities": new_probs}]
            if "probabilities" in new_cpd:
                del new_cpd["probabilities"]
            cpds[index] = new_cpd
            return cpds
        raise CpdInferenceError(f"Could not find declared root node {root_node!r} in graph CPDs")
    if priors is None:
        return cpds
    policy = design.get("root_prior_from_disease_priors") or {}
    root_node = str(policy.get("root_node", ""))
    if not root_node:
        raise CpdInferenceError(
            f"Legacy disease-target priors are not supported by {design.get('family', 'this model')!r}: "
            "it has no root_prior_from_disease_priors mapping. Use prior_profile or root_state_prior."
        )
    try:
        legacy_values = [float(value) for value in priors.values()]
    except (TypeError, ValueError):
        raise CpdInferenceError("Legacy disease-target priors must be numbers") from None
    if not priors or not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in legacy_values):
        raise CpdInferenceError("Legacy disease-target priors must be a non-empty set of finite values in [0, 1]")
    for index, cpd in enumerate(cpds):
        if _cpd_node_id(cpd) != root_node:
            continue
        if _cpd_parent_ids(cpd):
            raise CpdInferenceError("root_prior_from_disease_priors can only override a root CPD")
        rows = _probability_rows(cpd)
        if len(rows) != 1:
            raise CpdInferenceError("root_prior_from_disease_priors expected a single root CPD row")
        new_probs = _state_distribution_from_disease_priors(design, rows[0]["probabilities"], priors)
        new_cpd = dict(cpd)
        new_cpd["probability_rows"] = [{"when": {}, "probabilities": new_probs}]
        if "probabilities" in new_cpd:
            del new_cpd["probabilities"]
        cpds[index] = new_cpd
        break
    return cpds




@dataclass(slots=True)
class _Factor:
    variables: tuple[str, ...]
    table: dict[tuple[str, ...], float]


def _factor_from_cpd(cpd: dict[str, Any]) -> _Factor:
    parents = _cpd_parent_ids(cpd)
    child = _cpd_node_id(cpd)
    variables = tuple(parents + [child])
    table: dict[tuple[str, ...], float] = {}
    for row in _probability_rows(cpd):
        when = {str(k): str(v) for k, v in (row.get("when") or {}).items()}
        parent_values = tuple(when[parent] for parent in parents)
        for child_state, probability in row["probabilities"].items():
            table[parent_values + (str(child_state),)] = float(probability)
    return _Factor(variables=variables, table=table)


def _restrict_factor(factor: _Factor, evidence: dict[str, str]) -> _Factor:
    evidence_vars = [var for var in factor.variables if var in evidence]
    if not evidence_vars:
        return factor
    keep_vars = tuple(var for var in factor.variables if var not in evidence)
    keep_indexes = [factor.variables.index(var) for var in keep_vars]
    evidence_indexes = {factor.variables.index(var): evidence[var] for var in evidence_vars}
    out: dict[tuple[str, ...], float] = {}
    for assignment, value in factor.table.items():
        if any(assignment[index] != state for index, state in evidence_indexes.items()):
            continue
        key = tuple(assignment[index] for index in keep_indexes)
        out[key] = out.get(key, 0.0) + value
    return _Factor(variables=keep_vars, table=out)


def _multiply_two_factors(left: _Factor, right: _Factor) -> _Factor:
    if not left.variables:
        scalar = next(iter(left.table.values()), 0.0)
        return _Factor(variables=right.variables, table={k: scalar * v for k, v in right.table.items()})
    if not right.variables:
        scalar = next(iter(right.table.values()), 0.0)
        return _Factor(variables=left.variables, table={k: scalar * v for k, v in left.table.items()})
    variables = tuple(dict.fromkeys(left.variables + right.variables))
    left_index = [variables.index(var) for var in left.variables]
    right_index = [variables.index(var) for var in right.variables]
    shared = set(left.variables) & set(right.variables)
    left_shared = [left.variables.index(var) for var in shared]
    right_shared = [right.variables.index(var) for var in shared]
    out: dict[tuple[str, ...], float] = {}
    # Index right assignments by shared state tuple to avoid a full cross product when possible.
    right_by_shared: dict[tuple[str, ...], list[tuple[tuple[str, ...], float]]] = {}
    for r_assign, r_value in right.table.items():
        key = tuple(r_assign[index] for index in right_shared)
        right_by_shared.setdefault(key, []).append((r_assign, r_value))
    for l_assign, l_value in left.table.items():
        shared_key = tuple(l_assign[index] for index in left_shared)
        for r_assign, r_value in right_by_shared.get(shared_key, []):
            merged = [None] * len(variables)
            for pos, value in zip(left_index, l_assign):
                merged[pos] = value
            for pos, value in zip(right_index, r_assign):
                merged[pos] = value
            key = tuple(str(value) for value in merged)
            out[key] = out.get(key, 0.0) + l_value * r_value
    return _Factor(variables=variables, table=out)


def _multiply_factors(factors: list[_Factor]) -> _Factor:
    if not factors:
        return _Factor(variables=(), table={(): 1.0})
    # Multiplying small factors first helps keep intermediate tables smaller.
    factors = sorted(factors, key=lambda factor: (len(factor.variables), len(factor.table)))
    result = factors[0]
    for factor in factors[1:]:
        result = _multiply_two_factors(result, factor)
    return result


def _sum_out_factor(factor: _Factor, variable: str) -> _Factor:
    if variable not in factor.variables:
        return factor
    index = factor.variables.index(variable)
    variables = tuple(var for var in factor.variables if var != variable)
    out: dict[tuple[str, ...], float] = {}
    for assignment, value in factor.table.items():
        key = tuple(state for i, state in enumerate(assignment) if i != index)
        out[key] = out.get(key, 0.0) + value
    return _Factor(variables=variables, table=out)


def _variable_elimination_marginals(
    *,
    node_states: dict[str, list[str]],
    cpds: list[dict[str, Any]],
    query_nodes: set[str],
    evidence: dict[str, str] | None = None,
) -> tuple[float, dict[str, dict[str, float]]]:
    """Compute exact marginals with generic factor variable elimination."""

    evidence = evidence or {}
    query_nodes = set(query_nodes)
    factors = [_restrict_factor(_factor_from_cpd(cpd), evidence) for cpd in cpds]
    factors = [factor for factor in factors if factor.table]
    if not factors:
        return 0.0, {node: {state: 0.0 for state in node_states[node]} for node in query_nodes}

    elimination_vars = [
        node for node in node_states
        if node not in query_nodes and node not in evidence
    ]
    while elimination_vars:
        # Min-factor heuristic: eliminate the variable whose current factor union is smallest.
        def cost(var: str) -> tuple[int, int]:
            involved = [factor for factor in factors if var in factor.variables]
            union: set[str] = set()
            table_size = 1
            for factor in involved:
                union.update(factor.variables)
            for node in union:
                if node != var:
                    table_size *= len(node_states[node])
            return (table_size, len(union))

        var = min(elimination_vars, key=cost)
        elimination_vars.remove(var)
        involved = [factor for factor in factors if var in factor.variables]
        if not involved:
            continue
        remaining = [factor for factor in factors if var not in factor.variables]
        product_factor = _multiply_factors(involved)
        remaining.append(_sum_out_factor(product_factor, var))
        factors = remaining

    joint = _multiply_factors(factors)
    total = sum(joint.table.values())
    marginals = {node: {state: 0.0 for state in node_states[node]} for node in query_nodes}
    for assignment, value in joint.table.items():
        assignment_by_var = dict(zip(joint.variables, assignment))
        for node in query_nodes:
            if node in evidence:
                marginals[node][evidence[node]] += value
            elif node in assignment_by_var:
                marginals[node][assignment_by_var[node]] += value
    return total, marginals

def _ancestor_node_set(target_nodes: set[str], cpds: list[dict[str, Any]]) -> set[str]:
    parents_by_child = {_cpd_node_id(cpd): set(_cpd_parent_ids(cpd)) for cpd in cpds}
    keep = set(target_nodes)
    stack = list(target_nodes)
    while stack:
        node = stack.pop()
        for parent in parents_by_child.get(node, set()):
            if parent not in keep:
                keep.add(parent)
                stack.append(parent)
    return keep


def _enumeration_node_set(
    design: dict[str, Any], cpds: list[dict[str, Any]], evidence: dict[str, str]
) -> set[str]:
    """Return the minimal ancestral subgraph needed for this query.

    Family CPD designs can contain many unobserved raw-observation leaves.  Exact
    enumeration should only visit posterior projection sources and ancestors of
    actually observed evidence.  Unobserved leaf children integrate to one and do
    not alter projected disease marginals, so pruning them keeps the generic
    engine usable for larger family graphs without introducing
    family-specific inference code.
    """

    projection_sources = {
        str(projection.get("source_node", ""))
        for projection in design.get("posterior_projections", [])
        if projection.get("source_node")
    }
    required = set(evidence) | projection_sources
    return _ancestor_node_set(required, cpds)

def infer_cpd_native_family(
    design: dict[str, Any],
    observed_values: dict[str, Any],
    *,
    priors: dict[str, float] | None = None,
    root_state_prior: dict[str, float] | None = None,
    prior_provenance: dict[str, Any] | None = None,
    max_assignments: int = 2_000_000,
    validate_design: bool = True,
    disabled_policy_rules: Iterable[str] = (),
) -> CpdFamilyResult:
    """Run exact enumeration for one family-scoped CPD-native design.

    This deliberately does not depend on disease-specific labels or rules
    family.  A family-specific JSON design declares nodes, CPDs, evidence nodes,
    and posterior projections.

    Exact inference conditions on the *retained* evidence, i.e. the
    observations left after the family's evidence-suppression rules have been
    applied.  ``disabled_policy_rules`` switches off named modeling-policy
    rules (see :func:`disableable_policy_rule_ids`) so that the same
    observations can be conditioned on in full.
    """

    disabled_rule_ids = _check_disabled_policy_rules(design, disabled_policy_rules)
    validate_case_values(design, observed_values)

    if validate_design:
        validate_cpd_native_design(design)
    full_node_states = _node_state_map(design)
    runtime_cpds = _cpds_with_runtime_prior_overrides(
        design, priors, root_state_prior=root_state_prior
    )
    design_for_runtime = dict(design)
    design_for_runtime["graph"] = dict(design.get("graph", {}))
    design_for_runtime["graph"]["cpds"] = runtime_cpds
    # Re-validate after runtime priors alter a root row when requested.
    if validate_design:
        validate_cpd_native_design(design_for_runtime)

    evidence, trace = _consumed_evidence(design, observed_values, full_node_states, disabled_rule_ids)
    active_nodes = _enumeration_node_set(design, runtime_cpds, evidence)
    node_states = {node: full_node_states[node] for node in active_nodes}
    cpds = [cpd for cpd in runtime_cpds if _cpd_node_id(cpd) in active_nodes]

    node_order = _topological_order(node_states, cpds)
    n_assignments = 1
    for node in node_order:
        n_assignments *= len(node_states[node])
    use_variable_elimination = n_assignments > max_assignments

    compiled_tables = _compiled_cpd_tables(cpds)
    query_nodes = {
        str(projection["source_node"])
        for projection in design.get("posterior_projections", [])
    }

    prior_key = _prior_cache_key(design, cpds) + repr(tuple(sorted(active_nodes)))
    cached_prior = _PRIOR_MARGINAL_CACHE.get(prior_key)
    if cached_prior is None:
        if use_variable_elimination:
            prior_total, prior_marginals = _variable_elimination_marginals(
                node_states=node_states,
                cpds=cpds,
                query_nodes=query_nodes,
                evidence={},
            )
        else:
            prior_total, prior_marginals = _enumerate_marginals(
                node_order=node_order,
                node_states=node_states,
                compiled_tables=compiled_tables,
                evidence={},
            )
        if prior_total <= 0:
            raise CpdInferenceError(
                f"CPD-native design {design.get('cpd_design_id', design.get('design_id'))!r} "
                "has zero total prior probability"
            )
        for node in prior_marginals:
            for state in prior_marginals[node]:
                prior_marginals[node][state] /= prior_total
        _PRIOR_MARGINAL_CACHE[prior_key] = (prior_total, prior_marginals)
    else:
        prior_total, prior_marginals = cached_prior

    if not evidence:
        evidence_prob = 1.0
        posterior_marginals = {
            node: dict(state_probs) for node, state_probs in prior_marginals.items()
        }
    else:
        if use_variable_elimination:
            evidence_prob, posterior_marginals = _variable_elimination_marginals(
                node_states=node_states,
                cpds=cpds,
                query_nodes=query_nodes,
                evidence=evidence,
            )
        else:
            evidence_prob, posterior_marginals = _enumerate_marginals(
                node_order=node_order,
                node_states=node_states,
                compiled_tables=compiled_tables,
                evidence=evidence,
            )
        if evidence_prob <= 0:
            raise CpdInferenceError(
                "Observed evidence has zero probability under CPD-native design "
                f"{design.get('cpd_design_id', design.get('design_id'))!r}"
            )
        for node in posterior_marginals:
            for state in posterior_marginals[node]:
                posterior_marginals[node][state] /= evidence_prob

    target_posteriors: dict[str, CpdTargetPosterior] = {}
    for projection in design.get("posterior_projections", []):
        target = str(projection["target_node"])
        source_node = str(projection["source_node"])
        state_weights = projection.get("state_weights", [])
        prior_value = 0.0
        posterior_value = 0.0
        source_marginals: dict[str, float] = {}
        for item in state_weights:
            state = str(item["state"])
            weight = float(item.get("weight", 1.0))
            source_prior = prior_marginals[source_node][state]
            source_posterior = posterior_marginals[source_node][state]
            prior_value += weight * source_prior
            posterior_value += weight * source_posterior
            source_marginals[state] = source_posterior
        target_posteriors[target] = CpdTargetPosterior(
            target_node=target,
            prior=min(max(prior_value, 0.0), 1.0),
            posterior=min(max(posterior_value, 0.0), 1.0),
            source_marginals=source_marginals,
            evidence_trace=list(trace),
            cpd_design_id=str(design.get("cpd_design_id", design.get("design_id", ""))),
            family=str(design.get("family", "")),
        )

    root_node = _root_node_from_design(design)
    profile_spec = design.get("prior_profile_spec") or {}
    reference_state = str(profile_spec.get("reference_state", "none"))
    state_bayes_factors: dict[str, float] = {}
    bayes_factor_unavailable: dict[str, str] = {}
    if root_node in prior_marginals and root_node in posterior_marginals:
        prior_root = prior_marginals[root_node]
        posterior_root = posterior_marginals[root_node]
        if reference_state in prior_root and reference_state in posterior_root:
            ref_prior = float(prior_root[reference_state])
            ref_post = float(posterior_root[reference_state])
            for state in prior_root:
                if state == reference_state:
                    continue
                state_prior = float(prior_root[state])
                state_post = float(posterior_root[state])
                if state_prior > 0.0 and ref_prior > 0.0 and ref_post > 0.0:
                    prior_odds = state_prior / ref_prior
                    posterior_odds = state_post / ref_post
                    state_bayes_factors[state] = posterior_odds / prior_odds
                elif state_prior <= 0.0:
                    bayes_factor_unavailable[state] = "state has zero prior probability (prior odds are 0)"
                elif ref_prior <= 0.0:
                    bayes_factor_unavailable[state] = f"reference state {reference_state!r} has zero prior probability"
                else:
                    bayes_factor_unavailable[state] = f"reference state {reference_state!r} has zero posterior probability"

    return CpdFamilyResult(
        design_id=str(design.get("cpd_design_id", design.get("design_id", ""))),
        family=str(design.get("family", "")),
        target_posteriors=target_posteriors,
        evidence_trace=trace,
        graph_prior_marginals=prior_marginals,
        graph_posterior_marginals=posterior_marginals,
        normalizing_constant=evidence_prob,
        root_node=root_node,
        reference_state=reference_state,
        state_bayes_factors_vs_reference=state_bayes_factors,
        prior_provenance=dict(prior_provenance or {}),
        disabled_policy_rules=sorted(disabled_rule_ids),
        bayes_factor_unavailable=bayes_factor_unavailable,
    )


def infer_active_cpd_native_families(
    bundle: Any,
    observed_values: dict[str, Any],
    *,
    priors: dict[str, float] | None = None,
) -> dict[str, CpdFamilyResult]:
    """Run all manifest-declared active CPD-native family designs."""

    results: dict[str, CpdFamilyResult] = {}
    for design in load_active_cpd_native_designs(bundle):
        result = infer_cpd_native_family(
            design, observed_values, priors=priors, validate_design=False
        )
        results[result.family or result.design_id] = result
    return results


def active_cpd_native_target_nodes(bundle: Any) -> set[str]:
    """Return target posterior nodes owned by active CPD-native family designs."""

    targets: set[str] = set()
    for design in load_active_cpd_native_designs(bundle):
        for projection in design.get("posterior_projections", []):
            targets.add(str(projection["target_node"]))
    return targets
