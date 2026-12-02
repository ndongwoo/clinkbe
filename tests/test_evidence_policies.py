"""Regression checks for the MD evidence rules revised in v0.3.1.

These cover the two points raised in peer review of the LHS submission:

1. Nested attack-duration windows (20 min-12 h inside 20 min-24 h) must give the
   same result however the same attack is described, and contradictory
   descriptions of the same attack must be rejected.
2. Excluding selected negative optional MD tests is a named, switchable
   modeling policy, not a property of the CPDs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from clinkbe.clinical_v0_3_runtime import (
    extract_v03_family_inference,
    load_v03_runtime,
    run_v03_inference,
    run_v03_inference_all_families,
)
from clinkbe.cpd_inference import EvidenceConflictError, disableable_policy_rule_ids

ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE = ROOT / "knowledge" / "bundles" / "vestibular" / "clinical_v0_3"
CASES = {c["case_id"]: c for c in json.loads((ROOT / "examples" / "example_cases.json").read_text())}

INNER = "hx_attack_duration_20min_to_12h"
OUTER = "hx_attack_duration_20min_to_24h"
NEGATIVE_POLICY_RULE = "md_exclude_negative_optional_tests"
OPTIONAL_MD_TESTS = {
    "vemp_abnormality",
    "ecochg_abnormality",
    "delayed_gad_mri_eh_ple",
    "vhit_caloric_dissociation_md_like",
}


def md(observations: dict, **kwargs):
    return run_v03_inference(
        {"family": "md_hydrops", **observations},
        use_illustrative_reference=True,
        knowledge_root=KNOWLEDGE,
        **kwargs,
    )


def root_posterior(result) -> dict[str, float]:
    return result.graph_posterior_marginals[result.root_node]


def trace(result) -> dict[str, tuple[str, str]]:
    return {item.node: (item.status, item.rule_id) for item in result.evidence_trace}


# ---------------------------------------------------------------------------
# 1. Nested duration windows
# ---------------------------------------------------------------------------


def test_redundant_negative_duration_does_not_change_posterior():
    """outer=no implies inner=no; adding inner=no must not change the result."""

    outer_only = md({OUTER: "no"})
    both = md({OUTER: "no", INNER: "no"})
    assert root_posterior(both) == pytest.approx(root_posterior(outer_only), abs=1e-12)
    # Value reported by Reviewer 1 for outer=no alone.
    assert root_posterior(both)["early_probable_meniere_spectrum"] == pytest.approx(0.040529, abs=5e-7)
    assert trace(both)[INNER] == ("ignored", "md_nested_attack_duration_windows")
    assert trace(both)[OUTER][0] == "consumed"


def test_redundant_positive_duration_does_not_change_posterior():
    """inner=yes implies outer=yes; adding outer=yes must not change the result."""

    inner_only = md({INNER: "yes"})
    both = md({INNER: "yes", OUTER: "yes"})
    assert root_posterior(both) == pytest.approx(root_posterior(inner_only), abs=1e-12)
    assert trace(both)[OUTER] == ("ignored", "md_nested_attack_duration_windows")


def test_attack_between_12_and_24_hours_uses_both_windows():
    """inner=no with outer=yes is informative in both fields and keeps both."""

    result = md({INNER: "no", OUTER: "yes"})
    assert trace(result)[INNER][0] == "consumed"
    assert trace(result)[OUTER][0] == "consumed"


@pytest.mark.parametrize("order", [(INNER, OUTER), (OUTER, INNER)])
def test_contradictory_duration_windows_are_rejected(order):
    observations = {INNER: "yes", OUTER: "no"}
    with pytest.raises(EvidenceConflictError, match="Contradictory nested observations"):
        md({key: observations[key] for key in order})


def test_unknown_partner_leaves_single_duration_unchanged():
    assert root_posterior(md({INNER: "no", OUTER: "unknown"})) == pytest.approx(root_posterior(md({INNER: "no"})))
    assert root_posterior(md({OUTER: "no", INNER: "unknown"})) == pytest.approx(root_posterior(md({OUTER: "no"})))


# ---------------------------------------------------------------------------
# 2. Negative optional MD tests: explicit modeling policy
# ---------------------------------------------------------------------------


def test_only_the_negative_test_policy_is_disableable():
    design = load_v03_runtime("md_hydrops", KNOWLEDGE)
    assert disableable_policy_rule_ids(design) == [NEGATIVE_POLICY_RULE]
    rule = next(r for r in design["evidence_suppression_rules"] if r.get("rule_id") == NEGATIVE_POLICY_RULE)
    assert set(rule["nodes"]) == OPTIONAL_MD_TESTS
    assert rule["states"] == ["no"]
    assert rule["policy_class"] == "modeling_policy"


@pytest.mark.parametrize("node", sorted(OPTIONAL_MD_TESTS))
def test_released_policy_excludes_negative_optional_test(node):
    result = md({node: "no"})
    assert trace(result)[node] == ("ignored", NEGATIVE_POLICY_RULE)
    # Nothing is retained, so the posterior equals the illustrative prior.
    assert root_posterior(result)["definite_meniere_disease"] == pytest.approx(0.10, abs=1e-12)
    assert result.disabled_policy_rules == []


@pytest.mark.parametrize("node", sorted(OPTIONAL_MD_TESTS))
def test_negative_optional_test_is_not_neutral_under_the_cpds(node):
    """Disabling the policy conditions on the negative result and lowers definite MD."""

    full = md({node: "no"}, disabled_policy_rules=[NEGATIVE_POLICY_RULE])
    assert trace(full)[node][0] == "consumed"
    assert root_posterior(full)["definite_meniere_disease"] < 0.10
    assert full.disabled_policy_rules == [NEGATIVE_POLICY_RULE]


def test_vemp_before_after_values():
    """Before/after example reported by Reviewer 1 (model outputs, not test performance)."""

    released = md({"vemp_abnormality": "no"})
    full = md({"vemp_abnormality": "no"}, disabled_policy_rules=[NEGATIVE_POLICY_RULE])
    assert root_posterior(released)["definite_meniere_disease"] == pytest.approx(0.100000, abs=5e-7)
    assert root_posterior(full)["definite_meniere_disease"] == pytest.approx(0.027803, abs=5e-7)


def test_positive_optional_test_is_unaffected_by_the_policy_switch():
    released = md({"vemp_abnormality": "yes"})
    full = md({"vemp_abnormality": "yes"}, disabled_policy_rules=[NEGATIVE_POLICY_RULE])
    assert root_posterior(released) == pytest.approx(root_posterior(full), abs=1e-12)


def test_structural_rules_cannot_be_disabled():
    with pytest.raises(ValueError, match="only modeling-policy rules can be disabled"):
        md({OUTER: "no"}, disabled_policy_rules=["md_nested_attack_duration_windows"])


def test_unknown_policy_rule_is_rejected_for_all_families():
    with pytest.raises(ValueError, match="Unknown or non-disableable"):
        run_v03_inference_all_families(
            {"hx_positional_trigger": "yes"},
            use_illustrative_reference=True,
            knowledge_root=KNOWLEDGE,
            disabled_policy_rules=["no_such_rule"],
        )


def test_md_rule_disabled_for_bppv_only_case_is_accepted():
    results = run_v03_inference_all_families(
        {"hx_positional_trigger": "yes"},
        use_illustrative_reference=True,
        knowledge_root=KNOWLEDGE,
        disabled_policy_rules=[NEGATIVE_POLICY_RULE],
    )
    assert set(results) == {"bppv"}


def test_exported_result_keeps_rule_ids_and_disabled_policies():
    """The dict export must carry enough to tell which evidence rules were applied."""

    released = extract_v03_family_inference({"md_hydrops": md({"vemp_abnormality": "no", OUTER: "no", INNER: "no"})})
    family = released["md_hydrops"]
    exported = {item["node"]: item for item in family["evidence_trace"]}
    assert exported["vemp_abnormality"]["rule_id"] == NEGATIVE_POLICY_RULE
    assert exported[INNER]["rule_id"] == "md_nested_attack_duration_windows"
    assert exported[OUTER]["rule_id"] == ""
    assert family["disabled_policy_rules"] == []

    full = extract_v03_family_inference(
        {"md_hydrops": md({"vemp_abnormality": "no"}, disabled_policy_rules=[NEGATIVE_POLICY_RULE])}
    )
    assert full["md_hydrops"]["disabled_policy_rules"] == [NEGATIVE_POLICY_RULE]
    assert full["md_hydrops"]["evidence_trace"][0]["status"] == "consumed"


# ---------------------------------------------------------------------------
# 3. Published examples are unchanged by the v0.3.1 rule revision
# ---------------------------------------------------------------------------

PUBLISHED = {
    "BPPV_PC_TYPICAL": ("pc_bppv", 0.715184, 61.740981),
    "BPPV_SUBJECTIVE": ("subjective_possible_bppv", 0.474588, 30.747205),
    "MD_DEFINITE": ("definite_meniere_disease", 0.748556, 204.026641),
    "MD_EARLY_PROBABLE": ("early_probable_meniere_spectrum", 0.565466, 18.405101),
}


@pytest.mark.parametrize("case_id", sorted(PUBLISHED))
def test_published_examples_are_unchanged(case_id):
    state, posterior, bayes_factor = PUBLISHED[case_id]
    case = {k: v for k, v in CASES[case_id].items() if k != "case_id"}
    result = run_v03_inference(case, use_illustrative_reference=True, knowledge_root=KNOWLEDGE)
    assert root_posterior(result)[state] == pytest.approx(posterior, abs=5e-7)
    assert result.state_bayes_factors_vs_reference[state] == pytest.approx(bayes_factor, rel=1e-7)
