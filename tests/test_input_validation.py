"""Input, prior and rule-contract checks added in v0.3.3.

A Knowledge Object must never return a posterior that silently omits something
the user entered, and must never compute with an invalid prior.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from clinkbe.clinical_v0_3_runtime import (
    load_v03_runtime,
    run_v03_inference,
    run_v03_inference_all_families,
)
from clinkbe.cpd_inference import CaseInputError
from clinkbe.prior_profiles import PriorProfileError, family_root_state_prior, load_prior_profile

ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE = ROOT / "knowledge" / "bundles" / "vestibular" / "clinical_v0_3"
REFERENCE = load_prior_profile(KNOWLEDGE / "config" / "prior_profiles" / "illustrative_reference_v1.json")


def run(case, **kwargs):
    return run_v03_inference(case, use_illustrative_reference=True, knowledge_root=KNOWLEDGE, **kwargs)


def root(result):
    return result.graph_posterior_marginals[result.root_node]


# --- observation names ------------------------------------------------------


def test_misspelled_observation_name_is_rejected():
    with pytest.raises(CaseInputError, match="hx_positional_trigger_typo"):
        run({"family": "bppv", "hx_positional_trigger_typo": "yes"})


def test_internal_aggregate_node_is_rejected_as_input():
    with pytest.raises(CaseInputError, match="md_episodic_vertigo_core"):
        run({"family": "md_hydrops", "md_episodic_vertigo_core": "yes"})


def test_other_family_observation_is_named_in_the_error():
    with pytest.raises(CaseInputError, match=r"vemp_abnormality \(belongs to md_hydrops\)"):
        run({"family": "bppv", "hx_positional_trigger": "yes", "vemp_abnormality": "yes"})


def test_mixed_family_case_without_family_is_rejected():
    with pytest.raises(CaseInputError, match="several families"):
        run({"hx_positional_trigger": "yes", "vemp_abnormality": "yes"})


def test_mixed_family_case_runs_with_all_families_function():
    results = run_v03_inference_all_families(
        {"hx_positional_trigger": "yes", "vemp_abnormality": "yes"},
        use_illustrative_reference=True,
        knowledge_root=KNOWLEDGE,
    )
    assert set(results) == {"bppv", "md_hydrops"}


def test_all_families_rejects_unknown_name():
    with pytest.raises(CaseInputError, match="not_a_node"):
        run_v03_inference_all_families(
            {"hx_positional_trigger": "yes", "not_a_node": "yes"},
            use_illustrative_reference=True,
            knowledge_root=KNOWLEDGE,
        )


def test_metadata_keys_are_accepted():
    result = run({"case_id": "X1", "family": "bppv", "hx_positional_trigger": "yes"})
    assert [item.node for item in result.evidence_trace] == ["hx_positional_trigger"]


def test_family_inferred_from_single_family_case():
    assert run({"vemp_abnormality": "yes"}).family == "md_hydrops"


# --- observation values -----------------------------------------------------


@pytest.mark.parametrize("value", ["1", "true", "y", "positive", "maybe", 1, 0, 1.0, ["yes"]])
def test_invalid_values_are_rejected(value):
    with pytest.raises(CaseInputError, match="hx_positional_trigger"):
        run({"family": "bppv", "hx_positional_trigger": value})


@pytest.mark.parametrize("value", ["yes", "Yes", " YES ", True])
def test_accepted_yes_spellings(value):
    assert root(run({"family": "bppv", "hx_positional_trigger": value})) == pytest.approx(
        root(run({"family": "bppv", "hx_positional_trigger": "yes"}))
    )


@pytest.mark.parametrize("value", [None, "", "unknown", "Unknown", "N/A", "n/a", "NA", "not_tested", " Not_Tested "])
def test_unknown_spellings_equal_omission(value):
    assert root(run({"family": "bppv", "hx_positional_trigger": value})) == pytest.approx(
        root(run({"family": "bppv"}))
    )


# --- priors -----------------------------------------------------------------


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "abc"])
def test_non_finite_or_non_numeric_prior_is_rejected(bad):
    profile = copy.deepcopy(REFERENCE)
    states = profile["families"]["bppv"]["state_probabilities"]
    states["pc_bppv"] = bad
    with pytest.raises(PriorProfileError):
        run_v03_inference({"family": "bppv", "hx_positional_trigger": "yes"}, prior_profile=profile, knowledge_root=KNOWLEDGE)


def test_direct_root_prior_rejects_nan():
    prior = family_root_state_prior(REFERENCE, "bppv")
    prior["pc_bppv"] = float("nan")
    with pytest.raises(ValueError):
        run_v03_inference({"family": "bppv", "hx_positional_trigger": "yes"}, root_state_prior=prior, knowledge_root=KNOWLEDGE)


def test_profile_root_node_must_match_model():
    profile = copy.deepcopy(REFERENCE)
    profile["families"]["bppv"]["root_node"] = "wrong_node"
    with pytest.raises(PriorProfileError, match="root_node"):
        run_v03_inference({"family": "bppv", "hx_positional_trigger": "yes"}, prior_profile=profile, knowledge_root=KNOWLEDGE)


def test_zero_prior_state_reports_why_bayes_factor_is_missing():
    prior = family_root_state_prior(REFERENCE, "bppv")
    prior["none"] += prior["pc_bppv"]
    prior["pc_bppv"] = 0.0
    result = run_v03_inference({"family": "bppv", "hx_positional_trigger": "yes"}, root_state_prior=prior, knowledge_root=KNOWLEDGE)
    assert "pc_bppv" not in result.state_bayes_factors_vs_reference
    assert "zero prior" in result.bayes_factor_unavailable["pc_bppv"]
    assert set(result.state_bayes_factors_vs_reference) | set(result.bayes_factor_unavailable) == {
        s for s in prior if s != "none"
    }


def test_disabled_policy_rules_must_be_a_list():
    with pytest.raises(TypeError, match="list of rule IDs"):
        run({"family": "md_hydrops", "vemp_abnormality": "no"}, disabled_policy_rules="md_exclude_negative_optional_tests")


# --- rule contract ----------------------------------------------------------


@pytest.mark.parametrize("family", ["bppv", "md_hydrops"])
def test_every_evidence_rule_targets_accepted_observations(family):
    design = load_v03_runtime(family, KNOWLEDGE)
    accepted = set(design["observed_evidence_nodes"])
    for rule in design["evidence_suppression_rules"]:
        referenced = [rule[k] for k in ("node", "aggregate_node", "inner_node", "outer_node") if rule.get(k)]
        for k in ("nodes", "specific_nodes", "cluster_nodes"):
            referenced += rule.get(k, []) or []
        assert referenced and set(referenced) <= accepted, rule.get("rule_id")


# --- prior paths that must not fall back to the bundled prior (v0.3.4) -------


def test_empty_direct_root_prior_is_rejected():
    with pytest.raises(ValueError, match="exactly the root states"):
        run_v03_inference({"family": "bppv", "hx_positional_trigger": "yes"}, root_state_prior={}, knowledge_root=KNOWLEDGE)


@pytest.mark.parametrize("legacy", [{"dx_pc_bppv": 0.99}, {"dx_pc_bppv": float("nan")}, {}])
@pytest.mark.parametrize("family, node", [("bppv", "hx_positional_trigger"), ("md_hydrops", "vemp_abnormality")])
def test_unsupported_legacy_priors_are_rejected(legacy, family, node):
    with pytest.raises(ValueError, match="not supported"):
        run_v03_inference({"family": family, node: "yes"}, priors=legacy, knowledge_root=KNOWLEDGE)


def test_unsupported_legacy_priors_are_rejected_for_all_families():
    with pytest.raises(ValueError, match="not supported"):
        run_v03_inference_all_families({"hx_positional_trigger": "yes"}, priors={"dx_pc_bppv": 0.99}, knowledge_root=KNOWLEDGE)
