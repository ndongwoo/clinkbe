from __future__ import annotations

import json
from pathlib import Path

import pytest

from clinkbe.clinical_v0_3_runtime import run_v03_inference
from clinkbe.prior_profiles import load_prior_profile, prior_with_family_prevalence

ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE = ROOT / "knowledge" / "bundles" / "vestibular" / "clinical_v0_3"
CASES = {c["case_id"]: c for c in json.loads((ROOT / "examples" / "example_cases.json").read_text())}
REFERENCE = KNOWLEDGE / "config" / "prior_profiles" / "illustrative_reference_v1.json"
CUSTOM = ROOT / "examples" / "custom_prior_example.json"


def case(case_id: str) -> dict:
    c = dict(CASES[case_id])
    c.pop("case_id")
    return c


def test_only_two_active_families():
    families = sorted(p.parent.name for p in (KNOWLEDGE / "families").glob("*/family_manifest.json"))
    assert families == ["bppv", "md_hydrops"]


def test_reference_prior_is_explicitly_nonclinical():
    profile = load_prior_profile(REFERENCE)
    assert profile["clinical_calibration"] is False


def test_runtime_requires_an_explicit_prior_choice():
    with pytest.raises(ValueError, match="No prior specified"):
        run_v03_inference(case("BPPV_PC_TYPICAL"), knowledge_root=KNOWLEDGE)


def test_bppv_and_md_examples_run():
    bppv = run_v03_inference(case("BPPV_PC_TYPICAL"), use_illustrative_reference=True, knowledge_root=KNOWLEDGE)
    md = run_v03_inference(case("MD_DEFINITE"), use_illustrative_reference=True, knowledge_root=KNOWLEDGE)
    assert bppv.graph_posterior_marginals[bppv.root_node]["pc_bppv"] > 0.5
    assert md.graph_posterior_marginals[md.root_node]["definite_meniere_disease"] > 0.5


def test_custom_prior_profile_runs():
    result = run_v03_inference(case("BPPV_PC_TYPICAL"), prior_profile=CUSTOM, knowledge_root=KNOWLEDGE)
    assert result.prior_provenance["profile_id"] == "custom_example_v1"


def test_unknown_equals_omission():
    base = case("BPPV_PC_TYPICAL")
    omitted = dict(base)
    omitted.pop("positional_nystagmus_latency_present")
    explicit = dict(omitted)
    explicit["positional_nystagmus_latency_present"] = "unknown"
    a = run_v03_inference(omitted, use_illustrative_reference=True, knowledge_root=KNOWLEDGE)
    b = run_v03_inference(explicit, use_illustrative_reference=True, knowledge_root=KNOWLEDGE)
    assert a.graph_posterior_marginals[a.root_node] == pytest.approx(b.graph_posterior_marginals[b.root_node])


def test_bayes_factor_is_prior_invariant():
    profile = load_prior_profile(REFERENCE)
    c = case("BPPV_PC_TYPICAL")
    values = []
    for q in (0.03, 0.10, 0.30, 0.50):
        prior = prior_with_family_prevalence(profile, "bppv", q)
        result = run_v03_inference(c, root_state_prior=prior, knowledge_root=KNOWLEDGE)
        values.append(result.state_bayes_factors_vs_reference["pc_bppv"])
    assert max(values) - min(values) < 1e-10
