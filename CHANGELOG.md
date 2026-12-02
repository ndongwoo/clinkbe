# Changelog

## 0.3.2 — 2026-12-02

- `extract_v03_family_inference()` now exports each evidence-trace item's `rule_id` and the run's `disabled_policy_rules`, so a saved dictionary result records which evidence rules were applied. Inference results are unchanged.
- README: the archive section lists each release and its Zenodo record, and the evidence-rules section states that disabling the negative-test policy keeps structural correlation rules.
- No knowledge, CPD, or runtime model changes; MD remains `clinical_version` 0.3.1.

## 0.3.1 — 2026-12-02

Revisions in response to peer review. The four published synthetic examples and their Bayes factors are unchanged.

- **Nested MD attack-duration windows.** The `hx_attack_duration_20min_to_12h` / `hx_attack_duration_20min_to_24h` pair is now handled by a `nested_window_observation_pair` rule. Both fields describe the same, typical attack. Which field is kept now depends on the observed values:
  - inner yes + outer yes keeps inner;
  - inner no + outer no keeps outer, so the wider-window negative is no longer discarded;
  - inner no + outer yes keeps both;
  - inner yes + outer no raises `EvidenceConflictError`.
  Equivalent descriptions of the same attack now give identical posteriors. Before this change, `outer=no` alone gave a probable/early MD posterior of 0.040529, and adding the redundant `inner=no` changed it to 0.094829; both now give 0.040529.
- **Negative optional MD tests are an explicit modeling policy.** The rule that excludes negative VEMP, electrocochleography, delayed-gadolinium hydrops MRI and caloric-vHIT dissociation results before inference now has the ID `md_exclude_negative_optional_tests`, has `policy_class: modeling_policy`, and states its rationale. Exact inference and Bayes factors apply to the evidence retained after this exclusion.
  - The new `disabled_policy_rules` argument of `run_v03_inference` and `run_v03_inference_all_families` switches the policy off, so negative results are conditioned on through the unchanged CPDs. Example: VEMP=no gives definite MD 0.100000 under the released policy and 0.027803 with the policy disabled.
  - Structural correlation rules cannot be disabled.
- Every MD evidence rule now has a `rule_id`, and `evidence_trace` items report the `rule_id` that excluded each observation.
- `CpdFamilyResult.disabled_policy_rules` records any policy rules switched off for a run.
- Added `tests/test_evidence_policies.py` with regression checks for both rules and pins for the four published examples.
- Packaging: the build now requires `setuptools>=77`, which supports the SPDX `license = "Apache-2.0"` declaration, so `pip install -e '.[dev]'` works with older system setuptools.
- MD source specifications are now `clinical_version` 0.3.1. BPPV is unchanged.

## 0.3.0 — 2026-08-27

- Focused public software release with BPPV and Ménière disease Knowledge Objects.
- Family-scoped multi-state CPD-native Bayesian inference.
- Explicit external root-state priors; no implicit clinical default prior.
- Root-state Bayes factors versus the family `none` state.
- Neutral handling of omitted and explicit `unknown` observations.
- Editable JSON prior profiles and CPDs with focused synthetic examples and tests.
