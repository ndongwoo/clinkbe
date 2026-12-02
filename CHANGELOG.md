# Changelog

## 0.3.4 — 2026-12-02

Prior-path validation. No knowledge, CPD, or runtime model changes; BPPV and MD remain `clinical_version` 0.3.3, and all published results are unchanged.

- **An empty direct prior is rejected.** `root_state_prior={}` previously fell back to the bundled root distribution while the result still reported `direct_root_state_prior` as its prior source. It now raises an error naming the required root states.
- **Unsupported legacy priors are rejected.** Neither bundled model defines a `root_prior_from_disease_priors` mapping, so the legacy `priors=` argument was ignored silently (including empty and NaN values). It now raises an error directing the caller to `prior_profile` or `root_state_prior`. Where such a mapping exists, legacy priors must be a non-empty set of finite values in [0, 1].
- Supplying both `priors` and `root_state_prior` is rejected even when one of them is empty.
- Added regression tests to `tests/test_input_validation.py`.

## 0.3.3 — 2026-12-02

Input-validation and evidence-rule cleanup. The four published synthetic examples and their Bayes factors are unchanged.

- **Invalid input is rejected, not dropped.** These now raise `CaseInputError`, so a result can never silently omit something the user entered:
  - unknown or misspelled observation names, including internal aggregate/pattern nodes and another family's observations in a single-family call (the error names the owning family);
  - values that are not a state of the node (`1`, `"true"`, `"y"`, `"positive"`, lists).

  Unknown spellings are now matched case-insensitively (`N/A`, `Not_Tested`) and are treated as omitted.
- **Ambiguous family detection is rejected.** `run_v03_inference` without `family` on a case with observations from several families previously used only the first family. It now raises an error pointing to `run_v03_inference_all_families`.
- **Prior validation.**
  - NaN, infinite and non-numeric probabilities are rejected; a NaN probability previously passed validation and produced NaN posteriors.
  - A prior profile's `root_node` and `reference_state` must match the model.
- **Bayes factors that cannot be computed are reported.** States whose Bayes factor cannot be computed from prior and posterior odds (for example, a zero prior gives 0/0) are listed in `CpdFamilyResult.bayes_factor_unavailable` with the reason, instead of being omitted silently.
- `disabled_policy_rules` must be a list; a bare string raises `TypeError`.
- **Inactive evidence rules removed.** Seven MD and two BPPV aggregate-suppression rules referred to internal aggregate/pattern nodes. Those nodes are not accepted inputs, so the rules could not affect any result. The rules are removed, and the build now rejects any evidence rule that references a node other than an accepted raw observation. Related findings remain modeled through shared latent parents. BPPV and MD source specifications are now `clinical_version` 0.3.3.
- Added `tests/test_input_validation.py`.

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
