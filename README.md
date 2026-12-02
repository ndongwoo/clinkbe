# ClinKBE v0.3.4

ClinKBE is a compact Python implementation of family-scoped generative Bayesian clinical Knowledge Objects. This software-only release contains two focused models:

- benign paroxysmal positional vertigo (BPPV), and
- Ménière disease (MD).

The two families are inferred independently. They are not a closed BPPV-versus-MD classifier.

## Install and verify

Python 3.10 or later is required.

```bash
python -m pip install -e '.[dev]'
pytest -q
python examples/run_examples.py
```

The examples use synthetic inputs only.

Installation builds with `setuptools>=77`, which pip normally fetches automatically. ClinKBE has no runtime dependencies, so on an offline machine with older build tools you can run it from source without installing:

```bash
PYTHONPATH=src pytest -q
PYTHONPATH=src python examples/run_examples.py
```

## Prior handling

Posterior inference has **no implicit clinical default prior**. A caller must either supply a prior profile/root-state prior or explicitly opt into the bundled non-clinical reference profile.

The bundled reference profile is:

`knowledge/bundles/vestibular/clinical_v0_3/config/prior_profiles/illustrative_reference_v1.json`

It is marked `clinical_calibration: false` and exists only for deterministic examples and software regression tests.

To experiment with a different prior, copy and edit:

`examples/custom_prior_example.json`

then run:

```bash
python examples/run_custom_prior.py
```

A prior profile must provide a complete probability distribution over the mutually exclusive root states and sum to 1. An empty `root_state_prior` is rejected rather than replaced by the bundled distribution. The bundled models do not support the legacy `priors=` argument, which raises an error.

## Bayes factors

Root-state Bayes factors versus the family `none` state are **derived outputs**, not editable parameters. They are computed from prior and posterior odds:

`BF(d:none) = [P(d|E)/P(none|E)] / [P(d)/P(none)]`

Changing only the prior changes the posterior but should not change the Bayes factor for fixed evidence and fixed CPDs. Changing the evidence or the CPDs can change the Bayes factor.

The values are available from:

```python
result.state_bayes_factors_vs_reference
```

## Editing model parameters

Editable source specifications are under:

- `knowledge/.../families/bppv/`
- `knowledge/.../families/md_hydrops/`

Numerical conditional probability distributions are stored in each family's `cpds.json`.
After editing source specifications, rebuild the executable family runtime and sync package data:

```bash
python tools/rebuild_families.py bppv
python tools/rebuild_families.py md_hydrops
python tools/sync_package_data.py
pytest -q
```

The `generated/` directory contains the executable CPD-native family artifacts used by the runtime.

## Case input

A case is a dictionary of raw observations, plus the optional metadata keys `case_id` and `family`. Each observation takes `yes`, `no` or an unknown value (`unknown`, `N/A`, `not_tested`, empty string or `None`). Values are case-insensitive, and Python `True`/`False` are accepted. Only the family's declared raw observations are accepted; internal aggregate or pattern nodes cannot be entered.

Invalid input raises `CaseInputError` instead of being dropped. This covers misspelled or unknown observation names, another family's observations in a single-family call, and values such as `1`, `"true"` or `"positive"`. A case with observations from several families and no `family` key must be run with `run_v03_inference_all_families()`. Prior profiles must contain finite probabilities and must declare the model's root node and reference state. Input validation checks observation names and value domains and enforces the MD nested-duration constraint; it does not enforce every cross-observation consistency constraint, for example among BPPV maneuver findings.

## Evidence rules

Exact inference conditions on the observations that remain after each family's evidence rules in `correlation_policy.json`. Each observation that a rule excludes appears in `result.evidence_trace` with status `ignored` and the excluding `rule_id`.

Related findings, such as several nystagmus features from one maneuver, are modeled through shared latent parents in the graph, so they need no input rule. Evidence rules apply only to accepted raw observations, and the build rejects a rule that references any other node.

- **Structural correlation rule:** the nested MD attack-duration windows describe the same, typical attack, so one answer can imply the other. The rule works as follows:
  - 20 min–12 h yes implies 20 min–24 h yes;
  - 20 min–24 h no implies 20 min–12 h no;
  - the contradictory pair (12 h yes, 24 h no) is rejected.

  This rule cannot be disabled.
- **Modeling-policy rules** are deliberate choices, not consequences of the CPDs. In the MD family, `md_exclude_negative_optional_tests` excludes negative results for `vemp_abnormality`, `ecochg_abnormality`, `delayed_gad_mri_eh_ple` and `vhit_caloric_dissociation_md_like`. These optional tests are not sensitive enough to rule out MD. Under the CPDs, however, a negative result is not neutral. To include these negative results in the retained evidence instead (the nested-duration rule still applies), pass:

```python
run_v03_inference(case, use_illustrative_reference=True,
                  disabled_policy_rules=["md_exclude_negative_optional_tests"])
```

## Scope and clinical use

The numerical CPDs and bundled reference prior have not been calibrated from patient-level data. This release is intended for research, software inspection, and knowledge-engineering experiments, not for diagnosis, treatment, triage, or patient management.

## Archive

GitHub repository:
https://github.com/ndongwoo/clinkbe

Releases:

- v0.3.4 (current): https://github.com/ndongwoo/clinkbe/releases/tag/v0.3.4
- v0.3.3: https://github.com/ndongwoo/clinkbe/releases/tag/v0.3.3
- v0.3.2: https://github.com/ndongwoo/clinkbe/releases/tag/v0.3.2
- v0.3.1 (revised MD evidence rules): https://github.com/ndongwoo/clinkbe/releases/tag/v0.3.1
- v0.3.0 (originally submitted version): https://github.com/ndongwoo/clinkbe/releases/tag/v0.3.0

Zenodo archive:

- v0.3.4 (current): https://doi.org/10.5281/zenodo.24742552
- v0.3.2: https://doi.org/10.5281/zenodo.24740313
- v0.3.0 (originally submitted version): https://doi.org/10.5281/zenodo.22194098
- All versions: https://doi.org/10.5281/zenodo.22194097

## License

Apache License 2.0.
