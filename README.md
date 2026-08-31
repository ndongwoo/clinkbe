# ClinKBE v0.3.0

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

A prior profile must provide a complete probability distribution over the mutually exclusive root states and sum to 1.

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

## Scope and clinical use

The numerical CPDs and bundled reference prior have not been calibrated from patient-level data. This release is intended for research, software inspection, and knowledge-engineering experiments, not for diagnosis, treatment, triage, or patient management.

## Archive

GitHub repository:
https://github.com/ndongwoo/clinkbe

Version 0.3.0 release:
https://github.com/ndongwoo/clinkbe/releases/tag/v0.3.0

Archived software release:
https://doi.org/10.5281/zenodo.22194098

## License

Apache License 2.0.
