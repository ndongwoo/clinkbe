from __future__ import annotations

import json
from pathlib import Path

from clinkbe.clinical_v0_3_runtime import run_v03_inference

ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE = ROOT / "knowledge" / "bundles" / "vestibular" / "clinical_v0_3"
PROFILE = ROOT / "examples" / "custom_prior_example.json"
CASES = ROOT / "examples" / "example_cases.json"


def main() -> None:
    case = json.loads(CASES.read_text(encoding="utf-8"))[0]
    case_id = case.pop("case_id")
    result = run_v03_inference(case, prior_profile=PROFILE, knowledge_root=KNOWLEDGE)
    print(case_id)
    print("prior provenance:", result.prior_provenance)
    print("root posterior:", result.graph_posterior_marginals[result.root_node])
    print("Bayes factors vs none:", result.state_bayes_factors_vs_reference)


if __name__ == "__main__":
    main()
