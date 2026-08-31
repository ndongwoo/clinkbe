from __future__ import annotations

import json
from pathlib import Path

from clinkbe.clinical_v0_3_runtime import run_v03_inference

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "examples" / "example_cases.json"
KNOWLEDGE = ROOT / "knowledge" / "bundles" / "vestibular" / "clinical_v0_3"


def main() -> None:
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    for raw_case in cases:
        case = dict(raw_case)
        case_id = case.pop("case_id")
        result = run_v03_inference(
            case,
            use_illustrative_reference=True,
            knowledge_root=KNOWLEDGE,
        )
        root_post = result.graph_posterior_marginals[result.root_node]
        print(case_id)
        print("  prior_profile:", result.prior_provenance.get("profile_id"))
        print("  root_posterior:")
        for state, value in sorted(root_post.items(), key=lambda kv: kv[1], reverse=True):
            print(f"    {state}: {value:.6f}")
        print("  bayes_factor_vs_none:")
        for state, value in sorted(result.state_bayes_factors_vs_reference.items()):
            print(f"    {state}: {value:.6f}")


if __name__ == "__main__":
    main()
