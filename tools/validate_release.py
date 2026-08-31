#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
for path in ROOT.rglob("*"):
    if not path.is_file():
        continue
    assert path.suffix.lower() not in {".docx", ".pdf", ".tif", ".tiff", ".pptx"}, f"Unexpected non-software artifact: {path}"

knowledge = ROOT / "knowledge" / "bundles" / "vestibular" / "clinical_v0_3"
families = sorted(p.parent.name for p in (knowledge / "families").glob("*/family_manifest.json"))
assert families == ["bppv", "md_hydrops"], families

profile = json.loads((knowledge / "config" / "prior_profiles" / "illustrative_reference_v1.json").read_text())
assert profile.get("clinical_calibration") is False
print("Release validation passed: software-only, BPPV/MD focused, non-clinical reference prior explicit.")
