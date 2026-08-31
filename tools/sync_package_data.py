#!/usr/bin/env python3
"""Copy the focused knowledge bundle into package data for wheel/sdist builds."""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "knowledge" / "bundles" / "vestibular" / "clinical_v0_3"
DST = ROOT / "src" / "clinkbe" / "data" / "bundles" / "vestibular" / "clinical_v0_3"

if DST.exists():
    shutil.rmtree(DST)
DST.parent.mkdir(parents=True, exist_ok=True)
shutil.copytree(SRC, DST)
print(f"Synced {SRC} -> {DST}")
