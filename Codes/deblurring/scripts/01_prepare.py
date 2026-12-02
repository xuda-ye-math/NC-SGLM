#!/usr/bin/env python3
"""Rebuild and verify the frozen target without overwriting it."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblurring.target import rebuild


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optionally save the rebuilt model here")
    args = parser.parse_args()
    model, report = rebuild()
    frozen_path = ROOT / "outputs" / "prepared" / "model.npz"
    with np.load(frozen_path, allow_pickle=False) as frozen:
        if set(model) != set(frozen.files):
            raise ValueError("Rebuilt and frozen model fields differ")
        errors = {
            key: (
                float(np.max(np.abs(model[key].astype(float) - frozen[key].astype(float))))
                if model[key].size else 0.0
            )
            for key in model
        }
    maximum = max(errors.values())
    if maximum >= 1e-10:
        raise ValueError(f"Frozen model mismatch: maximum array error {maximum}")
    report.update(passed=True, maximum_array_error=maximum)
    if args.output:
        output = args.output.resolve()
        if output == frozen_path.resolve():
            raise ValueError("Choose a new output path; the frozen model is immutable")
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, **model)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
