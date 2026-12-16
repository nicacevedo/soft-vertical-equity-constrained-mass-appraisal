"""Compare against the actual tagged source, without switching branches."""
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soft_constrained_models.diagnostics import DeltaNL, identifier_fold_assignment


def main():
    source = subprocess.check_output([
        "git", "-C", str(ROOT), "show",
        "submission-candidate-20260910:utils/delta_nl.py",
    ], text=True)
    original = {}
    exec(compile(source, "tagged/utils/delta_nl.py", "exec"), original)
    rng = np.random.default_rng(2026)
    ids = np.array([f"sale-{i:05}" for i in range(1000)])
    y = rng.normal(12, .6, len(ids))
    p = np.exp(y)
    np.testing.assert_array_equal(identifier_fold_assignment(ids), original["identifier_fold_assignment"](ids))
    for residual in (rng.normal(0, .1, len(ids)), .1*(y-12), .1*(y-12)**2 + rng.normal(0,.02,len(ids))):
        v = np.exp(y + residual)
        expected = original["estimate_delta_nl"](np.log(p), np.log(v), ids)["Delta_NL"]
        np.testing.assert_allclose(DeltaNL(p, ids)(v), expected, atol=1e-10, rtol=1e-9)
    print("Tagged DeltaNL parity passed on three controlled samples.")


if __name__ == "__main__":
    main()
