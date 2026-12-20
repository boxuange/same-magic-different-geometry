"""Rebuild the research attachment in a fresh directory from the frozen inputs.
Examples: python -B verify.py --exact     or     python -B verify.py --keep
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent

EXACT = [
    "charts/theorem.py", "charts/generic.py",
    "disconnected/check_geometry.py", "disconnected/exact_joint.py",
    "disconnected/matched.py", "directions/single_source.py", "directions/whole/check.py",
    "neighbourhood.py", "reference/exact.py", "reference/design.py",
    "charts/cross_inputs.py", "recovery/exact.py", "degenerate/exact.py",
    "recovery/design.py", "recovery/design_minimum.py", "recovery/split.py", "recovery/product.py", "finite/nonzero.py",
]
NUMERICAL = [
    "charts/dense/resources.py", "charts/dense/numerical_network.py", "charts/dense/site5.py",
    "charts/numerical/solve.py", "charts/numerical/trace_paths.py",
    "charts/numerical/entropy.py", "charts/compare.py",
    "directions/numerical/direct.py", "directions/numerical/axes.py", "directions/port_physical.py",
    "directions/numerical/polar.py", "directions/numerical/port.py", "directions/whole/numeric.py",
    "directions/compare.py", "test_neighbourhood.py",
    "reference/numerical/dense_ee.py", "reference/entropy/check.py", "reference/compare.py",
    "balance.py", "recovery/dense.py", "degenerate/numeric.py", "finite/stress.py", "finite/check.py", "finite/taylor.py",
    "recovery/design_dense.py", "recovery/design_intersections.py", "recovery/channel_dimension.py",
    "recovery/dense_split.py", "finite/bilateral.py",
]


def rebuild(dest, exact, verbose):
    # Only executable sources and the two generator arrays enter this tree.
    files = [ROOT/"charts"/"dense"/"inputs.zip"]
    for name in ("charts", "disconnected", "directions", "reference", "recovery", "degenerate", "finite"):
        files.extend((ROOT/name).rglob("*.py"))
    files += [ROOT/k for k in ("summary.py", "balance.py", "test_neighbourhood.py", "neighbourhood.py")]
    for path in files:
        target = dest/path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONOPTIMIZE", None)
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS"):
        env[key] = "2"
    jobs = EXACT + ([] if exact else NUMERICAL) + ["summary.py --exact" if exact else "summary.py"]
    for i, job in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}] {job}", flush=True)
        start = time.perf_counter()
        run = subprocess.run([sys.executable, "-B", *job.split()], cwd=dest, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf8",
                             errors="replace")
        if verbose or run.returncode:
            print(run.stdout, flush=True)
        if run.returncode:
            raise SystemExit(f"FAILED {job} (exit {run.returncode})")
        print(f"    OK  {time.perf_counter()-start:.1f} s", flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O or -OO.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact", action="store_true", help="Skip the dense floating experiments.")
    parser.add_argument("--keep", action="store_true", help="Also update detailed JSON and NPZ outputs.")
    parser.add_argument("--verbose", action="store_true", help="Print the output of each stage.")
    args = parser.parse_args()
    name = "report_exact.json" if args.exact else "report.json"
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="code-geometry-") as tmp:
        work = Path(tmp)
        rebuild(work, args.exact, args.verbose)
        result = json.loads((work/name).read_text(encoding="utf8"))
        if result["status"] != "PASS":
            raise RuntimeError("Cross-check failed")
        if args.keep:
            for path in sorted(work.rglob("*")):
                if path.suffix in {".json", ".npz"} and path.name != name:
                    target = ROOT/path.relative_to(work)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)
        shutil.copyfile(work/name, ROOT/name)
    print(f"PASS  {name}  {time.perf_counter()-start:.1f} s")


if __name__ == "__main__":
    main()

