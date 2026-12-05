"""Task 3: the largest N that the full Shor algorithm factors on this computer.

For n = 4, 5, ... the balanced semiprime N of n bits (variant.SEMIPRIMES) is
factored by the randomized algorithm (postprocess.shor) in a fresh Python
process, so the peak memory of one run is not mixed with the others. Modes:

  standard            3n qubits, dense permutation-matrix multipliers;
  semiclassical       n + 1 qubits, dense permutation-matrix multipliers;
  semiclassical-mcx   n + 1 qubits, multipliers as synthesised MCX networks.

The same seed gives the same sequence of bases a in every mode. A mode stops
after the first run longer than --soft-limit seconds, when a run is killed at
--hard-limit seconds, or when the estimated memory exceeds 60 % of the RAM.

Run from lab1/:  python code/task3_scaling.py --mode standard --label m1pro
Output: results/task3_<mode>_<label>.csv, results/task3_machine_<label>.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy
import psutil
import qiskit
import qiskit_aer

CODE = Path(__file__).resolve().parent
RESULTS = CODE.parent / "results"
MODES = {  # mode -> (circuit kind, oracle form, shots per attempt)
    "standard": ("standard", "matrix", 64),
    "semiclassical": ("semiclassical", "matrix", 16),
    "semiclassical-mcx": ("semiclassical", "mcx", 16),
}
FIELDS = [
    "n", "N", "mode", "qubits", "gates", "attempts", "bases", "factors",
    "t_build_s", "t_sim_s", "t_attempt_s", "t_total_s", "t_process_s",
    "rss_peak_mb", "statevector_mb", "oracle_matrix_mb", "status",
]


def peak_rss_bytes() -> int:
    """Peak resident memory of this process (ru_maxrss: bytes on macOS, KiB on Linux)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def estimates(n: int, mode: str) -> tuple[int, float, float]:
    kind, oracle, _ = MODES[mode]
    qubits = 3 * n if kind == "standard" else n + 1
    sv_mb = 16 * 2**qubits / 2**20
    mat_mb = 2 * n * 16 * 4 ** (n + 1) / 2**20 if oracle == "matrix" else 0.0
    return qubits, sv_mb, mat_mb


def worker(n: int, N: int, mode: str, seed: int, max_attempts: int) -> dict:
    """One full factorisation; executed in a child process."""
    sys.path.insert(0, str(CODE))
    from postprocess import BUILDERS, shor  # noqa: E402  (imported in the child only)

    kind, oracle, shots = MODES[mode]
    t0 = time.perf_counter()
    factors, attempts = shor(N, kind, shots=shots, max_attempts=max_attempts, oracle=oracle, seed=seed)
    t_total = time.perf_counter() - t0
    # gate count: a dense multiplier is one gate, an MCX network is unpacked into its MCX gates
    gates = BUILDERS[kind](N, attempts[0].a, oracle=oracle).decompose(gates_to_decompose=["modmul"]).size()
    qubits, sv_mb, mat_mb = estimates(n, mode)
    return {
        "n": n,
        "N": N,
        "mode": mode,
        "qubits": qubits,
        "gates": gates,
        "attempts": len(attempts),
        "bases": " ".join(f"{x.a}:{x.r}:{x.reason.replace(' ', '_')}" for x in attempts),
        "factors": f"{factors[0]}x{factors[1]}" if factors else "",
        "t_build_s": round(sum(x.t_build for x in attempts) / len(attempts), 4),
        "t_sim_s": round(sum(x.t_sim for x in attempts) / len(attempts), 4),
        "t_attempt_s": round(sum(x.t_build + x.t_sim for x in attempts) / len(attempts), 4),
        "t_total_s": round(t_total, 4),
        "rss_peak_mb": round(peak_rss_bytes() / 2**20, 2),
        "statevector_mb": round(sv_mb, 4),
        "oracle_matrix_mb": round(mat_mb, 2),
    }


def machine_info(args) -> dict:
    return {
        "date": datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        if sys.platform == "darwin" else platform.processor(),
        "cores_physical": psutil.cpu_count(logical=False),
        "cores_logical": psutil.cpu_count(),
        "ram_total_gb": round(psutil.virtual_memory().total / 2**30, 2),
        "python": platform.python_version(),
        "qiskit": qiskit.__version__,
        "qiskit_aer": qiskit_aer.__version__,
        "numpy": numpy.__version__,
        "soft_limit_s": args.soft_limit,
        "hard_limit_s": args.hard_limit,
        "max_attempts": args.max_attempts,
        "seed": args.seed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=list(MODES), default="standard")
    ap.add_argument("--label", default="local", help="suffix of the output files")
    ap.add_argument("--n-start", type=int, default=4)
    ap.add_argument("--n-stop", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-attempts", type=int, default=10)
    ap.add_argument("--soft-limit", type=float, default=600.0, help="stop after a run longer than this [s]")
    ap.add_argument("--hard-limit", type=float, default=900.0, help="kill a run after this [s]")
    ap.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()

    sys.path.insert(0, str(CODE))
    from variant import SEMIPRIMES  # noqa: E402

    if args.worker is not None:  # child process
        print(json.dumps(worker(args.worker, SEMIPRIMES[args.worker], args.mode, args.seed, args.max_attempts)))
        return

    RESULTS.mkdir(parents=True, exist_ok=True)
    info = machine_info(args)
    (RESULTS / f"task3_machine_{args.label}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("machine:", json.dumps(info))
    out = RESULTS / f"task3_{args.mode}_{args.label}.csv"
    ram_mb = psutil.virtual_memory().total / 2**20
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        for n in range(args.n_start, args.n_stop + 1):
            N = SEMIPRIMES[n]
            qubits, sv_mb, mat_mb = estimates(n, args.mode)
            base = {"n": n, "N": N, "mode": args.mode, "qubits": qubits,
                    "statevector_mb": round(sv_mb, 4), "oracle_matrix_mb": round(mat_mb, 2)}
            if sv_mb + 2 * mat_mb > 0.6 * ram_mb:  # the matrices exist twice (Qiskit and Aer)
                wr.writerow({**base, "status": "memory"})
                print(f"n={n}: estimated memory {sv_mb + 2 * mat_mb:.0f} MB exceeds 60% of RAM, stop")
                break
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(n), "--mode", args.mode,
                   "--seed", str(args.seed), "--max-attempts", str(args.max_attempts)]
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=args.hard_limit,
                                      cwd=CODE, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            except subprocess.TimeoutExpired:
                wr.writerow({**base, "status": "timeout", "t_process_s": args.hard_limit})
                fh.flush()
                print(f"n={n}: killed after {args.hard_limit:.0f} s")
                break
            wall = time.perf_counter() - t0
            if proc.returncode != 0:
                wr.writerow({**base, "status": "error", "t_process_s": round(wall, 2)})
                fh.flush()
                print(f"n={n}: worker failed:\n{proc.stderr[-2000:]}")
                break
            row = json.loads(proc.stdout.strip().splitlines()[-1])
            row.update(status="ok" if row["factors"] else "not_factored", t_process_s=round(wall, 2))
            wr.writerow(row)
            fh.flush()
            print(f"n={n:2d} N={N:6d} q={qubits:2d} gates={row['gates']:8d} attempts={row['attempts']} "
                  f"attempt={row['t_attempt_s']:9.3f}s total={row['t_total_s']:9.3f}s peak={row['rss_peak_mb']:8.1f}MB "
                  f"{row['factors'] or 'FAILED'}", flush=True)
            if row["t_total_s"] > args.soft_limit:
                print(f"soft limit {args.soft_limit:.0f} s exceeded at n={n}, stop")
                break
    print("saved:", out)


if __name__ == "__main__":
    main()
