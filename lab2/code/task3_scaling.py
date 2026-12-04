"""Task 3: time and peak memory of the full Grover search vs n (M = 1,
predicate f1^(n), in-place oracle, n + 1 qubits, Aer statevector simulator).

Every n runs in a fresh Python process, so the peak memory of one run is not
mixed with the previous ones. The loop stops after the first run longer than
--soft-limit seconds, or when a run is killed at --hard-limit seconds.

Run from the project root:
    python code/task3_scaling.py --label my_pc
Output: results/task3_scaling_<label>.csv, results/task3_machine_<label>.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy
import psutil
import qiskit
import qiskit_aer
from grover import grover_circuit, optimal_iterations
from oracles import build_oracle
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2
from variant import f1_general

CODE = Path(__file__).resolve().parent
RESULTS = CODE.parent / "results"
FIELDS = [
    "n",
    "N",
    "qubits",
    "iterations",
    "gates",
    "shots",
    "t_build_s",
    "t_transpile_s",
    "t_sim_s",
    "t_search_s",
    "t_process_s",
    "rss_base_mb",
    "rss_peak_mb",
    "statevector_mb",
    "p_success",
    "status",
]


def peak_rss_bytes() -> int:
    """Peak resident memory of this process.

    Windows: peak working set (psutil); Linux: VmHWM from /proc/self/status;
    otherwise the current RSS. There are no OS checks, so static analysers
    treat every line as reachable on every platform.
    """
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", 0)  # present on Windows only
    if peak:
        return int(peak)
    try:
        with Path("/proc/self/status").open(encoding="ascii") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):  # peak RSS in kB
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return int(info.rss)


def worker(n: int, shots: int, seed: int) -> dict:
    """One full search; executed in a child process."""

    rss_base = psutil.Process().memory_info().rss
    t0 = time.perf_counter()
    pred = f1_general(n)
    oracle = build_oracle(pred, "inplace")
    R = optimal_iterations(2**n, 1)
    qc = grover_circuit(oracle, R)
    t_build = time.perf_counter() - t0

    t0 = time.perf_counter()
    tqc = transpile(qc, AerSimulator(method="statevector"), optimization_level=0)
    t_transpile = time.perf_counter() - t0

    sampler = SamplerV2(
        seed=seed, options={"backend_options": {"method": "statevector"}}
    )
    t0 = time.perf_counter()
    result = sampler.run([tqc], shots=shots).result()
    t_sim = time.perf_counter() - t0

    counts = result[0].data.c.get_counts()
    hits = sum(
        c for key, c in counts.items() if pred.value_str(key[::-1])
    )  # classical check
    return {
        "n": n,
        "N": 2**n,
        "qubits": qc.num_qubits,
        "iterations": R,
        "gates": int(sum(tqc.count_ops().values())),
        "shots": shots,
        "t_build_s": round(t_build, 4),
        "t_transpile_s": round(t_transpile, 4),
        "t_sim_s": round(t_sim, 4),
        "t_search_s": round(t_build + t_transpile + t_sim, 4),
        "rss_base_mb": round(rss_base / 2**20, 2),
        "rss_peak_mb": round(peak_rss_bytes() / 2**20, 2),
        "statevector_mb": round(16 * 2**qc.num_qubits / 2**20, 4),
        "p_success": round(hits / shots, 6),
    }


def machine_info(args) -> dict:

    return {
        "date": datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cores_physical": psutil.cpu_count(logical=False),
        "cores_logical": psutil.cpu_count(),
        "ram_total_gb": round(psutil.virtual_memory().total / 2**30, 2),
        "python": platform.python_version(),
        "qiskit": qiskit.__version__,
        "qiskit_aer": qiskit_aer.__version__,
        "numpy": numpy.__version__,
        "aer_threads": "all available (Aer default)",
        "shots": args.shots,
        "soft_limit_s": args.soft_limit,
        "hard_limit_s": args.hard_limit,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--label", default="local", help="suffix of the output files")
    ap.add_argument("--n-start", type=int, default=3)
    ap.add_argument("--n-stop", type=int, default=40)
    ap.add_argument("--shots", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument(
        "--soft-limit",
        type=float,
        default=600.0,
        help="stop after a run longer than this [s]",
    )
    ap.add_argument(
        "--hard-limit", type=float, default=900.0, help="kill a run after this [s]"
    )
    ap.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker is not None:  # child process
        print(json.dumps(worker(args.worker, args.shots, args.seed)))
        return

    RESULTS.mkdir(parents=True, exist_ok=True)
    info = machine_info(args)
    (RESULTS / f"task3_machine_{args.label}.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )
    print("machine:", json.dumps(info))
    out = RESULTS / f"task3_scaling_{args.label}.csv"
    ram = psutil.virtual_memory().total
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        for n in range(args.n_start, args.n_stop + 1):
            if 16 * 2 ** (n + 1) > 0.7 * ram:  # statevector would not fit safely
                print(f"n={n}: statevector exceeds 70% of RAM, stop")
                break
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                str(n),
                "--shots",
                str(args.shots),
                "--seed",
                str(args.seed),
            ]
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    cmd,
                    check=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=args.hard_limit,
                    cwd=CODE,
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                )
            except subprocess.TimeoutExpired:
                wr.writerow(
                    {
                        "n": n,
                        "N": 2**n,
                        "status": "timeout",
                        "t_process_s": args.hard_limit,
                    }
                )
                fh.flush()
                print(f"n={n}: killed after {args.hard_limit:.0f} s")
                break
            wall = time.perf_counter() - t0
            if proc.returncode != 0:
                wr.writerow(
                    {
                        "n": n,
                        "N": 2**n,
                        "status": "error",
                        "t_process_s": round(wall, 2),
                    }
                )
                fh.flush()
                print(f"n={n}: worker failed:\n{proc.stderr[-2000:]}")
                break
            row = json.loads(proc.stdout.strip().splitlines()[-1])
            row.update(status="ok", t_process_s=round(wall, 2))
            wr.writerow(row)
            fh.flush()
            print(
                f"n={n:2d} qubits={row['qubits']:2d} R={row['iterations']:5d} sim={row['t_sim_s']:9.3f} s "
                f"search={row['t_search_s']:9.3f} s peak={row['rss_peak_mb']:9.1f} MB "
                f"P={row['p_success']:.4f}",
                flush=True,
            )
            if row["t_search_s"] > args.soft_limit:
                print(f"soft limit {args.soft_limit:.0f} s exceeded at n={n}, stop")
                break
    print("saved:", out)


if __name__ == "__main__":
    main()
