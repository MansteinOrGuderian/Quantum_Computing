"""Task 2b: MCZ decompositions in the diffusion operator, with and without
ancillas; resource table for n in {4, 6, 8, 10} and simulation time.

Run from the project root:  python code/task2b.py
"""

from __future__ import annotations

import csv
import statistics
import time

import matplotlib.pyplot as plt
import numpy as np
from grover import diffusion, grover_circuit, optimal_iterations
from matplotlib.ticker import FuncFormatter
from mcx_decompositions import METHODS, replace_mcx
from oracles import build_oracle
from plotstyle import MARKERS, SERIES, WIDTH, setup
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator, Statevector, random_statevector
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2
from simulation import FIGURES, RESULTS, ROOT, SEED, SHOTS, ensure_dirs
from variant import f1_general

BASIS = ["cx", "rz", "sx", "x"]
TABLE_N = (4, 6, 8, 10)
PLOT_N = range(3, 13)
REPEATS = 5


def native_mcx(k: int) -> QuantumCircuit:
    qc = QuantumCircuit(k + 1)
    qc.mcx(list(range(k)), k)
    return qc


def check_equivalence() -> list[dict]:
    """Exact operator check on the clean-ancilla subspace (k <= 5) and
    random-state checks for k = 6..9."""
    rows = []
    rng = np.random.default_rng(SEED)
    for k in range(3, 10):
        ref = native_mcx(k)
        for method in METHODS:
            rep = replace_mcx(ref, method)
            a = rep.num_qubits - (k + 1)
            if k <= 5:
                U = Operator(rep).data
                d = 2 ** (k + 1)
                leak = np.abs(U[d:, :d]).max() if U.shape[0] > d else 0.0
                err = max(np.abs(U[:d, :d] - Operator(ref).data).max(), leak)
                kind = "operator"
            else:
                err = 0.0
                for _ in range(3):
                    psi = random_statevector(
                        2 ** (k + 1), seed=int(rng.integers(1 << 30))
                    )
                    zero = Statevector.from_label("0" * a) if a else None
                    full = zero.tensor(psi) if a else psi  # ancillas on the top qubits
                    out = full.evolve(rep)
                    want = psi.evolve(ref)
                    want = zero.tensor(want) if a else want
                    err = max(err, 1 - abs(np.vdot(out.data, want.data)))
                kind = "random states"
            rows.append(
                {
                    "k": k,
                    "method": method,
                    "ancillas": a,
                    "check": kind,
                    "max_error": float(err),
                    "ok": bool(err < 1e-9),
                }
            )
    with open(
        RESULTS / "task2b_equivalence.csv", "w", newline="", encoding="utf-8"
    ) as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    return rows


def metrics(qc: QuantumCircuit) -> dict:
    t = transpile(qc, basis_gates=BASIS, optimization_level=1, seed_transpiler=SEED)
    return {
        "qubits": t.num_qubits,
        "cx": t.count_ops().get("cx", 0),
        "depth": t.depth(),
        "depth_2q": t.depth(lambda ins: ins.operation.num_qubits == 2),
    }


def diffusion_resources(ns) -> list[dict]:
    return [
        {"n": n, "method": method, **metrics(replace_mcx(diffusion(n), method))}
        for n in ns
        for method in METHODS
    ]


def simulation_time(n: int, method: str) -> dict:
    """Median wall time of the full search (f1^(n), R iterations), decomposed by method."""
    oracle = build_oracle(f1_general(n), "inplace")
    R = optimal_iterations(2**n, 1)
    qc = grover_circuit(oracle, R)
    if method != "native":
        qc = replace_mcx(qc, method)
    t0 = time.perf_counter()
    if method == "native":
        tqc = transpile(qc, AerSimulator(method="statevector"), optimization_level=0)
    else:
        tqc = transpile(
            qc, basis_gates=BASIS, optimization_level=1, seed_transpiler=SEED
        )
    t_tr = time.perf_counter() - t0
    sampler = SamplerV2(
        seed=SEED, options={"backend_options": {"method": "statevector"}}
    )
    sampler.run([tqc], shots=SHOTS).result()  # warm-up
    times = []
    x_star = f1_general(n).solutions()[0]
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        res = sampler.run([tqc], shots=SHOTS).result()
        times.append(time.perf_counter() - t0)
    counts = res[0].data.c.get_counts()
    p = counts.get(x_star[::-1], 0) / SHOTS
    return {
        "n": n,
        "method": method,
        "qubits_full": tqc.num_qubits,
        "cx_full": tqc.count_ops().get("cx", 0),
        "transpile_s": t_tr,
        "sim_median_s": statistics.median(times),
        "sim_min_s": min(times),
        "p_success": p,
    }


def write_table(res: list[dict], tim: list[dict]) -> None:
    """LaTeX rows for the report (booktabs)."""
    names = {
        "barenco": "Barenco (власна)",
        "vchain": "V-ланцюжок RCCX (власна)",
        "qiskit_noaux_v24": r"Qiskit \texttt{noaux\_v24}",
        "qiskit_n_clean_m15": r"Qiskit \texttt{n\_clean\_m15}",
    }
    t_by = {(t["n"], t["method"]): t for t in tim}
    lines = [
        r"% generated by code/task2b.py",
        r"\begin{tabular}{rlrrrrrr}",
        r"\toprule",
        r"$n$ & Реалізація MCZ & \multicolumn{2}{c}{Кубіти} & CX & Глибина & Глибина & Час, с \\",
        r" & & $D$ & пошук & ($D$) & ($D$) & CX ($D$) & (пошук) \\",
        r"\midrule",
    ]
    for i, n in enumerate(TABLE_N):
        if i:
            lines.append(r"\addlinespace")
        for j, method in enumerate(METHODS):
            r = next(x for x in res if x["n"] == n and x["method"] == method)
            t = t_by[(n, method)]
            sim = f"{t['sim_median_s']:.3f}".replace(".", "{,}")
            lines.append(
                f"{n if j == 0 else ''} & {names[method]} & {r['qubits']} & {t['qubits_full']} & "
                f"{r['cx']} & {r['depth']} & {r['depth_2q']} & {sim} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (ROOT / "LaTeX" / "tab_task2b.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def plot(rows: list[dict]) -> None:
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7))
    labels = {
        "barenco": "Barenco (власна)",
        "vchain": "V-ланцюжок RCCX (власна)",
        "qiskit_noaux_v24": "Qiskit noaux_v24",
        "qiskit_n_clean_m15": "Qiskit n_clean_m15",
    }
    for ax, key, title in zip(
        axes,
        ("cx", "depth_2q"),
        ("Кількість CX в операторі D", "Глибина за CX в операторі D"),
        strict=True,
    ):
        sizes = {
            "barenco": 4.5,
            "vchain": 7.5,
            "qiskit_noaux_v24": 4.5,
            "qiskit_n_clean_m15": 4.0,
        }
        for i, method in enumerate(METHODS):
            pts = [r for r in rows if r["method"] == method]
            ax.plot(
                [r["n"] for r in pts],
                [r[key] for r in pts],
                marker=MARKERS[i],
                color=SERIES[i],
                markersize=sizes[method],
                markeredgecolor="white",
                markeredgewidth=0.6,
                linewidth=1.4,
                label=labels[method],
                zorder=2 + i,
            )
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
        ax.set_xlabel("кількість кубітів n")
        ax.set_xticks(list(PLOT_N))
        ax.set_title(title, loc="left")
    axes[0].legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "task2b_resources.pdf")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    eq = check_equivalence()
    print(
        "equivalence:",
        "all ok" if all(r["ok"] for r in eq) else "FAILED",
        f"({len(eq)} checks, max error {max(r['max_error'] for r in eq):.2e})",
    )
    res = diffusion_resources(PLOT_N)
    with open(
        RESULTS / "task2b_resources.csv", "w", newline="", encoding="utf-8"
    ) as fh:
        wr = csv.DictWriter(fh, fieldnames=list(res[0]))
        wr.writeheader()
        wr.writerows(res)
    tim = []
    for n in TABLE_N:
        for method in [*METHODS, "native"]:
            t = simulation_time(n, method)
            tim.append(t)
            print(
                f"n={n:2d} {method:20s} qubits={t['qubits_full']:2d} cx={t['cx_full']:6d} "
                f"transpile={t['transpile_s']:.2f}s sim={t['sim_median_s']:.3f}s p={t['p_success']:.3f}"
            )
    with open(RESULTS / "task2b_simtime.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(tim[0]))
        wr.writeheader()
        for t in tim:
            wr.writerow(
                {k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in t.items()}
            )
    write_table(res, tim)
    plot(res)
    for r in res:
        if r["n"] in TABLE_N:
            print(
                f"D n={r['n']:2d} {r['method']:20s} q={r['qubits']:2d} cx={r['cx']:5d} "
                f"depth={r['depth']:5d} depth2q={r['depth_2q']:5d}"
            )


if __name__ == "__main__":
    main()
