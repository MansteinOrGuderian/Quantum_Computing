"""Task 1: Grover iteration generator, four intermediate states (n = 3, M = 1),
reversible oracle for f1 of variant 3 (n = 4) and P_succ(k) for k = 0..5.

Run from the project root:  python code/task1.py
"""

from __future__ import annotations

import csv
import re

import matplotlib.pyplot as plt
import numpy as np
from grover import (
    diffusion,
    direct_oracle,
    grover_circuit,
    grover_iteration,
    optimal_iterations,
    prepare,
    success_probability,
    theta,
    x_label,
)
from oracles import build_oracle, verify_oracle
from plotstyle import BLUE, INK2, MUTED, ORANGE, WIDTH, comma, num, setup
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from simulation import (
    FIGURES,
    RESULTS,
    SEED,
    SHOTS,
    ensure_dirs,
    sample_counts,
    x_probabilities,
)
from variant import F1

W_DEMO = "110"  # target of the n = 3 demonstration, order x1 x2 x3
K_MAX = 5


def work_amplitudes(sv: Statevector, n: int) -> np.ndarray:
    """|Psi> = |psi> (x) |->  =>  psi = <-|_out Psi; returned in x1..xn order."""
    data = np.asarray(sv.data).reshape(2, 2**n)  # out is the top qubit
    psi = (data[0] - data[1]) / np.sqrt(2)
    rest = np.linalg.norm(data[0] + data[1]) / np.sqrt(2)  # weight of |+> part
    assert rest < 1e-12, "state is not of the form |psi>|->"
    out = np.zeros(2**n)
    for idx in range(2**n):
        out[int(x_label(idx, n), 2)] = psi[idx].real
    return out


def drawing_copy(G: QuantumCircuit) -> QuantumCircuit:
    """Copy of G with barriers around the oracle's MCX and before D (drawing only)."""
    out = QuantumCircuit(*G.qregs, global_phase=G.global_phase)
    mcx_seen = False
    first_h = None
    for i, inst in enumerate(G.data):  # D starts with H on every x qubit
        if inst.operation.name == "h" and first_h is None and mcx_seen:
            first_h = i
        if inst.operation.name == "mcx" and not mcx_seen:
            mcx_seen = True
    mcx_seen = False
    for i, inst in enumerate(G.data):
        if i == first_h:
            out.barrier()
        if inst.operation.name == "mcx" and not mcx_seen:
            out.barrier()
            out.append(inst)
            out.barrier()
            mcx_seen = True
            continue
        out.append(inst)
    return out


def relabel_one_based(fig) -> None:
    """Qiskit labels wires x_0, a_0, ...; the report numbers them from 1."""
    pat = re.compile(r"^\$\{(x|a)\}_\{(\d+)\}\$$")
    for ax in fig.axes:
        for t in ax.texts:
            m = pat.match(t.get_text())
            if m:
                t.set_text(f"${{{m.group(1)}}}_{{{int(m.group(2)) + 1}}}$")


def part_b() -> dict:
    """Four intermediate states for n = 3, N = 8, M = 1, w = W_DEMO."""
    n, N = 3, 8
    oracle = direct_oracle(W_DEMO)
    full = oracle.circuit.num_qubits
    D_full = QuantumCircuit(full)
    D_full.compose(diffusion(n), qubits=range(n), inplace=True)

    sv1 = Statevector(prepare(oracle))
    sv2 = sv1.evolve(oracle.circuit)
    sv3 = sv2.evolve(D_full)
    R = optimal_iterations(N, 1)
    sv4 = sv3.evolve(grover_iteration(oracle))  # second iteration
    amps = [work_amplitudes(s, n) for s in (sv1, sv2, sv3, sv4)]

    counts = sample_counts(grover_circuit(oracle, R), SHOTS, SEED)
    labels = [format(i, f"0{n}b") for i in range(N)]
    w = int(W_DEMO, 2)
    p_th = success_probability(R, N, 1)
    freq_w = counts.get(W_DEMO, 0) / SHOTS

    with open(RESULTS / "task1b_states.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(
            [
                "x",
                "amp_state1",
                "amp_state2",
                "amp_state3",
                "amp_after_R2",
                "p_theory_R2",
                "counts_R2",
                "freq_R2",
            ]
        )
        for i, x in enumerate(labels):
            wr.writerow(
                [x]
                + [f"{a[i]:.6f}" for a in amps]
                + [
                    f"{amps[3][i] ** 2:.6f}",
                    counts.get(x, 0),
                    f"{counts.get(x, 0) / SHOTS:.6f}",
                ]
            )

    # ---- figure: amplitudes of states 1-3 with the mean, state 4 distribution
    setup()
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.6))
    titles = [
        r"Стан 1: $H^{\otimes 3}|000\rangle\otimes|-\rangle$",
        r"Стан 2: після $O_f$ (1-ша ітерація)",
        r"Стан 3: після $D$ (1-ша ітерація)",
    ]
    xs = np.arange(N)
    for ax, a, title in zip(axes.flat[:3], amps[:3], titles, strict=True):
        colors = [BLUE if i == w else MUTED for i in range(N)]
        ax.bar(xs, a, width=0.62, color=colors, edgecolor="white", linewidth=0.8)
        mu = a.mean()
        ax.axhline(0, color="#c2c2c2", linewidth=0.8)
        line = ax.axhline(mu, color=ORANGE, linewidth=1.3)
        ax.legend([line], [f"середнє {num(mu)}"], loc="upper left", fontsize=7.5)
        ax.set_title(title, loc="left")
        ax.set_ylim(-0.45, 1.0)
        ax.set_xticks(xs, labels, fontsize=7.5)
        ax.yaxis.set_major_formatter(comma(2))
        ax.set_ylabel("амплітуда")
    ax = axes.flat[3]
    p_exact = amps[3] ** 2
    freq = np.array([counts.get(x, 0) / SHOTS for x in labels])
    ax.bar(
        xs - 0.17,
        p_exact,
        width=0.32,
        color=BLUE,
        edgecolor="white",
        linewidth=0.8,
        label="теорія",
    )
    ax.bar(
        xs + 0.17,
        freq,
        width=0.32,
        color=INK2,
        edgecolor="white",
        linewidth=0.8,
        label=f"частота, {SHOTS} вимірювань",
    )
    ax.text(
        w, p_th + 0.03, f"{num(p_th, 4)} / {num(freq_w, 4)}", ha="center", fontsize=7.5
    )
    ax.set_title(f"Стан 4: розподіл після R = {R} ітерацій", loc="left")
    ax.set_ylim(0, 1.1)
    ax.set_xticks(xs, labels, fontsize=7.5)
    ax.yaxis.set_major_formatter(comma(1))
    ax.set_ylabel("імовірність")
    ax.legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "task1b_states.pdf")
    plt.close(fig)

    return {
        "n": n,
        "N": N,
        "w": W_DEMO,
        "theta": theta(N, 1),
        "R": R,
        "p_theory": p_th,
        "freq": freq_w,
        "means": [float(a.mean()) for a in amps],
        "marked_amps": [float(a[w]) for a in amps],
        "other_amps": [float(a[0 if w else 1]) for a in amps],
    }


def part_c() -> dict:
    """Oracle for f1 (n = 4, ancilla mode) and P_succ(k), k = 0..K_MAX."""
    n, N = 4, 16
    oracle = build_oracle(F1, "ancilla")
    sols = F1.solutions()
    assert len(sols) == 1
    x_star = sols[0]  # classical brute force, verification only
    R = optimal_iterations(N, 1)

    rows: list[dict] = []
    hist: dict[str, int] = {}
    for k in range(K_MAX + 1):
        qc = grover_circuit(oracle, k)
        p_sv = x_probabilities(qc, n)[int(x_star, 2)]
        counts = sample_counts(qc, SHOTS, SEED + k)
        top = max(counts, key=counts.get)
        rows.append(
            {
                "k": k,
                "p_theory": success_probability(k, N, 1),
                "p_statevector": float(p_sv),
                "counts_xstar": counts.get(x_star, 0),
                "shots": SHOTS,
                "freq_xstar": counts.get(x_star, 0) / SHOTS,
                "top_outcome": top,
                "top_is_solution": bool(F1.value_str(top)),
            }
        )
        if k == R:
            hist = counts
    with open(RESULTS / "task1c_psucc.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    labels = [format(i, f"0{n}b") for i in range(N)]
    with open(
        RESULTS / "task1c_counts_k3.csv", "w", newline="", encoding="utf-8"
    ) as fh:
        wr = csv.writer(fh)
        wr.writerow(["x", "counts", "freq", "f1"])
        for x in labels:
            wr.writerow(
                [x, hist.get(x, 0), f"{hist.get(x, 0) / SHOTS:.6f}", F1.value_str(x)]
            )

    # ---- figure: P_succ(k) and the histogram at k = R
    setup()
    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(WIDTH, 2.7), gridspec_kw={"width_ratios": [1, 1.15]}
    )
    kk = np.linspace(0, K_MAX + 0.2, 300)
    a1.plot(
        kk,
        [success_probability(k, N, 1) for k in kk],
        color=INK2,
        linewidth=1.2,
        label=r"$\sin^2((2k+1)\theta)$",
    )
    ks = [r["k"] for r in rows]
    fr = np.array([r["freq_xstar"] for r in rows])
    err = 2 * np.sqrt(fr * (1 - fr) / SHOTS)
    a1.errorbar(
        ks,
        fr,
        yerr=err,
        fmt="o",
        color=BLUE,
        markersize=5,
        markeredgecolor="white",
        markeredgewidth=0.8,
        capsize=0,
        label="частота (Aer)",
    )
    a1.axvline(R, color="#c2c2c2", linewidth=0.8, zorder=0)
    a1.annotate(
        f"R = {R}\nP = {num(rows[R]['freq_xstar'], 3)}",
        xy=(R, rows[R]["freq_xstar"]),
        xytext=(R + 1.05, 0.86),
        fontsize=8,
        va="center",
        arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8},
    )
    a1.set_xlabel("кількість ітерацій k")
    a1.set_ylabel(r"$P_{\mathrm{succ}}(k)$")
    a1.set_ylim(0, 1.08)
    a1.yaxis.set_major_formatter(comma(1))
    a1.legend(loc="lower center", fontsize=7.5)
    a1.set_title(r"Імовірність успіху для $f_1$", loc="left")

    xs = np.arange(N)
    fq = np.array([hist.get(x, 0) / SHOTS for x in labels])
    i_star = int(x_star, 2)
    a2.bar(
        xs,
        fq,
        width=0.62,
        color=[BLUE if i == i_star else MUTED for i in range(N)],
        edgecolor="white",
        linewidth=0.8,
    )
    a2.text(
        i_star,
        fq[i_star] + 0.02,
        f"$x^* = {x_star}$\n{num(fq[i_star], 3)}",
        ha="center",
        fontsize=8,
    )
    a2.set_xticks(xs, labels, rotation=90, fontsize=7)
    a2.set_ylim(0, 1.15)
    a2.yaxis.set_major_formatter(comma(1))
    a2.set_ylabel("частота")
    a2.set_title(f"Розподіл вимірювань при k = R = {R}", loc="left")
    fig.tight_layout()
    fig.savefig(FIGURES / "task1c_psucc.pdf")
    plt.close(fig)

    # ---- circuit diagram of one iteration G = D . O_f (Qiskit drawer)
    fig = drawing_copy(grover_iteration(oracle)).draw(
        "mpl", style="bw", fold=16, scale=0.7
    )
    relabel_one_based(fig)
    fig.savefig(FIGURES / "task1c_iteration_qiskit.pdf")
    plt.close(fig)

    return {
        "n": n,
        "N": N,
        "x_star": x_star,
        "R": R,
        "theta": theta(N, 1),
        "rows": rows,
        "qubits": oracle.circuit.num_qubits,
        "ancillas": oracle.num_ancillas,
        "oracle_ops": dict(oracle.circuit.count_ops()),
    }


def oracle_checks() -> dict:
    """Exhaustive classical check of the oracles used in Task 1."""
    res = {}
    with open(
        RESULTS / "task1_oracle_check.csv", "w", newline="", encoding="utf-8"
    ) as fh:
        wr = csv.writer(fh)
        wr.writerow(["oracle", "x", "y", "f", "out", "ok"])
        for name, orc in (
            ("direct_w" + W_DEMO, direct_oracle(W_DEMO)),
            ("f1_ancilla", build_oracle(F1, "ancilla")),
        ):
            rows = verify_oracle(orc)
            for r in rows:
                wr.writerow([name, r["x"], r["y"], r["f"], r["out"], r["ok"]])
            res[name] = all(r["ok"] for r in rows)
    return res


def main() -> None:
    ensure_dirs()
    checks = oracle_checks()
    b = part_b()
    c = part_c()
    print("oracle checks:", checks)
    print(
        f"1b: theta={b['theta']:.4f}, R={b['R']}, P_theory={b['p_theory']:.4f}, freq={b['freq']:.4f}"
    )
    print(
        "1b means:",
        [round(m, 4) for m in b["means"]],
        "marked:",
        [round(m, 4) for m in b["marked_amps"]],
    )
    print(f"1c: x*={c['x_star']}, R={c['R']}, qubits={c['qubits']}")
    for r in c["rows"]:
        print(
            f"  k={r['k']}: theory={r['p_theory']:.4f} sv={r['p_statevector']:.4f} "
            f"freq={r['freq_xstar']:.4f} top={r['top_outcome']}"
        )


if __name__ == "__main__":
    main()
