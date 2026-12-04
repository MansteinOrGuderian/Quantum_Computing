"""Task 2a: oracle for f2 (M = 2), over-rotation ("souffle") effect, BBHT search
without knowing M, finding all solutions by exclusion, and run statistics.

Run from the project root:  python code/task2a.py
"""

from __future__ import annotations

import csv
import math

import matplotlib.pyplot as plt
import numpy as np
from bbht import (
    ExactSampler,
    bbht,
    bound_bbht,
    bound_refined,
    expected_cost,
    find_all,
    m0,
)
from grover import grover_circuit, optimal_iterations, success_probability
from oracles import build_oracle, verify_oracle
from plotstyle import (
    INK2,
    MARKERS,
    MUTED,
    SERIES,
    WIDTH,
    comma,
    num,
    setup,
)
from simulation import (
    FIGURES,
    RESULTS,
    ROOT,
    SEED,
    SHOTS,
    ensure_dirs,
    sample_counts,
    x_probabilities,
)
from variant import F1, F2, f1_general

K_SOUFFLE = 12
LAMBDA = 6 / 5
LAMBDAS = (1.1, 6 / 5, 4 / 3)
RUNS = 10_000
SWEEP_N = (4, 6, 8, 10, 12, 14)
DELTA = 1e-3


def souffle() -> dict:
    """P_succ(k) for f1 (M = 1) and f2 (M = 2); a fixed R = 3 is optimal only for M = 1."""
    N = 16
    rows, hists = [], {}
    for pred in (F1, F2):
        oracle = build_oracle(pred, "ancilla")
        sols = pred.solutions()
        M = len(sols)
        for k in range(K_SOUFFLE + 1):
            qc = grover_circuit(oracle, k)
            p = x_probabilities(qc, 4)
            counts = sample_counts(qc, SHOTS, SEED + 100 * M + k)
            hit = sum(counts.get(s, 0) for s in sols)
            rows.append(
                {
                    "predicate": pred.name,
                    "M": M,
                    "k": k,
                    "p_theory": success_probability(k, N, M),
                    "p_statevector": float(sum(p[int(s, 2)] for s in sols)),
                    "freq": hit / SHOTS,
                }
            )
            if pred is F2 and k in (2, 3):
                hists[k] = counts
    with open(RESULTS / "task2a_souffle.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    setup()
    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(WIDTH, 2.8), gridspec_kw={"width_ratios": [1.1, 1]}
    )
    kk = np.linspace(0, K_SOUFFLE + 0.2, 400)
    for i, (pred, M) in enumerate(((F1, 1), (F2, 2))):
        a1.plot(
            kk,
            [success_probability(k, N, M) for k in kk],
            color=SERIES[i],
            linewidth=1.1,
            alpha=0.9,
        )
        pts = [r for r in rows if r["predicate"] == pred.name]
        a1.plot(
            [r["k"] for r in pts],
            [r["freq"] for r in pts],
            MARKERS[i],
            color=SERIES[i],
            markersize=5,
            markeredgecolor="white",
            markeredgewidth=0.7,
            label=f"${pred.name}$, M = {M}",
        )
    a1.axvline(3, color="#c2c2c2", linewidth=0.8, zorder=0)
    p_f1 = next(r for r in rows if r["predicate"] == "f1" and r["k"] == 3)["freq"]
    p_f2 = next(r for r in rows if r["predicate"] == "f2" and r["k"] == 3)["freq"]
    a1.set_xlabel("кількість ітерацій k")
    a1.set_ylabel(r"$P_{\mathrm{succ}}(k)$")
    a1.set_ylim(0, 1.32)
    a1.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a1.set_xticks(range(0, K_SOUFFLE + 1, 2))
    a1.yaxis.set_major_formatter(comma(1))
    a1.legend(
        loc="upper right", fontsize=7.5, ncol=2, handletextpad=0.3, columnspacing=1.0
    )
    a1.set_title("Імовірність успіху: лінії - теорія, точки - Aer", loc="left")

    labels = [format(i, "04b") for i in range(16)]
    xs = np.arange(16)
    for i, k in enumerate((2, 3)):
        fq = [hists[k].get(x, 0) / SHOTS for x in labels]
        a2.bar(
            xs + (i - 0.5) * 0.36,
            fq,
            width=0.34,
            color=SERIES[i],
            edgecolor="white",
            linewidth=0.6,
            label=f"k = {k}",
        )
    a2.set_xticks(xs, labels, rotation=90, fontsize=7)
    a2.set_ylim(0, 0.62)
    a2.yaxis.set_major_formatter(comma(1))
    a2.set_ylabel("частота")
    a2.legend(loc="upper left", fontsize=7.5)
    a2.set_title(r"Розподіл вимірювань для $f_2$", loc="left")
    fig.tight_layout()
    fig.savefig(FIGURES / "task2a_souffle.pdf")
    plt.close(fig)
    return {
        "p_f1_k3": p_f1,
        "p_f2_k3": p_f2,
        "p_f2_ropt": next(r for r in rows if r["predicate"] == "f2" and r["k"] == 2)[
            "freq"
        ],
        "R_opt_f2": optimal_iterations(N, 2),
    }


def search_all(rng: np.random.Generator) -> dict:
    """All solutions of f2 by BBHT + exclusion; every round is a real single-shot run."""
    found, stages, r = find_all(F2, LAMBDA, DELTA, rng)
    with open(
        RESULTS / "task2a_findall_log.csv", "w", newline="", encoding="utf-8"
    ) as fh:
        wr = csv.writer(fh)
        wr.writerow(
            [
                "stage",
                "excluded",
                "qubits",
                "round",
                "m",
                "j",
                "x",
                "f_check",
                "iterations_cum",
            ]
        )
        for s_i, st in enumerate(stages, 1):
            for rec in st["result"].log:
                wr.writerow(
                    [
                        s_i,
                        " ".join(st["excluded"]) or "-",
                        st["qubits"],
                        rec["round"],
                        rec["m"],
                        rec["j"],
                        rec["x"],
                        int(rec["ok"]),
                        rec["iterations"],
                    ]
                )
    summary = [
        {
            "stage": i,
            "excluded": st["excluded"],
            "qubits": st["qubits"],
            "found": st["result"].x,
            "iterations": st["result"].iterations,
            "rounds": st["result"].rounds,
        }
        for i, st in enumerate(stages, 1)
    ]
    return {
        "found": found,
        "truth": F2.solutions(),
        "r_cap": r,
        "delta": DELTA,
        "stages": summary,
        "total_iterations": sum(s["iterations"] for s in summary),
        "total_rounds": sum(s["rounds"] for s in summary),
    }


def stats_n4(rng: np.random.Generator) -> dict:
    """10^4 independent BBHT runs for f2 and f1 (n = 4)."""
    out = {}
    for pred in (F2, F1):
        oracle = build_oracle(pred, "ancilla")
        N, M = 16, len(pred.solutions())
        smp = ExactSampler(oracle, math.ceil(math.sqrt(N)) - 1)
        its, rnds, found = [], [], {}
        for _ in range(RUNS):
            res = bbht(smp, pred.value_str, N, LAMBDA, rng)
            its.append(res.iterations)
            rnds.append(res.rounds)
            found[res.x] = found.get(res.x, 0) + 1
        its, rnds = np.array(its), np.array(rnds)
        out[pred.name] = {
            "M": M,
            "runs": RUNS,
            "mean_iterations": its.mean(),
            "std_iterations": its.std(),
            "mean_rounds": rnds.mean(),
            "mean_queries": (its + rnds).mean(),
            "found": found,
            "R_opt": optimal_iterations(N, M),
            "m0": m0(N, M),
            "bound": bound_bbht(N, M, LAMBDA),
            "hist": np.bincount(its).tolist(),
        }
    with open(RESULTS / "task2a_bbht_n4.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(
            [
                "predicate",
                "M",
                "runs",
                "mean_iterations",
                "std_iterations",
                "mean_rounds",
                "mean_queries_total",
                "R_opt",
                "m0",
                "bound_thm1",
                "found",
            ]
        )
        for name, d in out.items():
            wr.writerow(
                [
                    name,
                    d["M"],
                    d["runs"],
                    f"{d['mean_iterations']:.4f}",
                    f"{d['std_iterations']:.4f}",
                    f"{d['mean_rounds']:.4f}",
                    f"{d['mean_queries']:.4f}",
                    d["R_opt"],
                    f"{d['m0']:.4f}",
                    f"{d['bound']:.4f}",
                    " ".join(f"{k}:{v}" for k, v in sorted(d["found"].items())),
                ]
            )
    return out


def sweep(rng: np.random.Generator) -> list[dict]:
    """Mean BBHT cost for f1^(n) (M = 1) vs sqrt(N); several lambda."""
    rows = []
    for n in SWEEP_N:
        pred = f1_general(n)
        N = 2**n
        smp = ExactSampler(build_oracle(pred, "inplace"), math.ceil(math.sqrt(N)) - 1)
        for lam in LAMBDAS:
            its = np.empty(RUNS)
            rnds = np.empty(RUNS)
            for i in range(RUNS):
                res = bbht(smp, pred.value_str, N, lam, rng)
                its[i], rnds[i] = res.iterations, res.rounds
            e_it, e_rd = expected_cost(N, 1, lam)
            rows.append(
                {
                    "n": n,
                    "N": N,
                    "M": 1,
                    "lam": round(lam, 4),
                    "runs": RUNS,
                    "mean_iterations": its.mean(),
                    "sem": its.std() / math.sqrt(RUNS),
                    "expected_iterations": e_it,
                    "mean_rounds": rnds.mean(),
                    "expected_rounds": e_rd,
                    "mean_queries": (its + rnds).mean(),
                    "R_opt": optimal_iterations(N, 1),
                    "m0": m0(N, 1),
                    "bound_thm1": bound_bbht(N, 1, lam),
                    "bound_thm2": bound_refined(N, 1, lam),
                }
            )
            print(
                f"  sweep n={n:2d} lam={lam:.3f}: mean iters={its.mean():8.2f} "
                f"exact={e_it:8.2f} (R_opt={rows[-1]['R_opt']})"
            )
    with open(
        RESULTS / "task2a_bbht_scaling.csv", "w", newline="", encoding="utf-8"
    ) as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        for r in rows:
            wr.writerow(
                {k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()}
            )
    return rows


def exact_ratio_grid() -> list[dict]:
    """Worst exact E[iterations]/m0 over a grid of N = 2^n (n <= 40), M <= 3N/4."""
    rows = []
    for lam in LAMBDAS:
        worst = (0.0, None, None)
        for n in range(4, 41, 2):
            N = 2**n
            for M in sorted(
                {
                    1,
                    2,
                    3,
                    5,
                    10,
                    100,
                    max(1, N // 100),
                    max(1, N // 10),
                    N // 4,
                    N // 2,
                    3 * N // 4,
                }
            ):
                if not 1 <= M <= 3 * N / 4:
                    continue
                r = expected_cost(N, M, lam)[0] / m0(N, M)
                if r > worst[0]:
                    worst = (r, n, M)
        thm = bound_bbht(2, 1, lam) / m0(2, 1) if lam < 4 / 3 else math.inf
        rows.append(
            {
                "lam": round(lam, 4),
                "worst_ratio": worst[0],
                "n": worst[1],
                "M": worst[2],
                "C_thm1": thm,
                "C_thm2": bound_refined(2, 1, lam) / m0(2, 1),
            }
        )
    with open(
        RESULTS / "task2a_exact_ratio.csv", "w", newline="", encoding="utf-8"
    ) as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        for r in rows:
            wr.writerow(
                {k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()}
            )
    return rows


def write_consts_table(grid: list[dict], rows: list[dict]) -> None:
    """LaTeX table: proven constants vs exact and simulated E[T]/m0."""
    names = {1.1: "1,1", 1.2: "6/5", 1.3333: "4/3"}
    out = [
        "% generated by code/task2a.py",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        (
            r"$\lambda$ & $C_1(\lambda)$ & $C_2(\lambda)$ & max точного $\mathbb E[T]/m_0$ & "
            r"$n=14$: середнє / $m_0$ \\"
        ),
        r"\midrule",
    ]
    for g in grid:
        sim = next(r for r in rows if r["n"] == 14 and r["lam"] == g["lam"])
        c1 = "--" if math.isinf(g["C_thm1"]) else f"{g['C_thm1']:.2f}"
        out.append(
            f"{names[g['lam']]} & {c1} & {g['C_thm2']:.2f} & {g['worst_ratio']:.2f} & "
            f"{sim['mean_iterations'] / sim['m0']:.2f} \\\\".replace(".", ",")
        )
    out += [r"\bottomrule", r"\end{tabular}"]
    (ROOT / "LaTeX" / "tab_consts.tex").write_text(
        "\n".join(out) + "\n", encoding="utf-8"
    )


def plot_stats(n4: dict, rows: list[dict]) -> None:
    setup()
    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(WIDTH, 2.8), gridspec_kw={"width_ratios": [1, 1.25]}
    )
    for i, name in enumerate(("f2", "f1")):
        h = np.array(n4[name]["hist"], dtype=float) / n4[name]["runs"]
        xs = np.arange(len(h))
        a1.bar(
            xs + (i - 0.5) * 0.38,
            h,
            width=0.36,
            color=SERIES[i],
            edgecolor="white",
            linewidth=0.6,
            label=f"${name}$, M = {n4[name]['M']}: середнє {num(n4[name]['mean_iterations'], 2)}",
        )
    a1.set_xlim(-0.6, 10.6)
    a1.set_xticks(range(0, 11, 2))
    a1.set_xlabel("ітерацій Гровера в одному запуску BBHT")
    a1.set_ylabel("частка запусків")
    a1.yaxis.set_major_formatter(comma(1))
    a1.legend(loc="upper right", fontsize=7.5)
    runs_txt = f"{RUNS:,}".replace(",", "\u2009")
    a1.set_title(f"n = 4, {runs_txt} запусків, λ = 6/5", loc="left")

    lams = sorted({r["lam"] for r in rows})
    for i, lam in enumerate(lams):
        pts = [r for r in rows if r["lam"] == lam]
        x = [math.sqrt(r["N"] / r["M"]) for r in pts]
        lab = {1.1: "λ = 1,1", 1.2: "λ = 6/5", 1.3333: "λ = 4/3"}[lam]
        a2.plot(
            x, [r["expected_iterations"] for r in pts], color=SERIES[i], linewidth=1.2
        )
        a2.plot(
            x,
            [r["mean_iterations"] for r in pts],
            MARKERS[i],
            color=SERIES[i],
            markersize=5,
            markeredgecolor="white",
            markeredgewidth=0.7,
            label=lab,
        )
    pts = [r for r in rows if r["lam"] == 1.2]
    x = [math.sqrt(r["N"]) for r in pts]
    a2.plot(
        x, [r["R_opt"] for r in pts], color=INK2, linewidth=1.1, label="відоме M: R"
    )
    a2.plot(
        x,
        [r["bound_thm1"] for r in pts],
        color=MUTED,
        linewidth=1.1,
        label="верхня межа, λ = 6/5",
    )
    a2.set_xscale("log", base=2)
    a2.set_yscale("log", base=2)
    a2.set_xticks([4, 8, 16, 32, 64, 128], ["4", "8", "16", "32", "64", "128"])
    a2.set_yticks([2, 8, 32, 128, 512], ["2", "8", "32", "128", "512"])
    a2.minorticks_off()
    a2.set_xlabel(r"$\sqrt{N/M}$")
    a2.set_ylabel("середня кількість ітерацій")
    a2.legend(loc="upper left", fontsize=7.2)
    a2.set_title(r"BBHT для $f_1^{(n)}$: точки - симуляція, лінії - точне", loc="left")
    fig.tight_layout()
    fig.savefig(FIGURES / "task2a_bbht_stats.pdf")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    rng = np.random.default_rng(SEED)
    rows = verify_oracle(build_oracle(F2, "ancilla"))
    with open(
        RESULTS / "task2a_oracle_check.csv", "w", newline="", encoding="utf-8"
    ) as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    s = souffle()
    fa = search_all(rng)
    n4 = stats_n4(rng)
    sw = sweep(rng)
    plot_stats(n4, sw)
    grid = exact_ratio_grid()
    write_consts_table(grid, sw)
    print("oracle f2 ok:", all(r["ok"] for r in rows))
    print(
        f"souffle: P_f1(3)={s['p_f1_k3']:.4f}  P_f2(3)={s['p_f2_k3']:.4f}  P_f2(R={s['R_opt_f2']})={s['p_f2_ropt']:.4f}"
    )
    print("find-all:", fa["found"], "truth:", fa["truth"], "r =", fa["r_cap"])
    for st in fa["stages"]:
        print("  ", st)
    for k, v in n4.items():
        print(
            f"stats {k}: mean iters={v['mean_iterations']:.3f}, mean rounds={v['mean_rounds']:.3f}, found={v['found']}"
        )
    for g in grid:
        print(
            f"lambda={g['lam']}: worst exact E/m0 = {g['worst_ratio']:.3f} (n={g['n']}, M={g['M']}); "
            f"C1={g['C_thm1']:.3f}, C2={g['C_thm2']:.3f}"
        )


if __name__ == "__main__":
    main()
