"""Task 1: standard 3n-qubit order-finding circuit.

  b) five intermediate states for the small example N = 21, a = 2, each one
     compared with its closed form; continued-fraction recovery of r;
  c) variant 3 (N = 143) for the bases a = 10, 3, 4.

Run from lab1/:  python code/task1.py [--part b|c|all]
Outputs: LaTeX/figures/task1*.pdf, LaTeX/tab_task1*.tex, LaTeX/task1_values.tex, results/task1*.json
"""

from __future__ import annotations

import argparse
import json
import time
from math import gcd

import matplotlib.pyplot as plt
import numpy as np
import plotstyle as ps
import tex
from number_theory import analyse_outcome, classical_order, factor_from_order, lcm, modpow, num_bits
from postprocess import recover_order
from qiskit import transpile
from shor_circuits import order_finding_circuit
from simulation import BACKEND, FIGURES, RESULTS, SEED, SHOTS, ensure_dirs, statevector
from variant import BASES, N_VARIANT, SANITY, SMALL

SCRIPT = "task1.py"


def run_with_probabilities(N: int, a: int, shots: int = SHOTS, seed: int = SEED):
    """One Aer run: exact P(y) (saved before measurement) and `shots` samples in shot order."""
    qc = order_finding_circuit(N, a, upto="iqft")
    m = qc.metadata["m"]
    qc.save_probabilities(list(range(m)))
    qc.measure(range(m), range(m))
    t0 = time.perf_counter()
    res = BACKEND.run(transpile(qc, BACKEND, optimization_level=0), shots=shots, seed_simulator=seed, memory=True).result()
    t_sim = time.perf_counter() - t0
    probs = np.asarray(res.data(0)["probabilities"])
    values = [int(b, 2) for b in res.get_memory(0)]
    return qc, probs, values, t_sim


def success_probabilities(probs: np.ndarray, m: int, N: int, a: int, r: int, threshold: float = 1e-5):
    """P1: one sample gives r; P2: r is recovered from two independent samples (lcm rule).

    The true order r is used only to grade the outcomes, never by the algorithm.
    P2 is summed over outcomes with P(y) > threshold (their total mass is returned).
    """
    support = np.nonzero(probs > threshold)[0]
    info = {}
    for y in support:
        x = analyse_outcome(int(y), m, N, a)
        info[int(y)] = (x.order == r, x.denominator or 1)
    p1 = sum(probs[y] for y, (ok, _) in info.items() if ok)
    ys = list(info)
    p = probs[ys]
    ok = np.array([info[y][0] for y in ys])
    den = [info[y][1] for y in ys]
    p2 = 0.0
    for i, yi in enumerate(ys):
        if ok[i]:
            p2 += p[i] * p.sum()
            continue
        for j in range(len(ys)):
            if ok[j]:
                p2 += p[i] * p[j]
                continue
            q = lcm(den[i], den[j])
            if q < N and modpow(a, q, N) == 1 and q == r:
                p2 += p[i] * p[j]
    return float(p1), float(p2), float(p.sum())


def cf_row(y: int, m: int, N: int, a: int, prob: float | None = None) -> list[str]:
    x = analyse_outcome(y, m, N, a)
    convs = [c for c in x.convergents if c.denominator < N]
    q = x.denominator
    check = f"${a}^{{{q}}} \\equiv {modpow(a, q, N)}$" if q else "--"
    row = [str(y)]
    if prob is not None:
        row.append(tex.num(prob, 4))
    row += [
        tex.num(y / 2**m, 5),
        f"${tex.cf_terms(x.terms)}$",
        "$" + ",\\ ".join(tex.frac(c) for c in convs) + "$",
        str(q) if q else "--",
        check,
        "так" if x.order else "ні",
    ]
    return row


# ---------------------------------------------------------------- task 1b


def part_b(values_tex: dict) -> dict:
    N, a = SMALL
    n = num_bits(N)
    m = 2 * n
    M = 2**m
    r = classical_order(a, N)  # for checking the closed forms only
    f = np.array([modpow(a, x, N) for x in range(M)])  # a^x mod N for every x
    states = {s: statevector(order_finding_circuit(N, a, upto=s)) for s in ("init", "hadamard", "oracle", "iqft")}
    dim = 2 ** (m + n)
    xs = np.arange(M)

    # closed forms; index = x + M * w (counting qubits are the low bits)
    psi1 = np.zeros(dim, complex)
    psi1[0] = 1
    psi2 = np.zeros(dim, complex)
    psi2[xs + M * 1] = M**-0.5
    psi3 = np.zeros(dim, complex)
    psi3[xs + M * f] = M**-0.5
    psi4 = np.zeros(dim, complex)  # (1/M) sum_{x: f(x)=v} e^{-2 pi i x y / M}
    phase = np.exp(-2j * np.pi * np.outer(xs, xs) / M)  # [y, x]
    for v in np.unique(f):
        psi4[xs + M * v] = phase[:, f == v].sum(axis=1) / M
    errors = {
        "1": np.abs(states["init"] - psi1).max(),
        "2": np.abs(states["hadamard"] - psi2).max(),
        "3": np.abs(states["oracle"] - psi3).max(),
        "4": np.abs(states["iqft"] - psi4).max(),
    }

    # eigenstate form of state 3: sum_x |x>|a^x> / sqrt(M) = r^{-1/2} sum_s |phi_s>|u_s>
    sv3 = states["oracle"].reshape(2**n, M)  # [w, x]
    eig_err = 0.0
    for s in range(r):
        u = np.zeros(2**n, complex)
        for j in range(r):
            u[modpow(a, j, N)] += np.exp(-2j * np.pi * s * j / r) / np.sqrt(r)
        proj = u.conj() @ sv3  # component of |u_s> (a vector over x)
        phi = np.exp(2j * np.pi * s * xs / r) / np.sqrt(M)
        eig_err = max(eig_err, np.abs(proj - phi / np.sqrt(r)).max())

    # state 4 marginal: P(y) = (1/r) sum_s |alpha_s(y)|^2 (Fejer kernel) and the per-class closed form
    sv4 = states["iqft"].reshape(2**n, M)
    p_y = (np.abs(sv4) ** 2).sum(axis=0)
    p_fejer = np.zeros(M)
    for s in range(r):
        alpha = np.exp(2j * np.pi * np.outer(xs, s / r - xs / M)).sum(axis=0) / M
        p_fejer += np.abs(alpha) ** 2 / r
    p_class = np.zeros(M)
    for j in range(r):  # |sum_{l < L_j} e^{-2 pi i (j + l r) y / M}|^2 / M^2
        L = len(range(j, M, r))
        num_ = np.sin(np.pi * L * r * xs / M)
        den_ = np.sin(np.pi * r * xs / M)
        with np.errstate(divide="ignore", invalid="ignore"):
            term = np.where(np.abs(den_) < 1e-12, float(L**2), (num_ / den_) ** 2)
        p_class += term / M**2
    errors["4_fejer"] = np.abs(p_y - p_fejer).max()
    errors["4_class"] = np.abs(p_y - p_class).max()
    errors["3_eigen"] = eig_err

    # state 5: measurement, 8192 shots
    qc, probs, values, t_sim = run_with_probabilities(N, a)
    assert np.abs(probs - p_y).max() < 1e-12
    r_found, used, _ = recover_order(values, m, N, a)
    res = factor_from_order(N, a, r_found)
    p1, p2, mass = success_probabilities(probs, m, N, a, r)
    freq = np.bincount(values, minlength=M) / len(values)

    # sanity: N = 15, a = 7 has r = 4 | 2^8, so the peaks are exact
    N15, a15 = SANITY
    p15 = (np.abs(statevector(order_finding_circuit(N15, a15, upto="iqft")).reshape(-1, 2**8)) ** 2).sum(axis=0)
    peaks15 = [int(y) for y in np.nonzero(p15 > 1e-9)[0]]

    # tables ----------------------------------------------------------------
    class_rows = []
    for j in range(r):
        L = len(range(j, M, r))
        class_rows.append([str(j), str(modpow(a, j, N)), f"$\\{{{j},\\,{j + r},\\,{j + 2 * r},\\ldots\\}}$", str(L), tex.num(L / M, 5)])
    tex.write(
        "tab_task1b_state3.tex",
        tex.tabular("ccccc", ["$j$", f"$v = {a}^{{j}} \\bmod {N}$", "$\\{x : x \\equiv j \\pmod r\\}$", "$L_j$", "$P(v) = L_j/M$"], class_rows),
        SCRIPT,
    )
    top = [int(y) for y in np.argsort(-probs, kind="stable")[:10]]
    tex.write(
        "tab_task1b_cf.tex",
        tex.tabular(
            "rrrlllcc",
            ["$y$", "$P(y)$", "$y/2^{m}$", "ланцюговий дріб", "підхідні дроби ($q<N$)", "$q$", "перевірка", "$r$?"],
            [cf_row(y, m, N, a, probs[y]) for y in top],
        ),
        SCRIPT,
    )

    # figure: states 3, 4, 5 ------------------------------------------------
    ps.setup()
    fig, axes = plt.subplots(2, 2, figsize=(ps.WIDTH, 4.4))
    ax = axes[0, 0]
    show = np.arange(0, 49)
    ax.step(show, f[show], where="post", color=ps.BLUE, lw=1.2)
    ax.plot(show, f[show], "o", color=ps.BLUE, ms=2.5)
    ax.set_xlabel("$x$ (лічильний регістр)")
    ax.set_ylabel(f"$w = {a}^x \\,\\mathrm{{mod}}\\, {N}$")
    ax.set_title(f"Стан 3: носій $|x\\rangle|{a}^x \\,\\mathrm{{mod}}\\, {N}\\rangle$, $r={r}$")
    ax = axes[0, 1]
    vals = [modpow(a, j, N) for j in range(r)]
    marg = [(np.abs(sv3[v]) ** 2).sum() for v in vals]
    ax.bar([str(v) for v in vals], marg, color=ps.AQUA, width=0.6)
    ax.set_ylim(0.16, 0.168)
    ax.yaxis.set_major_formatter(ps.comma(4))
    ax.set_xlabel("значення робочого регістра $w$")
    ax.set_ylabel("$P(w)$")
    ax.set_title("Стан 3: розподіл робочого регістра")
    ax = axes[1, 0]
    ax.vlines(xs, 0, p_y, color=ps.BLUE, lw=0.8)
    for s in range(r):
        ax.axvline(s * M / r, color=ps.ORANGE, lw=0.6, ls="--", zorder=0)
    ax.set_xlim(-10, M + 10)
    ax.yaxis.set_major_formatter(ps.comma(2))
    ax.set_xlabel("$y$")
    ax.set_ylabel("$P(y)$")
    ax.set_title("Стан 4: після QFT$^{\\dagger}$ (пунктир: $sM/r$)")
    ax = axes[1, 1]
    window = np.arange(150, 193)
    ax.bar(window, freq[window], color=ps.AQUA, width=0.8, label=f"частоти, {SHOTS} вимірювань")
    ax.plot(window, probs[window], "o", color=ps.BLUE, ms=3, label="точні $P(y)$")
    ax.axvline(M / r, color=ps.ORANGE, lw=0.8, ls="--")
    ax.yaxis.set_major_formatter(ps.comma(2))
    ax.set_xlabel("$y$ (околиця піку $s=1$)")
    ax.set_title("Стан 5: гістограма вимірювань")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "task1b_states.pdf")
    plt.close(fig)

    # circuit drawing for the small example (IQFT boxed)
    draw = order_finding_circuit(N, a, blocks=True)
    fig = draw.draw("mpl", fold=-1, scale=0.55, plot_barriers=False)
    fig.savefig(FIGURES / "task1a_circuit.pdf", bbox_inches="tight")
    plt.close(fig)

    out = {
        "N": N,
        "a": a,
        "n": n,
        "m": m,
        "r": r,
        "errors": {k: float(v) for k, v in errors.items()},
        "r_found": r_found,
        "shots_used": used,
        "first_values": values[:used],
        "factors": res.factors,
        "p1": p1,
        "p2": p2,
        "p2_mass": mass,
        "t_sim": t_sim,
        "peaks15": peaks15,
        "top": [(y, float(probs[y])) for y in top],
    }
    values_tex.update(
        {
            "TbMaxErr": tex.sci(max(errors.values()), 1),
            "TbPone": tex.num(p1, 3),
            "TbPtwo": tex.num(p2, 3),
            "TbUsed": str(used),
            "TbFirst": ",\\ ".join(str(v) for v in values[:used]),
            "TbTime": tex.num(t_sim, 2),
        }
    )
    return out


# ---------------------------------------------------------------- task 1c


def part_c(values_tex: dict) -> dict:
    N = N_VARIANT
    n = num_bits(N)
    m = 2 * n
    M = 2**m
    out = {}
    summary_rows, cf_rows = [], []
    ps.setup()
    fig, axes = plt.subplots(len(BASES), 1, figsize=(ps.WIDTH, 5.4), sharex=True)
    letters = "abc"
    for idx, a in enumerate(BASES):
        assert gcd(a, N) == 1
        qc, probs, values, t_sim = run_with_probabilities(N, a)
        assert qc.metadata["a"] == a and qc.num_qubits == 3 * n
        r_found, used, analyses = recover_order(values, m, N, a)
        res = factor_from_order(N, a, r_found)
        r_true = classical_order(a, N)  # grading only
        p1, p2, mass = success_probabilities(probs, m, N, a, r_true)
        counts = np.bincount(values, minlength=M)
        print(f"a={a}: r={r_found} (check {r_true}) {res.reason} {res.factors} shots used={used} "
              f"P1={p1:.3f} P2={p2:.3f} sim={t_sim:.1f}s")
        out[a] = {
            "r": r_found,
            "r_check": r_true,
            "reason": res.reason,
            "factors": res.factors,
            "half_power": res.half_power,
            "used": used,
            "values_used": values[:used],
            "p1": p1,
            "p2": p2,
            "p2_mass": mass,
            "t_sim": t_sim,
            "num_qubits": qc.num_qubits,
            "top": [(int(y), int(counts[y])) for y in np.argsort(-counts, kind="stable")[:12]],
        }
        h = res.half_power
        if res.reason == "odd order":
            g1 = g2 = "--"
            hp = "--"
            verdict = "непарний $r$"
        else:
            g1, g2, hp = str(gcd(h - 1, N)), str(gcd(h + 1, N)), str(h)
            verdict = f"${N} = {res.factors[0]} \\cdot {res.factors[1]}$" if res.factors else f"$a^{{r/2}} \\equiv -1$"
        summary_rows.append(
            [f"$a_{idx + 1} = {a}$", str(r_found), hp, g1, g2, verdict, tex.num(p1, 3), tex.num(p2, 3), str(used), tex.num(t_sim, 1)]
        )
        for k, y in enumerate(values[:used]):
            cf_rows.append([f"$a={a}$" if k == 0 else "", str(k + 1)] + cf_row(y, m, N, a))
        values_tex.update(
            {
                f"Tc{letters[idx]}R": str(r_found),
                f"Tc{letters[idx]}Pone": tex.num(p1, 3),
                f"Tc{letters[idx]}Ptwo": tex.num(p2, 3),
                f"Tc{letters[idx]}Time": tex.num(t_sim, 1),
                f"Tc{letters[idx]}Used": str(used),
            }
        )
        ax = axes[idx]
        ax.vlines(np.arange(M), 0, probs, color=ps.BLUE, lw=0.7)
        ax.set_ylabel("$P(y)$")
        ax.yaxis.set_major_formatter(ps.comma(2))
        ax.set_title(f"$a = {a}$: $r = {r_found}$ (стільки ж піків поблизу $sM/r$)", loc="left")
    axes[-1].set_xlabel("$y$")
    axes[-1].set_xlim(-300, M + 300)
    fig.tight_layout()
    fig.savefig(FIGURES / "task1c_hist.pdf")
    plt.close(fig)

    tex.write(
        "tab_task1c.tex",
        tex.tabular(
            "lrrrrcrrrr",
            ["Основа", "$r$", "$a^{r/2}$", "$\\gcd_{-}$", "$\\gcd_{+}$", "Результат", "$P_1$", "$P_2$", "вим.", "$t$, с"],
            summary_rows,
        ),
        SCRIPT,
    )
    tex.write(
        "tab_task1c_cf.tex",
        tex.tabular(
            "llrrlllcc",
            ["", "№", "$y$", "$y/2^{m}$", "ланцюговий дріб", "підхідні дроби ($q<N$)", "$q$", "перевірка", "$r$?"],
            cf_rows,
        ),
        SCRIPT,
    )
    values_tex["TcQubits"] = str(3 * n)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["b", "c", "all"], default="all")
    args = ap.parse_args()
    ensure_dirs()
    values_path = RESULTS / "task1_values.json"
    values_tex = json.loads(values_path.read_text()) if values_path.exists() else {}
    if args.part in ("b", "all"):
        out = part_b(values_tex)
        (RESULTS / "task1b.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        print(json.dumps({k: out[k] for k in ("errors", "r_found", "shots_used", "first_values", "factors", "p1", "p2", "p2_mass", "peaks15")}, default=str))
    if args.part in ("c", "all"):
        out = part_c(values_tex)
        (RESULTS / "task1c.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    values_path.write_text(json.dumps(values_tex, indent=2), encoding="utf-8")
    tex.write("task1_values.tex", tex.macros(values_tex), SCRIPT)


if __name__ == "__main__":
    main()
