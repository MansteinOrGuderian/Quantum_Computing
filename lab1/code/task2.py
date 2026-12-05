"""Task 2: optimisations of the order-finding circuit for variant 3 (N = 143).

  a) width: semiclassical QFT on one control qubit (3n -> n + 1 qubits),
     checked against the exact distribution of the standard circuit;
  b) depth: approximate QFT, sweep of k_max for all three bases;
  c) resource table (qubits, gates, two-qubit gates, depth, simulation time).

Run from lab1/:  python code/task2.py [--part a|b|c|all]
Outputs: LaTeX/figures/task2*.pdf, LaTeX/tab_task2*.tex, LaTeX/task2_values.tex, results/task2*.json
"""

from __future__ import annotations

import argparse
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import plotstyle as ps
import tex
from number_theory import analyse_outcome, classical_order, num_bits
from postprocess import recover_order
from qft import rotation_count
from resources import decomposed_counts, iqft_block, logical_counts
from shor_circuits import order_finding_circuit, semiclassical_circuit
from simulation import FIGURES, RESULTS, SHOTS, ensure_dirs, iqft_probabilities, sample, statevector
from variant import BASES, N_VARIANT, SMALL

SCRIPT = "task2.py"
N = N_VARIANT
n = num_bits(N)
m = 2 * n
M = 2**m


def p_single(probs: np.ndarray, a: int, r: int) -> float:
    """Probability that one measured y gives the order by itself (r used only for grading)."""
    support = np.nonzero(probs > 1e-9)[0]
    return float(sum(probs[y] for y in support if analyse_outcome(int(y), m, N, a).order == r))


def peaks_kept(probs: np.ndarray, r: int) -> bool:
    """The r most probable outcomes are the nearest integers to s*M/r, s = 0..r-1."""
    top = set(np.argsort(-probs, kind="stable")[:r].tolist())
    ideal = {round(s * M / r) % M for s in range(r)}
    return top == ideal


def tvd(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(p - q).sum())


# ---------------------------------------------------------------- task 2b (also gives exact P for 2a)


def part_b(values_tex: dict) -> dict:
    k_values = list(range(0, m - 1)) + [None]  # None = full QFT (k_max = m - 1)
    out = {"k": [k if k is not None else m - 1 for k in k_values], "bases": {}}
    exact = {}
    for a in BASES:
        r = classical_order(a, N)
        t0 = time.perf_counter()
        state3 = statevector(order_finding_circuit(N, a, upto="oracle"))
        t_state = time.perf_counter() - t0
        rows = []
        for k in k_values:
            probs = iqft_probabilities(state3, m, k)
            if k is None:
                exact[a] = probs
            rows.append(probs)
        full = rows[-1]
        res = {
            "r": r,
            "t_state3": t_state,
            "p1": [p_single(p, a, r) for p in rows],
            "tvd": [tvd(p, full) for p in rows],
            "peaks": [peaks_kept(p, r) for p in rows],
            "p_peaks": [float(sum(p[round(s * M / r) % M] for s in range(r))) for p in rows],
        }
        out["bases"][a] = res
        np.save(RESULTS / f"task2_exact_a{a}.npy", full)
        print(f"a={a} r={r}: P1 {np.round(res['p1'], 3).tolist()}")
        print(f"         TVD {[f'{v:.1e}' for v in res['tvd']]}  peaks {res['peaks']}")

    # minimal k_max: P1 within 1 % of the full QFT and the r peaks in place, for every base
    def good(i: int) -> bool:
        return all(
            out["bases"][a]["peaks"][i] and out["bases"][a]["p1"][i] >= 0.99 * out["bases"][a]["p1"][-1] for a in BASES
        )

    k_star = next(out["k"][i] for i in range(len(k_values)) if all(good(j) for j in range(i, len(k_values))))
    out["k_star"] = k_star
    cx = [iqft_block(m, k).count_ops().get("cx", 0) for k in k_values]
    depth = [iqft_block(m, k).depth() for k in k_values]
    out["iqft_cx"], out["iqft_depth"] = cx, depth
    out["cp"] = [rotation_count(m, k) for k in k_values]

    # table: k_max, CP gates, CX, depth, P1 per base, TVD for a = 4
    rows = []
    shown = [0, 1, 2, 3, 4, 5, 6, 8, 10, m - 1]
    for i, k in enumerate(out["k"]):
        if k not in shown:
            continue
        row = [str(k) + (" (повне)" if k == m - 1 else ""), str(out["cp"][i]), str(cx[i]), str(depth[i])]
        for a in BASES:
            b = out["bases"][a]
            row.append(tex.num(b["p1"][i], 3) + ("" if b["peaks"][i] else "$^{*}$"))
        row.append(f"${tex.sci(out['bases'][BASES[-1]]['tvd'][i], 1)}$" if i < len(k_values) - 1 else "0")
        rows.append(row)
    tex.write(
        "tab_task2b_aqft.tex",
        tex.tabular(
            "lrrrrrrr",
            ["$k_{\\max}$", "CP", "CX", "глибина", f"$P_1$, $a={BASES[0]}$", f"$P_1$, $a={BASES[1]}$", f"$P_1$, $a={BASES[2]}$", f"TVD, $a={BASES[2]}$"],
            rows,
        ),
        SCRIPT,
    )

    ps.setup()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(ps.WIDTH, 2.6))
    for idx, a in enumerate(BASES):
        b = out["bases"][a]
        ax1.plot(out["k"], b["p1"], marker=ps.MARKERS[idx], color=ps.SERIES[idx], label=f"$a={a}$, $r={b['r']}$")
        tv = np.maximum(b["tvd"][:-1], 1e-12)
        ax2.semilogy(out["k"][:-1], tv, marker=ps.MARKERS[idx], color=ps.SERIES[idx], label=f"$a={a}$")
    bound = [min(2.0, m * np.pi / 2**k) for k in out["k"][:-1]]
    ax2.semilogy(out["k"][:-1], bound, color=ps.MUTED, ls="--", label="$m\\pi/2^{k_{\\max}}$")
    for ax in (ax1, ax2):
        ax.axvline(k_star, color=ps.INK2, lw=0.8, ls=":")
        ax.set_xlabel("$k_{\\max}$")
    ax1.set_ylabel("$P_1$ (порядок з одного вимірювання)")
    ax1.yaxis.set_major_formatter(ps.comma(2))
    ax1.legend(loc="lower right")
    ax2.set_ylabel("TVD до повного QFT")
    ax2.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES / "task2b_aqft.pdf")
    plt.close(fig)

    values_tex.update({"TtwoKstar": str(k_star), "TtwoKtheory": str(int(np.log2(m)) + 2)})
    for idx, a in enumerate(BASES):
        values_tex[f"TtwoPfull{'abc'[idx]}"] = tex.num(out["bases"][a]["p1"][-1], 3)
        values_tex[f"TtwoPstar{'abc'[idx]}"] = tex.num(out["bases"][a]["p1"][out["k"].index(k_star)], 3)
        values_tex[f"TtwoPzero{'abc'[idx]}"] = tex.num(out["bases"][a]["p1"][0], 3)
    return out


# ---------------------------------------------------------------- task 2a


def part_a(values_tex: dict, k_star: int) -> dict:
    out = {}
    exact = {a: np.load(RESULTS / f"task2_exact_a{a}.npy") for a in BASES}
    for idx, a in enumerate(BASES):
        r = classical_order(a, N)
        res = {}
        for label, k in (("full", None), ("aqft", k_star)):
            qc = semiclassical_circuit(N, a, k_max=k)
            assert qc.num_qubits == n + 1 and qc.metadata["a"] == a
            t0 = time.perf_counter()
            values = sample(qc, shots=SHOTS)
            t_sim = time.perf_counter() - t0
            freq = np.bincount(values, minlength=M) / len(values)
            r_found, used, _ = recover_order(values, m, N, a)
            # sampling-noise reference: the same number of samples from the exact distribution
            ref = np.random.default_rng(1).choice(M, size=SHOTS, p=exact[a] / exact[a].sum())
            res[label] = {
                "t_sim": t_sim,
                "tvd": tvd(freq, exact[a]),
                "tvd_ref": tvd(np.bincount(ref, minlength=M) / SHOTS, exact[a]),
                "r": r_found,
                "used": used,
            }
            if label == "full":
                res["freq"] = freq
        print(f"a={a}: semiclassical r={res['full']['r']} TVD={res['full']['tvd']:.4f} (ref {res['full']['tvd_ref']:.4f}) "
              f"t={res['full']['t_sim']:.2f}s; AQFT({k_star}) TVD={res['aqft']['tvd']:.4f}")
        out[a] = res
        values_tex[f"TtwoSc{'abc'[idx]}R"] = str(res["full"]["r"])
        values_tex[f"TtwoSc{'abc'[idx]}Tvd"] = tex.num(res["full"]["tvd"], 3)
        values_tex[f"TtwoSc{'abc'[idx]}Ref"] = tex.num(res["full"]["tvd_ref"], 3)
        values_tex[f"TtwoSc{'abc'[idx]}Time"] = tex.num(res["full"]["t_sim"], 2)

    # figure: exact distribution of the 3n circuit vs semiclassical frequencies (a = 4)
    a = BASES[-1]
    ps.setup()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(ps.WIDTH, 2.5), gridspec_kw={"width_ratios": [2, 1]})
    ax1.vlines(np.arange(M), 0, exact[a], color=ps.BLUE, lw=0.7, label="3$n$ кубітів, точні $P(y)$")
    ax1.plot(np.nonzero(out[a]["freq"])[0], out[a]["freq"][out[a]["freq"] > 0], ".", color=ps.ORANGE, ms=2.5,
             label=f"$n+1$ кубіт, частоти ({SHOTS} вим.)")
    ax1.set_xlabel("$y$")
    ax1.set_ylabel("$P(y)$")
    ax1.yaxis.set_major_formatter(ps.comma(2))
    ax1.legend(loc="upper right", fontsize=7.5)
    window = np.arange(2160, 2210)
    ax2.bar(window, out[a]["freq"][window], color=ps.ORANGE, width=0.8)
    ax2.plot(window, exact[a][window], "o", color=ps.BLUE, ms=2.5)
    ax2.set_xlabel("$y$ (пік $s=1$)")
    ax2.yaxis.set_major_formatter(ps.comma(3))
    fig.tight_layout()
    fig.savefig(FIGURES / "task2a_compare.pdf")
    plt.close(fig)

    small_N, small_a = SMALL
    fig = semiclassical_circuit(small_N, small_a, m=4, blocks=True).draw("mpl", fold=-1, scale=0.6)
    fig.savefig(FIGURES / "task2a_circuit.pdf", bbox_inches="tight")
    plt.close(fig)
    for o in out.values():
        o["full"].pop("freq", None)
        o.pop("freq", None)
    return out


# ---------------------------------------------------------------- task 2c


def part_c(values_tex: dict, k_star: int, t_standard: float | None) -> dict:
    a = BASES[-1]
    configs = [
        ("standard", None, f"Стандартна, QFT"),
        ("standard", k_star, f"Стандартна, AQFT($k_{{\\max}}={k_star}$)"),
        ("semiclassical", None, "Напівкласична, QFT"),
        ("semiclassical", k_star, f"Напівкласична, AQFT($k_{{\\max}}={k_star}$)"),
    ]
    rows, out = [], []
    for kind, k, title in configs:
        t0 = time.perf_counter()
        log = logical_counts(N, a, kind, k)
        dec = decomposed_counts(N, a, kind, k)
        t_count = time.perf_counter() - t0
        if kind == "standard":
            t_sim = t_standard
        else:
            t1 = time.perf_counter()
            sample(semiclassical_circuit(N, a, k_max=k), shots=SHOTS)
            t_sim = time.perf_counter() - t1
        print(f"{title}: logical {log} | decomposed {dec} | t_sim {t_sim} | counted in {t_count:.1f}s")
        out.append({"kind": kind, "k_max": k, "logical": log, "decomposed": dec, "t_sim": t_sim})
        rows.append(
            [
                title,
                str(log["qubits"]),
                str(log["oracles"]),
                str(log["two_qubit"]),
                str(log["measure"]) + ("/" + str(log["reset"]) if log["reset"] else ""),
                str(log["depth"]),
                tex.thousands(dec["gates"]),
                tex.thousands(dec["cx"]),
                tex.thousands(dec["depth"]),
                tex.num(t_sim, 2) if t_sim is not None else "--",
            ]
        )
    tex.write(
        "tab_task2c_resources.tex",
        tex.tabular(
            "lrrrrrrrrr",
            ["Схема", "Кубіти", "C-$U$", "2-куб.", "вим./reset", "глибина", "вентилі", "CX", "глибина", "$t$, с"],
            rows,
        ),
        SCRIPT,
    )
    base, best = out[0], out[-1]
    values_tex.update(
        {
            "TtwoCxStd": tex.thousands(base["decomposed"]["cx"]),
            "TtwoCxSemi": tex.thousands(best["decomposed"]["cx"]),
            "TtwoDepthStd": tex.thousands(base["decomposed"]["depth"]),
            "TtwoDepthSemi": tex.thousands(best["decomposed"]["depth"]),
            "TtwoQftCx": str(base["decomposed"]["cx"] - out[2]["decomposed"]["cx"]),
        }
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["a", "b", "c", "all"], default="all")
    args = ap.parse_args()
    ensure_dirs()
    values_path = RESULTS / "task2_values.json"
    values_tex = json.loads(values_path.read_text()) if values_path.exists() else {}
    state_path = RESULTS / "task2b.json"
    if args.part in ("b", "all"):
        out_b = part_b(values_tex)
        state_path.write_text(json.dumps(out_b, indent=2, default=str), encoding="utf-8")
    k_star = json.loads(state_path.read_text())["k_star"]
    if args.part in ("a", "all"):
        out_a = part_a(values_tex, k_star)
        (RESULTS / "task2a.json").write_text(json.dumps(out_a, indent=2, default=str), encoding="utf-8")
    if args.part in ("c", "all"):
        t1 = RESULTS / "task1c.json"
        t_standard = json.loads(t1.read_text())[str(BASES[-1])]["t_sim"] if t1.exists() else None
        out_c = part_c(values_tex, k_star, t_standard)
        (RESULTS / "task2c.json").write_text(json.dumps(out_c, indent=2, default=str), encoding="utf-8")
    values_path.write_text(json.dumps(values_tex, indent=2), encoding="utf-8")
    tex.write("task2_values.tex", tex.macros(values_tex), SCRIPT)


if __name__ == "__main__":
    main()
