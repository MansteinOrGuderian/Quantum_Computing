"""Task 3: figures, LaTeX table and fitted slope from a scaling CSV.

Run from the project root:
    python code/task3_plot.py --label my_pc
Reads  results/task3_scaling_<label>.csv and results/task3_machine_<label>.json;
writes LaTeX/figures/task3_time.pdf, LaTeX/figures/task3_memory.pdf,
LaTeX/tab_task3.tex, LaTeX/task3_values.tex.
"""

from __future__ import annotations

import argparse
import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from plotstyle import BLUE, INK2, MUTED, ORANGE, WIDTH, comma, setup
from simulation import FIGURES, RESULTS, ROOT

NUM = (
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
)


def load(label: str):
    rows, stop = [], None
    with open(
        RESULTS / f"task3_scaling_{label}.csv", newline="", encoding="utf-8"
    ) as fh:
        for r in csv.DictReader(fh):
            if r["status"] != "ok":
                stop = r
                continue
            rows.append({k: (float(v) if k in NUM else v) for k, v in r.items()})
    info = json.loads(
        (RESULTS / f"task3_machine_{label}.json").read_text(encoding="utf-8")
    )
    return rows, stop, info


def fit_slope(rows: list[dict]) -> tuple[float, float, list[int]]:
    """Least squares log2 t = a n + b over runs that last at least 1 s."""
    pts = [r for r in rows if r["t_sim_s"] >= 1.0]
    if len(pts) < 3:
        pts = rows[-4:]
    n = np.array([r["n"] for r in pts])
    a, b = np.polyfit(n, np.log2([r["t_sim_s"] for r in pts]), 1)
    return float(a), float(b), [int(v) for v in n]


def tex_num(v: float, digits: int = 3) -> str:
    s = f"{v:.{digits}g}" if v < 1000 else f"{v:.0f}"
    if "e" in s:
        s = f"{v:.{digits}f}"
    return s.replace(".", "{,}")


def tex_escape(text: str) -> str:
    for a, b in (
        ("\\", r"\textbackslash{}"),
        ("_", r"\_"),
        ("%", r"\%"),
        ("&", r"\&"),
        ("#", r"\#"),
        ("$", r"\$"),
    ):
        text = text.replace(a, b)
    return text


def grouped(v: int) -> str:
    return f"{v:,}".replace(",", r"\,")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="local")
    ap.add_argument(
        "--machine-desc", default=None, help="text for the report, e.g. CPU and RAM"
    )
    args = ap.parse_args()
    rows, stop, info = load(args.label)
    a, b, fit_n = fit_slope(rows)
    n = np.array([r["n"] for r in rows])
    t = np.array([r["t_sim_s"] for r in rows])
    hard = info.get("hard_limit_s", 900)
    ok = [r for r in rows if r["t_search_s"] <= hard]
    n_max = int(ok[-1]["n"])
    last = rows[-1]

    setup()
    # ------------------------------------------------------------ time figure
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 2.7))
    a1.plot(
        n,
        t,
        "o-",
        color=BLUE,
        markersize=4.5,
        markeredgecolor="white",
        markeredgewidth=0.6,
        label="симуляція (Aer)",
    )
    for lim, txt in ((600, "10 хв"), (900, "15 хв")):
        if t.max() > 0.3 * lim:
            a1.axhline(lim, color=MUTED, linewidth=0.9)
            a1.text(n[0], lim, txt, fontsize=7.5, color=INK2, va="bottom")
    a1.set_xlabel("кількість кубітів n")
    a1.set_ylabel("час, с")
    a1.yaxis.set_major_formatter(comma())
    a1.set_title("Лінійна шкала", loc="left")

    a2.plot(
        n,
        t,
        "o",
        color=BLUE,
        markersize=4.5,
        markeredgecolor="white",
        markeredgewidth=0.6,
        label="вимірювання",
        zorder=3,
    )
    nf = np.linspace(min(fit_n), n.max(), 50)
    a2.plot(
        nf,
        2 ** (a * nf + b),
        color=ORANGE,
        linewidth=1.4,
        label=f"апроксимація $\\propto 2^{{{a:.2f}n}}$".replace(".", "{,}"),
    )
    ref = last["t_sim_s"] * 2 ** (1.5 * (n - last["n"]))
    a2.plot(n, ref, color=INK2, linewidth=1.1, label=r"теорія $\propto 2^{1{,}5n}$")
    refn = last["t_sim_s"] * (n / last["n"]) * 2 ** (1.5 * (n - last["n"]))
    a2.plot(n, refn, color=MUTED, linewidth=1.1, label=r"$\propto n\cdot 2^{1{,}5n}$")
    a2.set_yscale("log", base=10)
    a2.set_ylim(max(t.min() / 3, 1e-3), t.max() * 3)
    a2.set_xlabel("кількість кубітів n")
    a2.set_ylabel("час, с")
    a2.legend(loc="upper left", fontsize=7.2)
    a2.set_title("Логарифмічна шкала", loc="left")
    fig.tight_layout()
    fig.savefig(FIGURES / "task3_time.pdf")
    plt.close(fig)

    # ---------------------------------------------------------- memory figure
    peak = np.array([r["rss_peak_mb"] for r in rows])
    base = np.array([r["rss_base_mb"] for r in rows])
    sv = np.array([r["statevector_mb"] for r in rows])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 2.7))
    a1.plot(
        n,
        peak,
        "o-",
        color=BLUE,
        markersize=4.5,
        markeredgecolor="white",
        markeredgewidth=0.6,
        label="пікова пам'ять процесу",
    )
    a1.plot(n, base, color=MUTED, linewidth=1.1, label="база: Python + Qiskit")
    a1.set_xlabel("кількість кубітів n")
    a1.set_ylabel("пам'ять, МБ")
    a1.yaxis.set_major_formatter(comma())
    a1.legend(loc="upper left", fontsize=7.2)
    a1.set_title("Лінійна шкала", loc="left")
    gates = np.array([r["gates"] for r in rows])
    inc = peak - base
    big = n >= max(n.max() - 6, n.min())
    kb_per_gate = float(
        np.median((inc[big] - sv[big]) / gates[big]) * 1024
    )  # KiB per instruction
    model = sv + kb_per_gate / 1024 * gates
    a2.plot(
        n,
        inc,
        "o",
        color=BLUE,
        markersize=4.5,
        markeredgecolor="white",
        markeredgewidth=0.6,
        label="приріст над базою",
        zorder=3,
    )
    a2.plot(n, sv, color=INK2, linewidth=1.1, label=r"вектор стану $16\cdot 2^{n+1}$ Б")
    a2.plot(
        n,
        model,
        color=ORANGE,
        linewidth=1.2,
        label=f"вектор стану + {kb_per_gate:.1f} КБ $\\times$ вентилі".replace(
            ".", ","
        ),
    )
    a2.set_yscale("log", base=10)
    a2.set_xlabel("кількість кубітів n")
    a2.set_ylabel("пам'ять, МБ")
    a2.legend(loc="lower right", fontsize=7.2)
    a2.set_title("Логарифмічна шкала", loc="left")
    fig.tight_layout()
    fig.savefig(FIGURES / "task3_memory.pdf")
    plt.close(fig)

    # ------------------------------------------------------------ LaTeX table
    lines = [
        "% generated by code/task3_plot.py",
        r"\begin{tabular}{rrrrrrr}",
        r"\toprule",
        r"$n$ & $N=2^n$ & Кубіти & $R$ & Час симуляції, с & Пікова пам'ять, МБ & $P_{\mathrm{succ}}$ \\",
        r"\midrule",
    ]
    lines.extend(
        f"{int(r['n'])} & {grouped(int(r['N']))} & {int(r['qubits'])} & {int(r['iterations'])} & "
        f"{tex_num(r['t_sim_s'])} & {tex_num(r['rss_peak_mb'], 4)} & "
        f"{r['p_success']:.4f}".replace(".", "{,}")
        + r" \\"
        for r in rows
    )
    if stop is not None:
        lines.append(
            f"{stop['n']} & {grouped(int(float(stop['N'])))} & \\multicolumn{{5}}{{l}}"
            f"{{перевищено ліміт часу ({float(stop['t_process_s']):.0f} с)}} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (ROOT / "LaTeX" / "tab_task3.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    desc = args.machine_desc or (
        f"{info['processor']}, {info['cores_physical']} фіз. / "
        f"{info['cores_logical']} лог. ядер, {info['ram_total_gb']} ГБ ОЗП, "
        f"{info['platform']}"
    )
    nm_row = next(r for r in rows if int(r["n"]) == n_max)
    # extrapolation: when would memory exceed the RAM, and how long would that run take?
    ram_mb = info["ram_total_gb"] * 1024
    g_last = last["gates"] / (
        last["n"] * 2 ** (last["n"] / 2)
    )  # gates ~ g * n * 2^(n/2)
    n_mem = int(last["n"])
    while True:
        n_mem += 1
        mem = (
            base.mean()
            + 16 * 2 ** (n_mem + 1) / 2**20
            + kb_per_gate / 1024 * g_last * n_mem * 2 ** (n_mem / 2)
        )
        if mem > ram_mb:
            break
    days = 2 ** (a * n_mem + b) / 86400
    vals = {
        "TtMachine": tex_escape(desc),
        "TtNmax": str(n_max),
        "TtNmaxN": grouped(2**n_max),
        "TtTimeNmax": tex_num(nm_row["t_search_s"]),
        "TtMemNmax": tex_num(nm_row["rss_peak_mb"], 4),
        "TtSlope": f"{a:.2f}".replace(".", "{,}"),
        "TtFitFrom": str(min(fit_n)),
        "TtFitTo": str(max(fit_n)),
        "TtPython": info["python"],
        "TtLastN": str(int(last["n"])),
        "TtGatesNmax": grouped(int(nm_row["gates"])),
        "TtSvNmax": tex_num(nm_row["statevector_mb"], 4),
        "TtIncNmax": tex_num(nm_row["rss_peak_mb"] - nm_row["rss_base_mb"], 4),
        "TtKbPerGate": f"{kb_per_gate:.1f}".replace(".", "{,}"),
        "TtRam": f"{info['ram_total_gb']:.1f}".replace(".", "{,}"),
        "TtNmem": str(n_mem),
        "TtDaysNmem": f"{days:.0f}"
        if days >= 10
        else f"{days:.1f}".replace(".", "{,}"),
    }
    tex = ["% generated by code/task3_plot.py"] + [
        f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in vals.items()
    ]
    (ROOT / "LaTeX" / "task3_values.tex").write_text(
        "\n".join(tex) + "\n", encoding="utf-8"
    )
    print(
        f"slope a = {a:.3f} (theory 1.5) on n = {fit_n}; n_max = {n_max}; machine: {desc}"
    )
    print(
        f"memory: {kb_per_gate:.2f} KiB per instruction; RAM exceeded at n = {n_mem} "
        f"(time ~ {days:.1f} days by the fit)"
    )


if __name__ == "__main__":
    main()
