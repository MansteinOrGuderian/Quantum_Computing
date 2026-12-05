"""Task 3: figures, tables and LaTeX values from the scaling measurements.

Run from lab1/:  python code/task3_plot.py --label m1pro
Input:  results/task3_<mode>_<label>.csv, results/task3_machine_<label>.json
Output: LaTeX/figures/task3_time.pdf, LaTeX/figures/task3_memory.pdf,
        LaTeX/tab_task3.tex, LaTeX/task3_values.tex
"""

from __future__ import annotations

import argparse
import csv
import json

import matplotlib.pyplot as plt
import numpy as np
import plotstyle as ps
from matplotlib.ticker import MaxNLocator
import tex
from simulation import FIGURES, RESULTS
from task3_scaling import MODES

SCRIPT = "task3_plot.py"
TITLES = {
    "standard": "стандартна, $3n$ кубітів",
    "semiclassical": "напівкласична, $n+1$, матриці",
    "semiclassical-mcx": "напівкласична, $n+1$, MCX",
}
SHORT = {
    "standard": "стандартна",
    "semiclassical": "напівкл., матриці",
    "semiclassical-mcx": "напівкл., MCX",
}
LIMIT_S = 900.0  # "acceptable time": 15 minutes for the whole factorisation


def load(mode: str, label: str) -> list[dict]:
    path = RESULTS / f"task3_{mode}_{label}.csv"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def ok_rows(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["status"] == "ok" and float(r["t_total_s"]) <= LIMIT_S]


def growth_per_bit(ts: list[float]) -> float:
    """How many times one attempt gets slower for the last extra bit of N."""
    return ts[-1] / ts[-2] if len(ts) >= 2 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", default="local")
    args = ap.parse_args()
    info = json.loads((RESULTS / f"task3_machine_{args.label}.json").read_text())
    data = {mode: load(mode, args.label) for mode in MODES}

    ps.setup()
    values = {
        "TtMachine": f"{info['cpu']}, {info['cores_logical']} ядер, {info['ram_total_gb']:.0f} ГБ ОЗП, macOS",
        "TtPython": info["python"],
        "TtQiskit": info["qiskit"],
        "TtAer": info["qiskit_aer"],
    }

    # time per attempt (one order-finding circuit) and whole factorisation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(ps.WIDTH, 2.7))
    for idx, (mode, rows) in enumerate(data.items()):
        good = [r for r in rows if r["status"] in ("ok", "not_factored")]
        if not good:
            continue
        ns = [int(r["n"]) for r in good]
        ta = [float(r["t_attempt_s"]) for r in good]
        tt = [float(r["t_total_s"]) for r in good]
        style = dict(color=ps.SERIES[idx], marker=ps.MARKERS[idx], label=TITLES[mode])
        ax1.semilogy(ns, ta, **style)
        ax2.semilogy(ns, tt, **style)
        stop = [r for r in rows if r["status"] in ("timeout", "memory", "error")]
        for r in stop:
            y = LIMIT_S if r["status"] == "timeout" else max(tt)
            ax2.plot(int(r["n"]), y, "x", color=ps.SERIES[idx], ms=7, mew=1.5)
        key = "abc"[idx]
        okr = ok_rows(rows)
        values[f"TtGrowth{key}"] = tex.num(growth_per_bit(ta), 1)
        if okr:
            last = okr[-1]
            values[f"TtNmax{key}"] = last["n"]
            values[f"TtNmaxN{key}"] = tex.thousands(int(last["N"]))
            values[f"TtQmax{key}"] = last["qubits"]
            values[f"TtTimeMax{key}"] = tex.num(float(last["t_total_s"]), 1)
            values[f"TtAttemptMax{key}"] = tex.num(float(last["t_attempt_s"]), 2)
            values[f"TtMemMax{key}"] = tex.num(float(last["rss_peak_mb"]), 0)
            values[f"TtGatesMax{key}"] = tex.thousands(int(last["gates"]))
        if stop:
            values[f"TtStop{key}"] = {"timeout": "перевищення 15 хв", "memory": "нестача пам'яті",
                                      "error": "помилка"}[stop[0]["status"]]
            values[f"TtStopN{key}"] = stop[0]["n"]
    nmax = {mode: max((int(r["n"]) for r in ok_rows(rows)), default=0) for mode, rows in data.items()}
    values["TtGain"] = str(max(nmax["semiclassical"], nmax["semiclassical-mcx"]) - nmax["standard"])
    ax2.axhline(LIMIT_S, color=ps.MUTED, ls="--", lw=0.8)
    ax2.text(4.1, LIMIT_S * 1.25, "15 хв", color=ps.INK2, fontsize=7.5)
    ax1.set_title("одна спроба (побудова + моделювання)")
    ax2.set_title("повна факторизація (усі спроби)")
    for ax in (ax1, ax2):
        ax.set_xlabel("$n$ (біт у $N$)")
        ax.set_ylabel("час, с")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "task3_time.pdf")
    plt.close(fig)

    # peak memory with the theoretical sizes
    fig, ax = plt.subplots(figsize=(ps.WIDTH * 0.62, 2.8))
    nn = np.arange(4, 17)
    for idx, (mode, rows) in enumerate(data.items()):
        good = [r for r in rows if r["status"] in ("ok", "not_factored")]
        if not good:
            continue
        ns = [int(r["n"]) for r in good]
        mem = [float(r["rss_peak_mb"]) for r in good]
        ax.semilogy(ns, mem, color=ps.SERIES[idx], marker=ps.MARKERS[idx], label=TITLES[mode])
    ax.semilogy(nn[nn <= 10], 16 * 2.0 ** (3 * nn[nn <= 10]) / 2**20, color=ps.SERIES[0], ls=":", lw=1,
                label="вектор стану $16\\cdot 2^{3n}$ Б")
    ax.semilogy(nn[nn <= 12], 2 * nn[nn <= 12] * 16 * 4.0 ** (nn[nn <= 12] + 1) / 2**20, color=ps.SERIES[1], ls=":", lw=1,
                label="матриці $2n\\cdot 16\\cdot 4^{n+1}$ Б")
    ax.set_xlabel("$n$ (біт у $N$)")
    ax.set_ylabel("пікова пам'ять процесу, МБ")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylim(30, 4e4)
    ax.legend(loc="upper left", fontsize=6.8)
    fig.tight_layout()
    fig.savefig(FIGURES / "task3_memory.pdf")
    plt.close(fig)

    # one table: rows (mode, n)
    rows_tex = []
    for mode, rows in data.items():
        first = True
        for r in rows:
            status = r["status"]
            if status in ("ok", "not_factored"):
                fac = r["factors"].replace("x", "\\cdot") if r["factors"] else "---"
                cells = [r["n"], r["N"], r["qubits"], tex.thousands(int(r["gates"])), r["attempts"],
                         tex.num(float(r["t_attempt_s"]), 2), tex.num(float(r["t_total_s"]), 2),
                         tex.num(float(r["rss_peak_mb"]), 0), f"${fac}$"]
            else:
                note = {"timeout": "перервано після 900 с", "memory": "оцінка пам'яті $>60\\%$ ОЗП",
                        "error": "помилка"}[status]
                cells = [r["n"], r["N"], r["qubits"], f"\\multicolumn{{6}}{{l}}{{{note}}}"]
            rows_tex.append([SHORT[mode] if first else ""] + cells)
            first = False
        rows_tex.append(["\\midrule"])
    body = tex.tabular(
        "llrrrrrrrl",
        ["Схема", "$n$", "$N$", "кубіти", "вентилі", "спроб", "$t_{1}$, с", "$t$, с", "МБ", "множники"],
        [r for r in rows_tex[:-1]],
    ).replace("    \\midrule \\\\", "    \\midrule")
    tex.write("tab_task3.tex", body, SCRIPT)
    tex.write("task3_values.tex", tex.macros(values), SCRIPT)
    print(json.dumps(values, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
