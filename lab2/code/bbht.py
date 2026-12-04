"""BBHT search for an unknown number of solutions (own implementation).

Boyer, Brassard, Hoyer, Tapp (1998): m <- 1; repeat { draw j uniformly from
{0, ..., ceil(m)-1}; apply j Grover iterations to H^n|0>; measure x; check
f(x) classically; on failure m <- min(lambda*m, sqrt(N)) }.
Library usage: AerSimulator (single-shot runs and probability snapshots for
large statistics), transpile.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from grover import grover_circuit, grover_iteration, prepare, to_x_order, x_label
from oracles import Oracle, Predicate, build_oracle
from qiskit import transpile
from qiskit_aer import AerSimulator


# ----------------------------------------------------------------- samplers
class CircuitSampler:
    """Runs the circuit with j iterations and returns one measured string."""

    def __init__(self, oracle: Oracle):
        self.oracle = oracle
        self.backend = AerSimulator(method="statevector")
        self._cache: dict[int, object] = {}

    def sample(self, j: int, rng: np.random.Generator) -> str:
        if j not in self._cache:
            self._cache[j] = transpile(
                grover_circuit(self.oracle, j), self.backend, optimization_level=0
            )
        seed = int(rng.integers(2**31 - 1))
        counts = (
            self.backend.run(self._cache[j], shots=1, seed_simulator=seed)
            .result()
            .get_counts()
        )
        return to_x_order(next(iter(counts)))


class ExactSampler:
    """Same output distribution, precomputed exactly: one Aer statevector run of
    G^j |s> with a probability snapshot after every iteration j = 0..j_max."""

    def __init__(self, oracle: Oracle, j_max: int):
        self.n = oracle.n
        qc = prepare(oracle)
        G = grover_iteration(oracle)
        for j in range(j_max + 1):
            qc.save_probabilities(qubits=list(range(self.n)), label=f"p{j}")
            if j < j_max:
                qc.compose(G, inplace=True)
        backend = AerSimulator(method="statevector")
        data = backend.run(transpile(qc, backend, optimization_level=0)).result().data()
        self.cdf = [np.cumsum(np.asarray(data[f"p{j}"])) for j in range(j_max + 1)]

    def sample(self, j: int, rng: np.random.Generator) -> str:
        cdf = self.cdf[j]
        idx = min(
            int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right")),
            len(cdf) - 1,
        )
        return x_label(idx, self.n)


# --------------------------------------------------------------------- BBHT
@dataclass
class BBHTResult:
    x: str | None  # found solution (x1..xn) or None
    iterations: int  # Grover iterations = quantum oracle queries
    rounds: int  # measurements = classical checks of f(x)
    log: list = field(default_factory=list)


def bbht(
    sampler,
    check,
    N: int,
    lam: float = 6 / 5,
    rng: np.random.Generator | None = None,
    stop_after_cap: int | None = None,
    record: bool = False,
) -> BBHTResult:
    """One BBHT run. With stop_after_cap = r the run gives up after r failed
    rounds at the cap m = sqrt(N) (if a solution exists, each such round
    succeeds with probability >= 1/4, so a miss has probability <= (3/4)^r)."""
    rng = rng or np.random.default_rng()
    m, cap = 1.0, math.sqrt(N)
    iters = rounds = cap_rounds = 0
    log = []
    while True:
        at_cap = m >= cap
        j = int(rng.integers(0, math.ceil(m)))  # uniform over 0 <= j < m
        x = sampler.sample(j, rng)
        iters += j
        rounds += 1
        ok = bool(check(x))
        if record:
            log.append(
                {
                    "round": rounds,
                    "m": round(m, 4),
                    "j": j,
                    "x": x,
                    "ok": ok,
                    "iterations": iters,
                }
            )
        if ok:
            return BBHTResult(x, iters, rounds, log)
        if at_cap:
            cap_rounds += 1
            if stop_after_cap is not None and cap_rounds >= stop_after_cap:
                return BBHTResult(None, iters, rounds, log)
        m = min(lam * m, cap)


def rounds_for_confidence(delta: float) -> int:
    """r with (3/4)^r <= delta."""
    return math.ceil(math.log(delta) / math.log(3 / 4))


def find_all(
    pred: Predicate,
    lam: float = 6 / 5,
    delta: float = 1e-3,
    rng: np.random.Generator | None = None,
    mode: str = "ancilla",
):
    """Find every solution without knowing M: after each success the found
    string is excluded from the oracle (x != s is an OR clause) and BBHT is
    restarted; the procedure stops when BBHT gives up (miss prob. <= delta)."""
    rng = rng or np.random.default_rng()
    r = rounds_for_confidence(delta)
    found, stages = [], []
    while True:
        p = pred.excluding(found)
        oracle = build_oracle(p, mode)
        res = bbht(
            CircuitSampler(oracle),
            p.value_str,
            2**pred.n,
            lam,
            rng,
            stop_after_cap=r,
            record=True,
        )
        stages.append(
            {
                "excluded": list(found),
                "qubits": oracle.circuit.num_qubits,
                "result": res,
            }
        )
        if res.x is None:
            return found, stages, r
        found.append(res.x)


# ------------------------------------------------------- exact expectation
def expected_cost(
    N: int, M: int, lam: float = 6 / 5, tol: float = 1e-14
) -> tuple[float, float]:
    """Exact E[iterations] and E[rounds] of BBHT from Lemma 2 of BBHT:
    with j uniform over k = ceil(m) values the success probability is
    P = 1/2 - sin(4 k theta) / (4 k sin 2 theta), and E[j] = (k - 1)/2."""
    th = math.asin(math.sqrt(M / N))
    m, cap, reach, e_it, e_rd = 1.0, math.sqrt(N), 1.0, 0.0, 0.0
    while reach > tol:
        k = math.ceil(m)
        p = 0.5 - math.sin(4 * k * th) / (4 * k * math.sin(2 * th))
        e_it += reach * (k - 1) / 2
        e_rd += reach
        reach *= 1 - p
        m = min(lam * m, cap)
    return e_it, e_rd


# ------------------------------------------------------------ upper bounds
def m0(N: int, M: int) -> float:
    """m0 = 1/sin(2 theta), sin^2(theta) = M/N."""
    th = math.asin(math.sqrt(M / N))
    return 1 / math.sin(2 * th)


def bound_bbht(N: int, M: int, lam: float) -> float:
    """E[iterations] < m0 (lam/(2(lam-1)) + 2 lam/(4-3 lam)),  1 < lam < 4/3."""
    if not 1 < lam < 4 / 3:
        return math.inf
    return m0(N, M) * (lam / (2 * (lam - 1)) + 2 * lam / (4 - 3 * lam))


def bound_refined(N: int, M: int, lam: float) -> float:
    """E[iterations] < m0 (lam/(2(lam-1)) + ceil(log_lam 2) + max(8 lam/(8-5 lam), 4)),
    valid for 1 < lam <= 4/3 (see the bonus chapter)."""
    if not 1 < lam <= 4 / 3 + 1e-12:
        return math.inf
    c = (
        lam / (2 * (lam - 1))
        + math.ceil(math.log(2) / math.log(lam) - 1e-12)
        + max(8 * lam / (8 - 5 * lam), 4)
    )
    return m0(N, M) * c
