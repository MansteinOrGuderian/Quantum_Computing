"""Shor's algorithm end to end: quantum order finding + classical post-processing."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from math import gcd

import numpy as np
from number_theory import (
    FactorResult,
    PhaseAnalysis,
    analyse_outcome,
    factor_from_order,
    lcm,
    modpow,
    reduce_to_order,
)
from shor_circuits import order_finding_circuit, semiclassical_circuit
from simulation import SEED, sample

BUILDERS = {"standard": order_finding_circuit, "semiclassical": semiclassical_circuit}


def recover_order(values: list[int], m: int, N: int, a: int) -> tuple[int | None, int, list[PhaseAnalysis]]:
    """Process measured values one by one until the order is verified.

    Each value gives convergent denominators; a value alone succeeds when one
    of them satisfies a^q = 1. Otherwise the lcm of the denominators seen so far
    is tried (it fixes the case gcd(s, r) > 1). Returns (r or None, number of
    values used, their analyses).
    """
    analyses = []
    acc = 1
    for used, y in enumerate(values, start=1):
        x = analyse_outcome(y, m, N, a)
        analyses.append(x)
        if x.order is not None:
            return x.order, used, analyses
        if x.denominator is None or x.denominator == 1:
            continue
        acc = lcm(acc, x.denominator)
        if acc >= N:  # inconsistent denominators (a bad sample): restart the lcm
            acc = x.denominator
        if modpow(a, acc, N) == 1:
            return reduce_to_order(a, acc, N), used, analyses
    return None, len(values), analyses


@dataclass
class OrderFindingRun:
    N: int
    a: int
    kind: str
    m: int
    num_qubits: int
    shots: int
    values: list[int]  # measured y, in shot order
    r: int | None
    used: int  # shots needed by recover_order
    result: FactorResult
    t_build: float
    t_sim: float
    analyses: list[PhaseAnalysis] = field(repr=False, default_factory=list)


def run_order_finding(
    N: int,
    a: int,
    kind: str = "standard",
    shots: int = 64,
    k_max: int | None = None,
    oracle: str = "matrix",
    seed: int | None = SEED,
) -> OrderFindingRun:
    t0 = time.perf_counter()
    qc = BUILDERS[kind](N, a, k_max=k_max, oracle=oracle)
    t_build = time.perf_counter() - t0
    assert qc.metadata["N"] == N and qc.metadata["a"] == a  # the circuit belongs to this (N, a)
    t0 = time.perf_counter()
    values = sample(qc, shots=shots, seed=seed)
    t_sim = time.perf_counter() - t0
    m = qc.metadata["m"]
    r, used, analyses = recover_order(values, m, N, a)
    return OrderFindingRun(
        N, a, kind, m, qc.num_qubits, shots, values, r, used, factor_from_order(N, a, r), t_build, t_sim, analyses
    )


@dataclass
class ShorAttempt:
    a: int
    r: int | None
    reason: str
    shots_used: int
    t_build: float
    t_sim: float


def shor(
    N: int,
    kind: str = "standard",
    shots: int = 16,
    max_attempts: int = 10,
    oracle: str = "matrix",
    seed: int = SEED,
) -> tuple[tuple[int, int] | None, list[ShorAttempt]]:
    """Full randomized algorithm: random base a, order finding, gcd step, retry.

    Bases with gcd(a, N) > 1 would factor N classically; they are skipped so
    that every attempt measures the quantum part.
    """
    rng = np.random.default_rng(seed)
    attempts = []
    tried = set()
    while len(attempts) < max_attempts and len(tried) < N - 3:
        a = int(rng.integers(2, N - 1))
        if a in tried or gcd(a, N) != 1:
            tried.add(a)
            continue
        tried.add(a)
        run = run_order_finding(N, a, kind, shots=shots, oracle=oracle, seed=int(rng.integers(2**31)))
        attempts.append(ShorAttempt(a, run.r, run.result.reason, run.used, run.t_build, run.t_sim))
        if run.result.factors:
            return run.result.factors, attempts
    return None, attempts
