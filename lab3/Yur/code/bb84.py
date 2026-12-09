"""BB84 protocol model in Qiskit.

Every transmitted qubit is its own circuit: one qubit, or two for the CNOT attack.
Rounds with identical circuits (same bit, bases, Eve's action and channel noise)
are executed together as one Aer job whose number of shots equals the number of
such rounds; each shot is an independent run of that circuit.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import count

import numpy as np
from common import THRESHOLD
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit_aer.primitives import SamplerV2

RECT, DIAG = 0, 1  # B+ = {|0>, |1>},  Bx = {|+>, |->}
NO_EVE, INTERCEPT, CNOT = "none", "intercept", "cnot"
STATE = {(0, RECT): "|0>", (1, RECT): "|1>", (0, DIAG): "|+>", (1, DIAG): "|->"}


def parse_bases(s: str) -> np.ndarray:
    """'x+x+' -> [1, 0, 1, 0]."""
    return np.array([DIAG if ch == "x" else RECT for ch in s], dtype=np.int8)


def parse_bits(s: str) -> np.ndarray:
    return np.array([int(ch) for ch in s], dtype=np.int8)


# ------------------------------------------------------------------ circuits
def prepare(qc: QuantumCircuit, qubit, bit: int, basis: int) -> None:
    """Alice: X encodes bit 1, H switches B+ to Bx (|0>, |1> -> |+>, |->)."""
    if bit:
        qc.x(qubit)
    if basis == DIAG:
        qc.h(qubit)


def measure_in(qc: QuantumCircuit, qubit, basis: int, clbit) -> None:
    """Measurement in B+ (computational basis) or in Bx (H, then computational)."""
    if basis == DIAG:
        qc.h(qubit)
    qc.measure(qubit, clbit)


@cache
def round_circuit(
    bit: int,
    a_basis: int,
    b_basis: int,
    eve_basis: int | None = None,
    noise: bool = False,
) -> QuantumCircuit:
    """One transmitted qubit: Alice -> [Eve: intercept-resend] -> [noise X] -> Bob."""
    q = QuantumRegister(1, "q")
    eve = ClassicalRegister(1, "eve")
    bob = ClassicalRegister(1, "bob")
    qc = QuantumCircuit(q, bob) if eve_basis is None else QuantumCircuit(q, eve, bob)
    prepare(qc, q[0], bit, a_basis)
    qc.barrier(label="Аліса")
    if eve_basis is not None:
        measure_in(qc, q[0], eve_basis, eve[0])
        if eve_basis == DIAG:  # the collapsed qubit is resent in Eve's basis
            qc.h(q[0])
        qc.barrier(label="Єва")
    if noise:
        qc.x(q[0])
        qc.barrier(label="шум")
    measure_in(qc, q[0], b_basis, bob[0])
    return qc


@cache
def cnot_circuit(bit: int, a_basis: int, b_basis: int) -> QuantumCircuit:
    """CNOT attack: Alice's qubit controls a CNOT onto Eve's ancilla |0>_E; Bob
    measures his qubit, Eve reads her ancilla in B+ after the basis announcement."""
    q = QuantumRegister(1, "q")
    e = QuantumRegister(1, "e")
    bob = ClassicalRegister(1, "bob")
    eve = ClassicalRegister(1, "eve")
    qc = QuantumCircuit(q, e, bob, eve)
    prepare(qc, q[0], bit, a_basis)
    qc.barrier(label="Аліса")
    qc.cx(q[0], e[0])
    qc.barrier(label="Єва")
    measure_in(qc, q[0], b_basis, bob[0])
    qc.measure(e[0], eve[0])
    return qc


# -------------------------------------------------------- grouped execution
def _builder(attack: str) -> Callable[[int], QuantumCircuit]:
    """Circuit for a configuration code (bit, bases, Eve's state, noise)."""

    def build(code: int) -> QuantumCircuit:
        bit, a_basis, b_basis = code & 1, code >> 1 & 1, code >> 2 & 1
        if attack == CNOT:
            return cnot_circuit(bit, a_basis, b_basis)
        eve_state = code >> 3 & 3  # 0: not intercepted, 1: Eve in B+, 2: Eve in Bx
        eve_basis = None if eve_state == 0 else eve_state - 1
        return round_circuit(bit, a_basis, b_basis, eve_basis, bool(code >> 5 & 1))

    return build


def run_grouped(
    codes: np.ndarray, build: Callable[[int], QuantumCircuit], seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Run each distinct circuit once with shots = number of its rounds and scatter
    the per-shot results back. Returns Bob's and Eve's bits (-1: no such register)."""
    flat = codes.ravel()
    uniq, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)
    circuits = [build(int(c)) for c in uniq]
    pubs = [(qc, None, int(n)) for qc, n in zip(circuits, counts, strict=True)]
    result = SamplerV2(seed=seed).run(pubs).result()
    order = np.argsort(inverse, kind="stable")  # round indices grouped by circuit
    bounds = np.concatenate(([0], np.cumsum(counts)))
    bob = np.full(flat.shape, -1, dtype=np.int8)
    eve = np.full(flat.shape, -1, dtype=np.int8)
    for i, (qc, pub) in enumerate(zip(circuits, result, strict=True)):
        idx = order[bounds[i] : bounds[i + 1]]
        bob[idx] = pub.data["bob"].array[:, 0] & 1
        if any(c.name == "eve" for c in qc.cregs):
            eve[idx] = pub.data["eve"].array[:, 0] & 1
    return bob.reshape(codes.shape), eve.reshape(codes.shape)


# ---------------------------------------------------------------- sessions
@dataclass
class Rounds:
    """All rounds of several sessions; every array has shape (sessions, N)."""

    alice_bits: np.ndarray
    alice_bases: np.ndarray
    bob_bases: np.ndarray
    attacked: np.ndarray  # Eve acted on this qubit
    eve_bases: np.ndarray  # basis of Eve's measurement, -1 if none
    noise: np.ndarray  # X error in the channel (after Eve)
    bob_results: np.ndarray
    eve_results: np.ndarray  # -1 if Eve has no result
    attack: str


def transmit(
    alice_bits: np.ndarray,
    alice_bases: np.ndarray,
    bob_bases: np.ndarray,
    rng: np.random.Generator,
    aer_seed: int,
    *,
    attack: str = NO_EVE,
    p_eve: float = 0.0,
    q_noise: float = 0.0,
) -> Rounds:
    """Quantum part of BB84 for given choices of Alice and Bob."""
    shape = alice_bits.shape
    if attack == INTERCEPT:
        attacked = rng.random(shape) < p_eve
        eve_bases = np.where(attacked, rng.integers(0, 2, shape), -1)
    elif attack == CNOT:  # every qubit is attacked, the ancilla is read in B+
        attacked = np.ones(shape, dtype=bool)
        eve_bases = np.full(shape, RECT)
    else:
        attacked = np.zeros(shape, dtype=bool)
        eve_bases = np.full(shape, -1)
    noise = (rng.random(shape) < q_noise) if attack != CNOT else np.zeros(shape, bool)
    eve_state = np.where(attacked & (attack == INTERCEPT), eve_bases + 1, 0)
    codes = (
        alice_bits.astype(np.int16)
        | alice_bases.astype(np.int16) << 1
        | bob_bases.astype(np.int16) << 2
        | eve_state.astype(np.int16) << 3
        | noise.astype(np.int16) << 5
    )
    bob, eve = run_grouped(codes, _builder(attack), aer_seed)
    return Rounds(
        alice_bits,
        alice_bases,
        bob_bases,
        attacked,
        eve_bases.astype(np.int8),
        noise,
        bob,
        eve,
        attack,
    )


def simulate(
    n_sessions: int,
    n_qubits: int,
    rng: np.random.Generator,
    aer_seed: int,
    **channel,
) -> Rounds:
    """Random bits and bases of Alice, random bases of Bob, then transmission."""
    shape = (n_sessions, n_qubits)
    alice_bits = rng.integers(0, 2, shape, dtype=np.int8)
    alice_bases = rng.integers(0, 2, shape, dtype=np.int8)
    bob_bases = rng.integers(0, 2, shape, dtype=np.int8)
    return transmit(alice_bits, alice_bases, bob_bases, rng, aer_seed, **channel)


@dataclass
class Stats:
    """Classical post-processing of each session (arrays of length = sessions)."""

    sifted: np.ndarray  # sifted key length
    tested: np.ndarray  # size of the test sample
    final: np.ndarray  # final key length = sifted - tested
    qber: np.ndarray  # QBER estimated on the test sample
    qber_sifted: np.ndarray  # error rate on the whole sifted key (reference)
    qber_rect: np.ndarray  # error rate on sifted bits sent in B+
    qber_diag: np.ndarray  # error rate on sifted bits sent in Bx
    eve_known: np.ndarray  # share of final-key bits Eve knows for certain
    eve_guessed: np.ndarray  # share of final-key bits Eve guesses correctly
    aborted: np.ndarray  # QBER above the threshold


def _share(hit: np.ndarray, mask: np.ndarray) -> np.ndarray:
    num = (hit & mask).sum(axis=1)
    den = mask.sum(axis=1)
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)


def analyse(r: Rounds, delta: float, rng: np.random.Generator) -> Stats:
    """Sifting, random test sample (each sifted bit with probability delta), QBER
    and Eve's knowledge of the remaining final key."""
    sifted = r.alice_bases == r.bob_bases
    test = sifted & (rng.random(sifted.shape) < delta)
    final = sifted & ~test
    err = r.bob_results != r.alice_bits
    coin = rng.integers(0, 2, sifted.shape)  # Eve's guess when she has no result
    if r.attack == INTERCEPT:
        known = r.attacked & (r.eve_bases == r.alice_bases)
        guess = np.where(r.attacked, r.eve_results, coin)
    elif r.attack == CNOT:
        known = r.alice_bases == RECT  # the CNOT copies only B+ bits
        guess = r.eve_results
    else:
        known = np.zeros(sifted.shape, dtype=bool)
        guess = coin
    qber = _share(err, test)
    return Stats(
        sifted=sifted.sum(axis=1),
        tested=test.sum(axis=1),
        final=final.sum(axis=1),
        qber=qber,
        qber_sifted=_share(err, sifted),
        qber_rect=_share(err, sifted & (r.alice_bases == RECT)),
        qber_diag=_share(err, sifted & (r.alice_bases == DIAG)),
        eve_known=_share(known, final),
        eve_guessed=_share(guess == r.alice_bits, final),
        aborted=qber > THRESHOLD,
    )


# ------------------------------------------------------------------- theory
def binom_tail(n: int, p: float, k: int) -> float:
    """P(Bin(n, p) >= k), summed exactly in log space."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    logs = [
        math.lgamma(n + 1)
        - math.lgamma(i + 1)
        - math.lgamma(n - i + 1)
        + i * lp
        + (n - i) * lq
        for i in range(k, n + 1)
    ]
    top = max(logs)
    return math.exp(top) * math.fsum(math.exp(v - top) for v in logs)


def keep_probability(delta: float) -> float:
    """A transmitted qubit ends in the final key: bases match and it is not tested."""
    return (1 - delta) / 2


def success_probability(n: int, length: int, delta: float) -> float:
    return binom_tail(n, keep_probability(delta), length)


def n_min(length: int, delta: float, success: float) -> int:
    """Smallest N with P(final key length >= length) > success."""
    n = math.ceil(length / keep_probability(delta))
    while success_probability(n, length, delta) <= success:
        n += 1
    return n


def n_min_fixed_sample(length: int, delta: float, success: float) -> int:
    """The same N if exactly ceil(delta * S) of the S sifted bits were tested
    (for comparison only; the model tests each sifted bit with probability delta)."""
    share = Fraction(delta).limit_denominator(1000)  # exact 3/10 instead of 0.3
    s_min = next(s for s in count(length) if s - math.ceil(share * s) >= length)
    n = 2 * s_min
    while binom_tail(n, 0.5, s_min) <= success:  # S ~ Bin(N, 1/2)
        n += 1
    return n


def shor_preskill_rate(qber: float) -> float:
    """Asymptotic secret fraction of the sifted key, 1 - 2 h(QBER)."""
    h = -qber * math.log2(qber) - (1 - qber) * math.log2(1 - qber) if 0 < qber < 1 else 0
    return 1 - 2 * h


def qber_theory(p_eve: float, q_noise: float = 0.0) -> float:
    """Intercept-resend with probability p_eve, then an X error with probability q."""
    return q_noise / 2 + p_eve * (1 - q_noise) / 4


def eve_known_theory(p_eve: float) -> float:
    return p_eve / 2


def eve_guessed_theory(p_eve: float) -> float:
    return 0.5 + p_eve / 4


def p_detect(q_noise: float, threshold: float = THRESHOLD) -> float:
    """Interception probability at which the mean QBER reaches the threshold."""
    return (threshold - q_noise / 2) / ((1 - q_noise) / 4)
