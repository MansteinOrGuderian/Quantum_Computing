"""Grover iteration generator and closed-form estimates (own implementation).

Library usage: QuantumCircuit/QuantumRegister/ClassicalRegister, gates h, x,
mcx and the circuit attribute global_phase.
"""

from __future__ import annotations

import math

from oracles import LIT, Lit, Oracle, Predicate
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister


# ------------------------------------------------------------------- theory
def theta(N: int, M: int) -> float:
    """Rotation half-angle: sin(theta) = sqrt(M/N)."""
    return math.asin(math.sqrt(M / N))


def success_probability(k: float, N: int, M: int) -> float:
    """P_succ(k) = sin^2((2k+1) theta)."""
    return math.sin((2 * k + 1) * theta(N, M)) ** 2


def optimal_iterations(N: int, M: int) -> int:
    """R = floor(pi/4 * sqrt(N/M))."""
    return math.floor(math.pi / 4 * math.sqrt(N / M))


# ---------------------------------------------------------------- bit order
def x_label(index: int, n: int) -> str:
    """Qiskit basis index -> string x1..xn (x_i lives on qubit i-1)."""
    return format(index, f"0{n}b")[::-1]


def to_x_order(key: str) -> str:
    """Qiskit bit string (q_{n-1}...q_0) -> variable order x1..xn."""
    return key[::-1]


# ---------------------------------------------------------------- operators
def mcz(qc: QuantumCircuit, qubits) -> None:
    """Multi-controlled Z on the given qubits (symmetric): H . MCX . H."""
    *ctrl, tgt = qubits
    qc.h(tgt)
    qc.mcx(ctrl, tgt)
    qc.h(tgt)


def diffusion(n: int, exact_phase: bool = True) -> QuantumCircuit:
    """D = H^n (2|0^n><0^n| - I) H^n.

    X^n MCZ X^n = I - 2|0><0| = -(2|0><0| - I); the factor -1 is restored
    as a global phase so that D matches the textbook operator exactly.
    """
    qr = QuantumRegister(n, "x")
    qc = QuantumCircuit(qr, name="D")
    qc.h(qr)
    qc.x(qr)
    mcz(qc, list(qr))
    qc.x(qr)
    qc.h(qr)
    if exact_phase:
        qc.global_phase += math.pi
    return qc


def direct_oracle(w: str) -> Oracle:
    """Textbook oracle for a known string w (allowed only for the n = 3 demo).

    X gates on the zero bits of w around an MCX targeting the |-> qubit.
    w is written in variable order x1..xn.
    """
    n = len(w)
    pred = Predicate(
        n, tuple(LIT(Lit(i + 1, neg=(b == "0"))) for i, b in enumerate(w)), f"w={w}"
    )
    xr, out = QuantumRegister(n, "x"), QuantumRegister(1, "out")
    qc = QuantumCircuit(xr, out, name=f"U_w{w}")
    zeros = [xr[i] for i, b in enumerate(w) if b == "0"]
    if zeros:
        qc.x(zeros)
    qc.mcx(list(xr), out[0])
    if zeros:
        qc.x(zeros)
    return Oracle(qc, pred, "direct", 0)


def grover_iteration(oracle: Oracle) -> QuantumCircuit:
    """Universal generator: G = D . O_f on the oracle's registers (x, a, out)."""
    G = QuantumCircuit(*oracle.circuit.qregs, name="G")
    G.compose(oracle.circuit, inplace=True)
    G.compose(diffusion(oracle.n), qubits=list(range(oracle.n)), inplace=True)
    return G


def prepare(oracle: Oracle) -> QuantumCircuit:
    """Initial state H^n|0^n> (x) |0..0>_a (x) |->_out."""
    qc = QuantumCircuit(*oracle.circuit.qregs, name="init")
    qc.h(range(oracle.n))
    out = qc.num_qubits - 1
    qc.x(out)
    qc.h(out)
    return qc


def grover_circuit(oracle: Oracle, k: int, measure: bool = True) -> QuantumCircuit:
    """Full search: preparation, k iterations of G, measurement of x."""
    regs = list(oracle.circuit.qregs)
    if measure:
        regs.append(ClassicalRegister(oracle.n, "c"))
    qc = QuantumCircuit(*regs, name=f"grover_k{k}")
    qc.compose(prepare(oracle), qubits=range(qc.num_qubits), inplace=True)
    G = grover_iteration(oracle)
    for _ in range(k):
        qc.compose(G, qubits=range(qc.num_qubits), inplace=True)
    if measure:
        qc.measure(range(oracle.n), range(oracle.n))
    return qc
