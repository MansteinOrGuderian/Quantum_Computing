"""Controlled modular multiplier C-U_c: |b>|y> -> |b>|(c^b * y) mod N> for y < N,
identity for N <= y < 2^n.

The circuit only receives (N, c), where c = a^(2^k) mod N is computed by
`number_theory.modpow`; the period of a is never used. The same permutation
is provided in two equivalent forms:

* "matrix": a dense (n+1)-qubit permutation matrix wrapped in a UnitaryGate
  (Aer applies it natively; memory 16 * 4^(n+1) bytes);
* "mcx": a reversible network of multi-controlled X gates obtained by our
  transformation-based synthesis (Miller, Maslov, Dueck, 2003) of the truth
  table, with the control qubit added to every gate.

Qubit order of both gates: [control, w_0, ..., w_{n-1}], w_0 = least significant.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import UnitaryGate

ORACLE_KINDS = ("matrix", "mcx")


def multiplication_table(N: int, c: int, n: int) -> np.ndarray:
    """table[y] = c*y mod N for y < N, y otherwise; a permutation iff gcd(c, N) = 1."""
    y = np.arange(2**n, dtype=np.int64)
    return np.where(y < N, (c * y) % N, y)


def controlled_matrix(table: np.ndarray) -> np.ndarray:
    """Dense matrix of the controlled permutation; index = control + 2 * y."""
    dim = len(table)
    y = np.arange(dim)
    M = np.zeros((2 * dim, 2 * dim), dtype=complex)
    M[2 * y, 2 * y] = 1.0  # control = 0: identity
    M[2 * table + 1, 2 * y + 1] = 1.0  # control = 1: y -> table[y]
    return M


def mmd_synthesis(table: np.ndarray, n: int) -> list[tuple[int, int]]:
    """Transformation-based synthesis of a permutation into MCX gates.

    Rows are fixed one by one in increasing order i. At row i the current
    output p (always p >= i) is turned into i by MCX gates on the output side:
    first the missing ones of i are set with controls = ones(p), then the
    extra ones of p are cleared with controls = ones(i). A row j < i is never
    touched, because its value j would have to contain all control bits,
    i.e. j >= p >= i. Returns gates (control mask, target bit) in circuit
    order: g_L ... g_1 f = id, so f = g_1 ... g_L is applied as g_L first.
    """
    f = np.array(table, dtype=np.int64)
    gates: list[tuple[int, int]] = []
    for i in range(len(f)):
        p = int(f[i])
        if p == i:
            continue
        tail = f[i:]  # view: rows below i are already identity
        for k in range(n):
            bit = 1 << k
            if i & bit and not p & bit:
                tail[(tail & p) == p] ^= bit
                gates.append((p, k))
                p |= bit
        for k in range(n):
            bit = 1 << k
            if p & bit and not i & bit:
                tail[(tail & i) == i] ^= bit
                gates.append((i, k))
                p &= ~bit
    return gates[::-1]


def mcx_network(gates: list[tuple[int, int]], n: int) -> QuantumCircuit:
    """Controlled version of the synthesised network on [control] + work."""
    qc = QuantumCircuit(n + 1, name="modmul")
    for mask, t in gates:
        controls = [0] + [1 + k for k in range(n) if mask >> k & 1]
        qc.mcx(controls, 1 + t)
    return qc


def controlled_multiplier(N: int, c: int, n: int, kind: str = "matrix") -> Gate:
    """Gate C-U_c on n + 1 qubits for the constant c (gcd(c, N) = 1)."""
    table = multiplication_table(N, c, n)
    label = f"U_{{{c}}}"
    if kind == "matrix":
        return UnitaryGate(controlled_matrix(table), label=label, check_input=False)
    if kind == "mcx":
        return mcx_network(mmd_synthesis(table, n), n).to_gate(label=label)
    raise ValueError(f"unknown oracle kind {kind!r}, expected one of {ORACLE_KINDS}")


def apply_classically(qc: QuantumCircuit, states: np.ndarray) -> np.ndarray:
    """Push basis-state indices through a circuit made of X/CX/MCX gates."""
    x = np.array(states, dtype=np.int64)
    for inst in qc.data:
        if inst.operation.name not in ("x", "cx", "ccx", "mcx"):
            raise ValueError(f"not a classical reversible gate: {inst.operation.name}")
        idx = [qc.find_bit(q).index for q in inst.qubits]
        mask = sum(1 << q for q in idx[:-1])
        x[(x & mask) == mask] ^= 1 << idx[-1]
    return x


def check_oracle(N: int, c: int, n: int, kind: str) -> bool:
    """Exhaustive basis-state check of C-U_c: both control values, every y < 2^n."""
    table = multiplication_table(N, c, n)
    basis = np.arange(2 ** (n + 1))
    expected = np.where(basis & 1, 2 * table[basis >> 1] + 1, basis)
    gate = controlled_multiplier(N, c, n, kind)
    if kind == "matrix":
        M = gate.to_matrix()
        image = np.argmax(np.abs(M), axis=0)  # column j -> the row holding its single 1
        is_perm = np.allclose(np.abs(M).sum(axis=0), 1) and np.allclose(np.abs(M).sum(axis=1), 1)
        return bool(is_perm and np.array_equal(image, expected))
    return bool(np.array_equal(apply_classically(gate.definition, basis), expected))
