"""Own (approximate) quantum Fourier transform.

QFT|x> = 2^(-m/2) sum_y exp(2 pi i x y / 2^m) |y>, little-endian as in Qiskit
(qubit 0 is the least significant bit). The controlled rotation between
qubits at distance d has angle theta_d = pi / 2^d; the approximate QFT (AQFT)
keeps only rotations with d <= k_max.
"""

from __future__ import annotations

from math import pi

from qiskit import QuantumCircuit


def qft(m: int, k_max: int | None = None, swaps: bool = True) -> QuantumCircuit:
    qc = QuantumCircuit(m, name="QFT" if k_max is None else f"AQFT{k_max}")
    for j in reversed(range(m)):  # most significant qubit first
        qc.h(j)
        for k in reversed(range(j)):
            d = j - k
            if k_max is None or d <= k_max:
                qc.cp(pi / 2**d, k, j)
    if swaps:  # the transform above leaves the output bit-reversed
        for i in range(m // 2):
            qc.swap(i, m - 1 - i)
    return qc


def iqft(m: int, k_max: int | None = None, swaps: bool = True) -> QuantumCircuit:
    inv = qft(m, k_max, swaps).inverse()
    inv.name = "IQFT" if k_max is None else f"IAQFT{k_max}"
    return inv


def rotation_count(m: int, k_max: int | None = None) -> int:
    """Number of controlled phase gates kept: sum_j min(j, k_max)."""
    return sum(j if k_max is None else min(j, k_max) for j in range(m))
