"""Order-finding circuits of Shor's algorithm built only from the pair (N, a).

* `order_finding_circuit`: textbook circuit, m = 2n counting qubits x and
  n work qubits w (3n qubits in total), controlled U_{a^(2^k)}, inverse QFT.
* `semiclassical_circuit`: one control qubit reused m times with mid-circuit
  measurement, reset and classically controlled phases (Griffiths-Niu
  semiclassical QFT), n + 1 qubits in total.

Both read out y in the classical register "y" (bit j of y = clbit j), so the
same post-processing applies; k_max selects the approximate QFT.
"""

from __future__ import annotations

from math import gcd, pi

from number_theory import num_bits
from oracles import controlled_multiplier
from qft import iqft
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Gate

STAGES = ("init", "hadamard", "oracle", "iqft", "measure")


def multiplier_constants(N: int, a: int, m: int) -> list[int]:
    """c_k = a^(2^k) mod N, k = 0..m-1, by repeated squaring c_{k+1} = c_k^2 mod N."""
    cs = [a % N]
    for _ in range(m - 1):
        cs.append(cs[-1] * cs[-1] % N)
    return cs


def _drawing_box(c: int, n: int) -> Gate:
    """C-U_c symbol used only by circuit drawings (empty body, never simulated)."""
    return QuantumCircuit(n, name="U").to_gate(label=f"$\\times{c}$").control(1)


def _check_input(N: int, a: int) -> None:
    if N < 3 or N % 2 == 0:
        raise ValueError("N must be an odd number > 2")
    if not 1 < a < N or gcd(a, N) != 1:
        raise ValueError("a must satisfy 1 < a < N and gcd(a, N) = 1")


def order_finding_circuit(
    N: int,
    a: int,
    m: int | None = None,
    k_max: int | None = None,
    oracle: str = "matrix",
    upto: str = "measure",
    blocks: bool = False,
) -> QuantumCircuit:
    """Standard 3n-qubit circuit; `upto` stops after one of STAGES (for the state analysis).

    blocks=True draws every multiplier as an opaque controlled box and the
    IQFT as one gate (only for pictures, the circuit is not simulable).
    """
    _check_input(N, a)
    n = num_bits(N)
    m = m or 2 * n
    x = QuantumRegister(m, "x")
    w = QuantumRegister(n, "w")
    y = ClassicalRegister(m, "y")
    qc = QuantumCircuit(x, w, y, name=f"shor_{N}_{a}")
    qc.metadata = {"N": N, "a": a, "n": n, "m": m, "k_max": k_max, "oracle": oracle, "kind": "standard"}
    if upto == "init":  # State 1: |0^m>|0^n>
        return qc
    qc.h(x)  # State 2: uniform superposition of x
    qc.x(w[0])  # work register |1>
    if upto == "hadamard":
        return qc
    for k, c in enumerate(multiplier_constants(N, a, m)):  # State 3: sum_x |x>|a^x mod N>
        gate = _drawing_box(c, n) if blocks else controlled_multiplier(N, c, n, oracle)
        qc.append(gate, [x[k], *w])
    if upto == "oracle":
        return qc
    inverse = iqft(m, k_max)  # State 4
    if blocks:
        qc.append(inverse.to_gate(label="QFT†" if k_max is None else f"AQFT†({k_max})"), x)
    else:
        qc.compose(inverse, x, inplace=True)
    if upto == "iqft":
        return qc
    qc.measure(x, y)  # State 5
    return qc


def semiclassical_circuit(
    N: int,
    a: int,
    m: int | None = None,
    k_max: int | None = None,
    oracle: str = "matrix",
    conditional: bool = True,
    blocks: bool = False,
) -> QuantumCircuit:
    """n + 1 qubits: control qubit "c" + work register "w".

    Step i = 0..m-1 uses U^(2^k) with k = m-1-i, whose phase is 0.y_i y_{i-1} ... y_0
    (in binary, with phi = y / 2^m); it therefore yields bit y_i, the least
    significant bit first. The bits y_0..y_{i-1} that are already known are
    removed by phases -pi/2^(i-j) controlled classically by clbit y_j (only
    for i - j <= k_max in the approximate version); then H and measurement give y_i.

    conditional=False replaces every classically controlled phase by an
    unconditional one; that circuit is only used to count resources in the
    worst case (all bits equal to 1). blocks=True is for drawings only.
    """
    _check_input(N, a)
    n = num_bits(N)
    m = m or 2 * n
    ctrl = QuantumRegister(1, "c")
    w = QuantumRegister(n, "w")
    y = ClassicalRegister(m, "y")
    qc = QuantumCircuit(ctrl, w, y, name=f"semiclassical_{N}_{a}")
    qc.metadata = {"N": N, "a": a, "n": n, "m": m, "k_max": k_max, "oracle": oracle, "kind": "semiclassical"}
    qc.x(w[0])
    cs = multiplier_constants(N, a, m)
    for i in range(m):
        k = m - 1 - i
        if i > 0:
            qc.reset(ctrl[0])
        qc.h(ctrl[0])
        gate = _drawing_box(cs[k], n) if blocks else controlled_multiplier(N, cs[k], n, oracle)
        qc.append(gate, [ctrl[0], *w])
        for j in range(i):
            d = i - j
            if k_max is not None and d > k_max:
                continue
            if conditional:
                with qc.if_test((y[j], 1)):
                    qc.p(-pi / 2**d, ctrl[0])
            else:
                qc.p(-pi / 2**d, ctrl[0])
        qc.h(ctrl[0])
        qc.measure(ctrl[0], y[i])
    return qc
