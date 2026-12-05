"""Resource counts of the order-finding circuits at two levels.

* logical: every controlled multiplier C-U_c is one block; QFT gates are H, CP,
  SWAP (standard circuit) or H, classically controlled P, reset, measure
  (semiclassical circuit);
* basis {cx, rz, sx, x}: every block is decomposed by `transpile` separately
  on its own qubits (the multiplier on n + 1 qubits, given by its MCX network),
  so the decomposition cannot borrow spare qubits of the wider circuit and
  both circuits use identical multipliers. Full circuits are then assembled
  from the decomposed blocks to count gates and depth exactly.

The semiclassical circuit is counted in the worst case: every classically
controlled phase is executed (conditional=False).
"""

from __future__ import annotations

from functools import lru_cache

from number_theory import num_bits
from oracles import controlled_multiplier
from qft import iqft
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from shor_circuits import multiplier_constants, order_finding_circuit, semiclassical_circuit

BASIS = ["cx", "rz", "sx", "x"]
NON_GATES = {"measure", "reset", "barrier"}


def _decompose(qc: QuantumCircuit) -> QuantumCircuit:
    return transpile(qc, basis_gates=BASIS, optimization_level=1, seed_transpiler=2026)


@lru_cache(maxsize=None)
def multiplier_block(N: int, c: int, n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n + 1)
    qc.append(controlled_multiplier(N, c, n, "mcx"), range(n + 1))
    return _decompose(qc)


@lru_cache(maxsize=None)
def iqft_block(m: int, k_max: int | None) -> QuantumCircuit:
    return _decompose(iqft(m, k_max))


@lru_cache(maxsize=None)
def single_qubit_block(name: str, angle: float = 0.0) -> QuantumCircuit:
    qc = QuantumCircuit(1)
    getattr(qc, name)(*([angle] if name == "p" else []), 0)
    return _decompose(qc)


def summarize(qc: QuantumCircuit) -> dict:
    ops = qc.count_ops()
    gates = sum(v for k, v in ops.items() if k not in NON_GATES)
    two_q = sum(1 for inst in qc.data if inst.operation.num_qubits == 2 and inst.operation.name not in NON_GATES)
    return {
        "qubits": qc.num_qubits,
        "gates": int(gates),
        "two_qubit": int(two_q),
        "cx": int(ops.get("cx", 0)),
        "depth": int(qc.depth()),
        "measure": int(ops.get("measure", 0)),
        "reset": int(ops.get("reset", 0)),
    }


def logical_counts(N: int, a: int, kind: str, k_max: int | None) -> dict:
    """Oracle = one block (worst case for the semiclassical phases)."""
    n = num_bits(N)
    if kind == "standard":
        qc = order_finding_circuit(N, a, k_max=k_max, blocks=True)
        qc = qc.decompose(gates_to_decompose=["IQFT", "IAQFT*"])  # unpack only the boxed IQFT
    else:
        qc = semiclassical_circuit(N, a, k_max=k_max, conditional=False, blocks=True)
    out = summarize(qc)
    out["oracles"] = int(sum(1 for inst in qc.data if inst.operation.num_qubits == n + 1))
    out["two_qubit"] = int(sum(1 for inst in qc.data if inst.operation.num_qubits == 2))
    return out


def decomposed_counts(N: int, a: int, kind: str, k_max: int | None) -> dict:
    """Everything in the basis {cx, rz, sx, x}, assembled from separately decomposed blocks."""
    n = num_bits(N)
    m = 2 * n
    cs = multiplier_constants(N, a, m)
    if kind == "standard":
        x, w = QuantumRegister(m, "x"), QuantumRegister(n, "w")
        qc = QuantumCircuit(x, w, ClassicalRegister(m, "y"))
        for q in x:
            qc.compose(single_qubit_block("h"), [q], inplace=True)
        qc.compose(single_qubit_block("x"), [w[0]], inplace=True)
        for k, c in enumerate(cs):
            qc.compose(multiplier_block(N, c, n), [x[k], *w], inplace=True)
        qc.compose(iqft_block(m, k_max), x, inplace=True)
        qc.measure(x, qc.clbits)
        return summarize(qc)
    full = semiclassical_circuit(N, a, k_max=k_max, conditional=False, blocks=True)
    qc = QuantumCircuit(*full.qregs, *full.cregs)
    oracle_k = m - 1  # blocks appear for k = m-1, ..., 0
    for inst in full.data:
        op, qargs = inst.operation, inst.qubits
        if op.num_qubits == n + 1:
            qc.compose(multiplier_block(N, cs[oracle_k], n), qargs, inplace=True)
            oracle_k -= 1
        elif op.name in ("h", "x"):
            qc.compose(single_qubit_block(op.name), qargs, inplace=True)
        elif op.name == "p":
            qc.compose(single_qubit_block("p", float(op.params[0])), qargs, inplace=True)
        else:  # measure, reset
            qc.append(op, qargs, inst.clbits)
    return summarize(qc)
