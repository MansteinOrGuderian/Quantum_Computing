"""Multi-controlled X/Z decompositions for Task 2b.

Own implementations:
  * Barenco et al. (1995), Lemma 7.2 + Corollary 7.4 + Lemma 7.5: no ancillas,
    O(k^2) two-qubit gates for k controls;
  * V-chain with clean ancillas built from relative-phase Toffoli gates
    (Maslov, 2016): 2(k-2) RCCX + 1 CCX, i.e. 6k - 6 CX and depth O(k).
Library references (Qiskit): synth_mcx_noaux_v24 (no ancillas) and
synth_mcx_n_clean_m15 (Maslov, Prop. 4, ceil((k-2)/2) clean ancillas).
"""

from __future__ import annotations

import math

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.synthesis import synth_mcx_n_clean_m15, synth_mcx_noaux_v24

METHODS = {
    "barenco": "власна, без допоміжних кубітів (Barenco et al.)",
    "vchain": "власна, V-ланцюжок RCCX з чистими допоміжними кубітами (Maslov)",
    "qiskit_noaux_v24": "Qiskit synth_mcx_noaux_v24",
    "qiskit_n_clean_m15": "Qiskit synth_mcx_n_clean_m15",
}


# ----------------------------------------------------- Barenco et al. (1995)
def mcx_dirty_chain(qc: QuantumCircuit, ctrl, tgt, dirty) -> None:
    """C^m X with m-2 dirty (borrowed) ancillas: 4(m-2) Toffoli gates (Lemma 7.2).

    Sequence, applied twice: top gate on the target, ladder down, base gate,
    ladder up. The ancillas may hold any state and are restored.
    """
    m = len(ctrl)
    if m == 1:
        qc.cx(ctrl[0], tgt)
        return
    if m == 2:
        qc.ccx(ctrl[0], ctrl[1], tgt)
        return
    a = list(dirty)[: m - 2]
    if len(a) < m - 2:
        raise ValueError("not enough dirty ancillas")
    for _ in range(2):
        qc.ccx(ctrl[m - 1], a[m - 3], tgt)
        for i in range(m - 2, 1, -1):
            qc.ccx(ctrl[i], a[i - 2], a[i - 1])
        qc.ccx(ctrl[0], ctrl[1], a[0])
        for i in range(2, m - 1):
            qc.ccx(ctrl[i], a[i - 2], a[i - 1])


def mcx_one_dirty(qc: QuantumCircuit, ctrl, tgt, b) -> None:
    """C^m X using a single dirty qubit b (Corollary 7.4): split the controls."""
    m = len(ctrl)
    if m <= 2:
        mcx_dirty_chain(qc, ctrl, tgt, [])
        return
    m1 = math.ceil(m / 2)
    A, B = list(ctrl[:m1]), list(ctrl[m1:])
    for _ in range(2):
        mcx_dirty_chain(qc, A, b, [*B, tgt])  # b ^= AND(A)
        mcx_dirty_chain(qc, [*B, b], tgt, A)  # tgt ^= AND(B) * b


def mc_phase_barenco(qc: QuantumCircuit, phi: float, ctrl, tgt) -> None:
    """C^k P(phi) without ancillas (Lemma 7.5): T(k) = T(k-1) + O(k)."""
    k = len(ctrl)
    if k == 0:
        qc.p(phi, tgt)
        return
    if k == 1:
        qc.cp(phi, ctrl[0], tgt)
        return
    *rest, last = ctrl
    qc.cp(phi / 2, last, tgt)
    mcx_one_dirty(qc, rest, last, tgt)  # tgt serves as the dirty qubit
    qc.cp(-phi / 2, last, tgt)
    mcx_one_dirty(qc, rest, last, tgt)
    mc_phase_barenco(qc, phi / 2, rest, tgt)


def mcx_barenco(qc: QuantumCircuit, ctrl, tgt) -> None:
    qc.h(tgt)
    mc_phase_barenco(qc, math.pi, ctrl, tgt)  # MCZ = C^k P(pi)
    qc.h(tgt)


# ------------------------------------------------- V-chain with RCCX (Maslov)
def rccx(qc: QuantumCircuit, a, b, t) -> None:
    """Relative-phase Toffoli (Margolus): 3 CX; self-inverse."""
    qc.h(t)
    qc.t(t)
    qc.cx(b, t)
    qc.tdg(t)
    qc.cx(a, t)
    qc.t(t)
    qc.cx(b, t)
    qc.tdg(t)
    qc.h(t)


def mcx_vchain(qc: QuantumCircuit, ctrl, tgt, anc) -> None:
    """C^k X with k-2 clean ancillas: RCCX ladder, one exact CCX, RCCX ladder back."""
    k = len(ctrl)
    if k <= 2:
        mcx_dirty_chain(qc, ctrl, tgt, [])
        return
    a = list(anc)[: k - 2]
    if len(a) < k - 2:
        raise ValueError("not enough clean ancillas")
    rccx(qc, ctrl[0], ctrl[1], a[0])
    for i in range(2, k - 1):
        rccx(qc, ctrl[i], a[i - 2], a[i - 1])
    qc.ccx(ctrl[k - 1], a[k - 3], tgt)
    for i in range(k - 2, 1, -1):
        rccx(qc, ctrl[i], a[i - 2], a[i - 1])
    rccx(qc, ctrl[0], ctrl[1], a[0])


# ------------------------------------------------------------- dispatching
def ancillas_needed(method: str, k: int) -> int:
    if k <= 2 or method in ("barenco", "qiskit_noaux_v24", "native"):
        return 0
    if method == "vchain":
        return k - 2
    if method == "qiskit_n_clean_m15":
        return math.ceil((k - 2) / 2)
    raise ValueError(method)


def apply_mcx(qc: QuantumCircuit, ctrl, tgt, anc, method: str) -> None:
    k = len(ctrl)
    if method == "native" or k <= 2:
        qc.mcx(list(ctrl), tgt)
    elif method == "barenco":
        mcx_barenco(qc, ctrl, tgt)
    elif method == "vchain":
        mcx_vchain(qc, ctrl, tgt, anc)
    elif method == "qiskit_noaux_v24":
        qc.compose(synth_mcx_noaux_v24(k), qubits=[*ctrl, tgt], inplace=True)
    elif method == "qiskit_n_clean_m15":
        sub = synth_mcx_n_clean_m15(k)
        extra = sub.num_qubits - k - 1
        qc.compose(sub, qubits=[*ctrl, tgt, *list(anc)[:extra]], inplace=True)
    else:
        raise ValueError(method)


def replace_mcx(qc: QuantumCircuit, method: str) -> QuantumCircuit:
    """Copy of qc with every MCX (k >= 3 controls) expanded by `method`.

    Ancillas, if required, form one shared clean register 'm' appended last.
    """
    ks = [
        inst.operation.num_ctrl_qubits
        for inst in qc.data
        if inst.operation.name == "mcx"
    ]
    n_anc = max((ancillas_needed(method, k) for k in ks), default=0)
    regs = list(qc.qregs) + ([QuantumRegister(n_anc, "m")] if n_anc else [])
    new = QuantumCircuit(
        *regs, *qc.cregs, name=f"{qc.name}_{method}", global_phase=qc.global_phase
    )
    anc = list(regs[-1]) if n_anc else []
    for inst in qc.data:
        op = inst.operation
        qargs = [new.qubits[qc.find_bit(q).index] for q in inst.qubits]
        cargs = [new.clbits[qc.find_bit(c).index] for c in inst.clbits]
        if op.name == "mcx" and op.num_ctrl_qubits >= 3:
            if op.ctrl_state != 2**op.num_ctrl_qubits - 1:
                raise ValueError(
                    "open controls are expected to be expanded with X gates"
                )
            apply_mcx(new, qargs[:-1], qargs[-1], anc, method)
        else:
            new.append(op, qargs, cargs)
    return new
