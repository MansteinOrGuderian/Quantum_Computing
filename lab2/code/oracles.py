"""Reversible oracles for Boolean predicates (own implementation).

A predicate is a conjunction of clauses; a clause is a literal, an XOR of
literals or an OR of literals. The compiled circuit is a bit-flip oracle

    U_f |x>|0..0>_a |y> = |x>|0..0>_a |y XOR f(x)>,

which acts as the phase oracle O_f|x> = (-1)^f(x) |x> when |y> = |->
(phase kickback). Library usage: QuantumCircuit/QuantumRegister and the
standard gates x, cx, mcx.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import product

from qiskit import QuantumCircuit, QuantumRegister


# ---------------------------------------------------------------- predicates
@dataclass(frozen=True)
class Lit:
    """Literal x_var or NOT x_var; variables are 1-based (x1..xn)."""

    var: int
    neg: bool = False

    def __invert__(self) -> Lit:
        return Lit(self.var, not self.neg)

    def value(self, bits: Sequence[int]) -> int:
        return bits[self.var - 1] ^ int(self.neg)

    def __str__(self) -> str:
        return ("¬" if self.neg else "") + f"x{self.var}"


@dataclass(frozen=True)
class Clause:
    kind: str  # "lit" | "xor" | "or"
    lits: tuple[Lit, ...]

    def value(self, bits: Sequence[int]) -> int:
        vals = [lit.value(bits) for lit in self.lits]
        if self.kind == "lit":
            return vals[0]
        if self.kind == "xor":
            return sum(vals) % 2
        return int(any(vals))

    def __str__(self) -> str:
        if self.kind == "lit":
            return str(self.lits[0])
        op = " ⊕ " if self.kind == "xor" else " ∨ "
        return "(" + op.join(map(str, self.lits)) + ")"


def LIT(lit: Lit) -> Clause:
    return Clause("lit", (lit,))


def XOR(*lits: Lit) -> Clause:
    return Clause("xor", tuple(lits))


def OR(*lits: Lit) -> Clause:
    return Clause("or", tuple(lits))


@dataclass(frozen=True)
class Predicate:
    """f(x) = AND of clauses over x1..xn."""

    n: int
    clauses: tuple[Clause, ...]
    name: str = "f"

    def value(self, bits: Sequence[int]) -> int:
        return int(all(c.value(bits) for c in self.clauses))

    def value_str(self, x: str) -> int:
        """f for a bit string written in variable order x1..xn."""
        return self.value([int(b) for b in x])

    def solutions(self) -> list[str]:
        """Classical brute force; used only to verify results."""
        return [
            "".join(map(str, b))
            for b in product((0, 1), repeat=self.n)
            if self.value(b)
        ]

    def excluding(self, found: Iterable[str]) -> Predicate:
        """f(x) AND (x != s) for every s in found; x != s is an OR clause."""
        extra = tuple(
            OR(*(Lit(i + 1, neg=(b == "1")) for i, b in enumerate(s))) for s in found
        )
        return Predicate(self.n, self.clauses + extra, self.name + "'")

    def __str__(self) -> str:
        return " ∧ ".join(map(str, self.clauses))


# ------------------------------------------------------------------- oracles
@dataclass
class Oracle:
    circuit: QuantumCircuit  # registers: x (n), [a (ancillas)], out (1)
    predicate: Predicate
    mode: str
    num_ancillas: int

    @property
    def n(self) -> int:
        return self.predicate.n


def _flip(qc: QuantumCircuit, controls: list, target) -> None:
    """Flip target iff every control qubit holds its required value."""
    if not controls:
        qc.x(target)
        return
    zeros = [q for q, want in controls if want == 0]
    if zeros:
        qc.x(zeros)
    qc.mcx([q for q, _ in controls], target)
    if zeros:
        qc.x(zeros)


def _registers(n: int, n_anc: int) -> list[QuantumRegister]:
    regs = [QuantumRegister(n, "x")]
    if n_anc:
        regs.append(QuantumRegister(n_anc, "a"))
    regs.append(QuantumRegister(1, "out"))
    return regs


def build_oracle(pred: Predicate, mode: str = "ancilla") -> Oracle:
    """Compile pred into a bit-flip oracle.

    mode="ancilla": every non-literal clause is computed into its own clean
                    ancilla and uncomputed afterwards;
    mode="inplace": XOR clauses forming a forest are computed in place by a
                    CX network (no ancillas); literals must sit on tree roots.
    """
    if mode == "ancilla":
        return _build_ancilla(pred)
    if mode == "inplace":
        return _build_inplace(pred)
    raise ValueError(f"unknown mode {mode!r}")


def _build_ancilla(pred: Predicate) -> Oracle:
    n_anc = sum(c.kind != "lit" for c in pred.clauses)
    regs = _registers(pred.n, n_anc)
    xr, out = regs[0], regs[-1]
    anc = regs[1] if n_anc else []
    comp = QuantumCircuit(*regs)
    controls, k = [], 0
    for c in pred.clauses:
        if c.kind == "lit":
            lit = c.lits[0]
            controls.append((xr[lit.var - 1], 0 if lit.neg else 1))
            continue
        a = anc[k]
        k += 1
        if c.kind == "xor":  # a = l1 ^ l2 ^ ...
            for lit in c.lits:
                comp.cx(xr[lit.var - 1], a)
            if sum(lit.neg for lit in c.lits) % 2:
                comp.x(a)
        else:  # a = NOT AND(NOT l_i) = OR(l_i)
            flips = [xr[lit.var - 1] for lit in c.lits if not lit.neg]
            if flips:
                comp.x(flips)
            comp.mcx([xr[lit.var - 1] for lit in c.lits], a)
            if flips:
                comp.x(flips)
            comp.x(a)
        controls.append((a, 1))
    qc = QuantumCircuit(*regs, name=f"U_{pred.name}")
    qc.compose(comp, inplace=True)
    _flip(qc, controls, out[0])
    qc.compose(comp.inverse(), inplace=True)  # uncompute ancillas
    return Oracle(qc, pred, "ancilla", n_anc)


def _build_inplace(pred: Predicate) -> Oracle:
    xors = [c for c in pred.clauses if c.kind == "xor"]
    lits = [c.lits[0] for c in pred.clauses if c.kind == "lit"]
    if any(c.kind == "or" for c in pred.clauses) or any(len(c.lits) != 2 for c in xors):
        raise ValueError(
            "in-place mode supports literals and 2-literal XOR clauses only"
        )
    adj = {v: [] for v in range(1, pred.n + 1)}
    for idx, c in enumerate(xors):
        a, b = c.lits[0].var, c.lits[1].var
        adj[a].append((b, idx))
        adj[b].append((a, idx))
    # BFS forest; literal variables become roots
    visited, used, order = set(), set(), []  # order: (child, parent, clause)
    for root in [lit.var for lit in lits] + list(range(1, pred.n + 1)):
        if root in visited:
            continue
        visited.add(root)
        queue = deque([root])
        while queue:
            u = queue.popleft()
            for w, idx in adj[u]:
                if idx in used:
                    continue
                if w in visited:
                    raise ValueError("XOR clauses contain a cycle")
                visited.add(w)
                used.add(idx)
                order.append((w, u, idx))
                queue.append(w)
    children = {child for child, _, _ in order}
    if any(lit.var in children for lit in lits):
        raise ValueError("a literal is attached to a non-root variable")

    regs = _registers(pred.n, 0)
    xr, out = regs[0], regs[-1]
    comp = QuantumCircuit(*regs)
    for child, parent, _ in reversed(order):  # deepest first: x_child ^= x_parent
        comp.cx(xr[parent - 1], xr[child - 1])
    controls = [
        (xr[child - 1], 1 - sum(lit.neg for lit in xors[idx].lits) % 2)
        for child, _, idx in order
    ]
    controls += [(xr[lit.var - 1], 0 if lit.neg else 1) for lit in lits]
    qc = QuantumCircuit(*regs, name=f"U_{pred.name}")
    qc.compose(comp, inplace=True)
    _flip(qc, controls, out[0])
    qc.compose(comp.inverse(), inplace=True)
    return Oracle(qc, pred, "inplace", 0)


# -------------------------------------------------------------- verification
def classical_run(qc: QuantumCircuit, bits: list[int]) -> list[int]:
    """Propagate a basis state through a circuit of X/CX/CCX/MCX gates."""
    bits = list(bits)
    for inst in qc.data:
        op = inst.operation
        qs = [qc.find_bit(q).index for q in inst.qubits]
        if op.name == "x":
            bits[qs[0]] ^= 1
        elif op.name in ("cx", "ccx", "mcx"):
            state = op.ctrl_state
            ok = all(bits[c] == (state >> i) & 1 for i, c in enumerate(qs[:-1]))
            if ok:
                bits[qs[-1]] ^= 1
        elif op.name != "barrier":
            raise ValueError(f"gate {op.name!r} is not classical-reversible")
    return bits


def verify_oracle(oracle: Oracle) -> list[dict]:
    """Check U_f on every input: x unchanged, ancillas clean, out = y XOR f(x)."""
    n, k = oracle.n, oracle.num_ancillas
    rows = []
    for x in product((0, 1), repeat=n):
        xs = "".join(map(str, x))
        f = oracle.predicate.value(x)
        for y in (0, 1):
            res = classical_run(oracle.circuit, list(x) + [0] * k + [y])
            rows.append(
                {
                    "x": xs,
                    "y": y,
                    "f": f,
                    "out": res[-1],
                    "ok": res[:n] == list(x)
                    and not any(res[n : n + k])
                    and res[-1] == y ^ f,
                }
            )
    return rows
