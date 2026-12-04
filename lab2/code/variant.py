"""Predicates of individual variant 3 (n = 4) and the n-bit generalisation of f1."""

from __future__ import annotations

from oracles import LIT, XOR, Lit, Predicate

x1, x2, x3, x4 = (Lit(i) for i in range(1, 5))

# f1 = ¬x1 ∧ (x1 ⊕ x2) ∧ (x2 ⊕ ¬x3) ∧ (x3 ⊕ x4)   (M = 1)
F1 = Predicate(4, (LIT(~x1), XOR(x1, x2), XOR(x2, ~x3), XOR(x3, x4)), "f1")

# f2 = (x1 ⊕ x2) ∧ (x2 ⊕ ¬x3) ∧ (x3 ⊕ x4)          (M = 2)
F2 = Predicate(4, (XOR(x1, x2), XOR(x2, ~x3), XOR(x3, x4)), "f2")


def f1_general(n: int) -> Predicate:
    """¬x1 ∧ (x1⊕x2) ∧ (x2⊕¬x3) ∧ (x3⊕x4) ∧ (x4⊕¬x5) ∧ ...  (unique solution).

    The negation alternates as in the variant: clause i links x_i and x_{i+1}
    and negates x_{i+1} for even i. For n = 4 this is exactly F1.
    """
    if n < 2:
        raise ValueError("n >= 2 required")
    clauses = [LIT(~Lit(1))]
    clauses.extend(XOR(Lit(i), Lit(i + 1, neg=(i % 2 == 0))) for i in range(1, n))
    return Predicate(n, tuple(clauses), f"f1^({n})")
