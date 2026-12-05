"""Classical part of Shor's algorithm: modular exponentiation, continued
fractions, recovery of the order from measured phases and of the factors
from the order. Nothing here is used to build the quantum circuits except
`modpow` (the constants c_k = a^(2^k) mod N of the controlled multipliers).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import gcd


def modpow(a: int, e: int, N: int) -> int:
    """a^e mod N by square-and-multiply (right-to-left binary method)."""
    result, base = 1 % N, a % N
    while e > 0:
        if e & 1:
            result = result * base % N
        base = base * base % N
        e >>= 1
    return result


def num_bits(N: int) -> int:
    """n = ceil(log2 N): the work register must hold every y < N."""
    return (N - 1).bit_length()


def lcm(a: int, b: int) -> int:
    return a // gcd(a, b) * b


def cf_expansion(num: int, den: int) -> list[int]:
    """Partial quotients [a0; a1, a2, ...] of num/den (Euclid's algorithm)."""
    terms = []
    while den:
        q, rem = divmod(num, den)
        terms.append(q)
        num, den = den, rem
    return terms


def convergents(terms: list[int]) -> list[Fraction]:
    """Convergents p_k/q_k via p_k = a_k p_{k-1} + p_{k-2} (same for q)."""
    out = []
    p_prev, p = 0, 1
    q_prev, q = 1, 0
    for t in terms:
        p_prev, p = p, t * p + p_prev
        q_prev, q = q, t * q + q_prev
        out.append(Fraction(p, q))
    return out


def reduce_to_order(a: int, multiple: int, N: int) -> int:
    """Smallest r dividing `multiple` with a^r = 1 (mod N).

    `multiple` must already satisfy a^multiple = 1; prime factors are
    removed while the congruence still holds.
    """
    r = multiple
    p = 2
    rest = multiple
    while p * p <= rest:
        if rest % p == 0:
            while rest % p == 0:
                rest //= p
            while r % p == 0 and modpow(a, r // p, N) == 1:
                r //= p
        p += 1
    if rest > 1 and r % rest == 0 and modpow(a, r // rest, N) == 1:
        r //= rest
    return r


@dataclass
class PhaseAnalysis:
    """Continued-fraction analysis of one measured value y of the m-bit register."""

    y: int
    m: int
    terms: list[int]
    convergents: list[Fraction]
    denominator: int | None  # largest convergent denominator below N
    order: int | None  # order verified from this outcome alone (or None)


def analyse_outcome(y: int, m: int, N: int, a: int) -> PhaseAnalysis:
    """phi = y / 2^m -> convergents s'/q with q < N; q is a candidate order.

    A convergent denominator q is accepted when a^q = 1 (mod N); this
    classical check is part of the algorithm (the period itself is never
    given to the circuit). If gcd(s, r) > 1 the convergent gives only a
    divisor of r, which is handled later by `combine_outcomes`.
    """
    terms = cf_expansion(y, 2**m)
    convs = convergents(terms)
    denominator, order = None, None
    for c in convs:
        q = c.denominator
        if q >= N:
            break
        denominator = q
        if order is None and modpow(a, q, N) == 1:
            order = reduce_to_order(a, q, N)
    return PhaseAnalysis(y, m, terms, convs, denominator, order)


def combine_outcomes(analyses: list[PhaseAnalysis], N: int, a: int) -> int | None:
    """Order from several outcomes: lcm of their candidate denominators.

    If y_i / 2^m ~ s_i / r, the reduced denominators are r / gcd(s_i, r);
    their lcm equals r as soon as the s_i have no common factor with r.
    """
    found = [x.order for x in analyses if x.order is not None]
    if found:
        return min(found)
    acc = 1
    for x in analyses:
        if x.denominator is None or x.denominator == 1:
            continue
        acc = lcm(acc, x.denominator)
        if acc >= N:  # an order is always < N
            return None
        if modpow(a, acc, N) == 1:
            return reduce_to_order(a, acc, N)
    return None


@dataclass
class FactorResult:
    r: int | None
    factors: tuple[int, int] | None
    reason: str  # "ok", "odd order", "trivial root", "order not found"
    half_power: int | None = None  # a^(r/2) mod N, for the report


def factor_from_order(N: int, a: int, r: int | None) -> FactorResult:
    """Shor's classical reduction: gcd(a^(r/2) +- 1, N) for even r."""
    if r is None:
        return FactorResult(None, None, "order not found")
    if r % 2:
        return FactorResult(r, None, "odd order")
    h = modpow(a, r // 2, N)
    if h == N - 1:
        return FactorResult(r, None, "trivial root", h)
    p, q = gcd(h - 1, N), gcd(h + 1, N)
    for d in (p, q):
        if 1 < d < N:
            return FactorResult(r, (min(d, N // d), max(d, N // d)), "ok", h)
    return FactorResult(r, None, "trivial root", h)  # unreachable for odd composite N


def classical_order(a: int, N: int) -> int:
    """Brute-force order. ONLY for checking results, never for building circuits."""
    r, x = 1, a % N
    while x != 1:
        x = x * a % N
        r += 1
    return r
