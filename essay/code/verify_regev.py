#!/usr/bin/env python3
# Numerical check of the paper's statements on the toy model from regev_demo.py.
#
# 0. Prerequisite: the Qiskit circuit produces exactly the expected state.
#    Its output distribution is compared with an independent numpy computation (FFT).
# 1. Output distribution of one run (Section 3, Appendix A, equations (2)-(3)):
#    the exact distribution is compared with the formula Q(w) from the paper.
# 2. Claim A.7: w lies within sqrt(d)/(sqrt(2) R) of a point of L*/Z^d
#    with probability 1 - O(2^-d).
# 3. Lemma 4.4, Claim 5.1 and Pomerance's theorem: d + 4 measurements are enough
#    for the post-processing to find a factor (success rate over many trials).
# 4. Auxiliary: our LLL returns an LLL-reduced basis of the same lattice.
#
# Usage:  python verify_regev.py      (takes a few minutes; needs sympy)
import itertools
import math
import random
from fractions import Fraction

import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator
from sympy import Matrix
from sympy.matrices.normalforms import hermite_normal_form

import regev_demo as rd

CONFIGS = [(35, 2, 6), (91, 2, 6), (143, 2, 6), (77, 3, 4), (143, 3, 4), (221, 3, 4)]


def lattice_L(N, a):
    """Basis of L (rows) via Schreier generators + Hermite normal form; also returns det L."""
    d = len(a)
    rep, queue = {1: (0,) * d}, [1]          # a representative exponent vector for each group element
    while queue:
        g = queue.pop(0)
        for i in range(d):
            h = g * a[i] % N
            if h not in rep:
                rep[h] = tuple(r + (t == i) for t, r in enumerate(rep[g]))
                queue.append(h)
    gens = []
    for g, r in rep.items():
        for i in range(d):
            h = g * a[i] % N
            v = tuple(r[t] + (t == i) - rep[h][t] for t in range(d))
            if any(v):
                gens.append(v)
    Hn = hermite_normal_form(Matrix(gens).T)        # columns form a basis
    B = np.array(Hn.T.tolist(), dtype=np.int64)     # rows form a basis
    return B, len(rep)


def dual_points(B):
    """All points of L*/Z^d as an array of coordinates in [0, 1)."""
    Bm = Matrix(B.tolist())
    det = abs(int(Bm.det()))
    A = np.array((Bm.inv().T * det).applyfunc(int).tolist(), dtype=np.int64)  # det * dual basis
    pts = {tuple((np.array(c) @ A) % det) for c in itertools.product(range(det), repeat=B.shape[0])}
    return np.array(sorted(pts), dtype=float) / det, det


def exact_distribution(N, a, q, R):
    """Exact distribution of k: Gaussian state -> group by the value of prod a_i^x_i -> FFT."""
    d, D = len(a), 2 ** q
    g = rd.gaussian_state(q, R)
    psi = g
    for _ in range(d - 1):
        psi = np.multiply.outer(psi, g)
    hz = np.ones([D] * d, dtype=np.int64)
    for i in range(d):
        shape = [1] * d
        shape[i] = D
        hz = hz * np.array([pow(a[i], x, N) for x in range(D)]).reshape(shape) % N
    P = np.zeros([D] * d)
    for e in np.unique(hz):
        P += np.abs(np.fft.ifftn(np.where(hz == e, psi, 0), norm="ortho")) ** 2
    return P


def circuit_distribution(N, a, q, R):
    """Distribution of k read from the statevector of the Qiskit circuit."""
    qc = rd.build_circuit(N, a, q, R, measure=False)
    qc.save_statevector()
    sim = AerSimulator(method="statevector")
    sv = np.asarray(sim.run(transpile(qc, sim, optimization_level=1)).result().get_statevector())
    d, n, D = len(a), N.bit_length(), 2 ** q
    P = (np.abs(sv) ** 2).reshape([2 ** n] + [D] * d).sum(axis=0)
    return np.transpose(P, list(range(d - 1, -1, -1)))  # -> indices [x1, ..., xd]


def regev_Q(dual, q, R, d):
    """Formula (2)-(3) of the paper: Q(w) = mean over v in L*/Z^d of Q_v(w)."""
    D = 2 ** q
    grid = np.stack(np.meshgrid(*[np.arange(D) / D] * d, indexing="ij"), axis=-1)
    shifts = np.array(list(itertools.product([-1, 0, 1], repeat=d)))
    Q = np.zeros([D] * d)
    for v in dual:
        num = np.zeros([D] * d)
        for s in shifts:
            diff = v - grid + s
            num += np.exp(-2 * np.pi * R ** 2 * (diff ** 2).sum(axis=-1))  # rho_{1/(sqrt2 R)}
        Q += num / num.sum()
    return Q / len(dual)


def torus_dist_to_dual(dual, q, d):
    """Distance modulo 1 from each grid point k/D to the nearest point of L*/Z^d."""
    D = 2 ** q
    grid = np.stack(np.meshgrid(*[np.arange(D) / D] * d, indexing="ij"), axis=-1)
    best = np.full([D] * d, np.inf)
    for v in dual:
        diff = np.abs(grid - v)
        diff = np.minimum(diff, 1 - diff)
        best = np.minimum(best, np.sqrt((diff ** 2).sum(axis=-1)))
    return best


def check_config(N, d, q, trials=300, seed=1):
    D = 2 ** q
    R = D / (2 * math.sqrt(d))
    b = rd.choose_small_primes(N, d)
    a = [x * x % N for x in b]
    B, detL = lattice_L(N, a)
    dual, det2 = dual_points(B)
    assert det2 == detL == len(dual)
    for row in B:                                      # every basis vector lies in L
        assert math.prod(pow(ai, int(u), N) for ai, u in zip(a, row)) % N == 1
    P = exact_distribution(N, a, q, R)
    # 0. circuit vs independent computation
    tv_circ = 0.5 * np.abs(P - circuit_distribution(N, a, q, R)).sum()
    shots = 40000                                      # sampled circuit, as in the demo
    smp = rd.sample_w(rd.build_circuit(N, a, q, R), d, q, shots=shots, seed=seed)
    Hs = np.zeros([D] * d)
    for k in smp:
        Hs[tuple(k)] += 1
    tv_samp = 0.5 * np.abs(Hs / shots - P).sum()
    ref = np.random.default_rng(seed + 1).choice(P.size, size=shots, p=P.ravel() / P.sum())
    tv_ref = 0.5 * np.abs(np.bincount(ref, minlength=P.size).reshape(P.shape) / shots - P).sum()
    # 1. formula (2)-(3)
    tv_Q = 0.5 * np.abs(P - regev_Q(dual, q, R, d)).sum()
    # 2. Claim A.7
    delta = math.sqrt(d) / (math.sqrt(2) * R)
    near = P[torus_dist_to_dual(dual, q, d) <= delta].sum()
    # 3. post-processing with d + 4 samples drawn from the exact distribution
    rng = np.random.default_rng(seed)
    flat = P.ravel() / P.sum()
    succ = 0
    for _ in range(trials):
        idx = rng.choice(flat.size, size=d + 4, p=flat)
        samples = [tuple(int(x) for x in np.unravel_index(i, P.shape)) for i in idx]
        f, _ = rd.postprocess(samples, N, b, q, R)
        if f:
            assert N % f == 0 and 1 < f < N
            succ += 1
    print(f"N={N:4d} d={d} q={q} R={R:5.2f} b={b} det L={detL:3d} basis of L={B.tolist()}")
    print(f"   0. TV(circuit, exact) = {tv_circ:.1e};  TV(Aer samples, exact) = {tv_samp:.3f} "
          f"(sampling noise of the same size: {tv_ref:.3f})")
    print(f"   1. TV(exact, formula (2)-(3)) = {tv_Q:.1e}")
    print(f"   2. P(dist <= {delta:.3f}) = {near:.3f}")
    print(f"   3. success with d+4 = {d + 4} samples: {succ}/{trials}")
    return (N, d, q, detL, tv_Q, near, succ, trials)


def check_lll(reps=40, seed=3):
    random.seed(seed)
    for _ in range(reps):
        k = random.randint(3, 9)
        Bm = [[random.randint(-60, 60) for _ in range(k)] for _ in range(k)]
        if Matrix(Bm).det() == 0:
            continue
        Rb = rd.lll(Bm)
        assert hermite_normal_form(Matrix(Bm).T) == hermite_normal_form(Matrix(Rb).T)  # same lattice
        Bs, mu = [], [[Fraction(0)] * k for _ in range(k)]
        for i in range(k):
            v = [Fraction(x) for x in Rb[i]]
            for j in range(i):
                mu[i][j] = sum(Fraction(x) * y for x, y in zip(Rb[i], Bs[j])) / sum(y * y for y in Bs[j])
                v = [x - mu[i][j] * y for x, y in zip(v, Bs[j])]
            Bs.append(v)
        n2 = lambda v: sum(x * x for x in v)
        for i in range(k):
            for j in range(i):
                assert abs(mu[i][j]) <= Fraction(1, 2)                         # size-reduced
            if i:
                assert n2(Bs[i]) >= (Fraction(3, 4) - mu[i][i - 1] ** 2) * n2(Bs[i - 1])  # Lovasz
    print(f"4. LLL: {reps} random bases -- same lattice, LLL conditions hold")


def check_aer_end_to_end(N=35, d=2, q=6, trials=30):
    D = 2 ** q
    R = D / (2 * math.sqrt(d))
    b = rd.choose_small_primes(N, d)
    qc = rd.build_circuit(N, [x * x % N for x in b], q, R)
    succ = sum(bool(rd.postprocess(rd.sample_w(qc, d, q, shots=d + 4, seed=1000 + t), N, b, q, R)[0])
               for t in range(trials))
    print(f"Full run through Qiskit Aer, N={N}: success on the first attempt {succ}/{trials}")


if __name__ == "__main__":
    rows = [check_config(*c) for c in CONFIGS]
    check_lll()
    check_aer_end_to_end()
    print("\nSummary:  N  d  q  det L  TV(exact, formula)  P(near L*)  success")
    for N, d, q, detL, tv_Q, near, succ, trials in rows:
        print(f"        {N:4d} {d:2d} {q:2d} {detL:5d}  {tv_Q:17.1e}  {near:10.3f}  {succ}/{trials}")
