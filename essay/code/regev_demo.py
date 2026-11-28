#!/usr/bin/env python3
# Toy demonstration of Regev's quantum factoring algorithm
# (O. Regev, An Efficient Quantum Factoring Algorithm, J. ACM 72(1), 2025)
# on the Qiskit Aer simulator.
#
# The steps follow Sections 3-5 of the paper:
#   1. Prepare d registers of q qubits each in a discrete Gaussian state ~ exp(-pi z^2 / R^2).
#   2. An oracle writes e = prod a_i^(x_i) mod N into a work register, where x_i = z_i + D/2.
#   3. Apply the QFT to every z-register and measure: w = k / D is a noisy point
#      of the dual lattice L* (modulo 1).
#   4. After d + 4 independent runs, build the lattice L', run LLL,
#      take vectors u from L and compute gcd(prod b_i^(u_i) - 1, N).
#
# Simplifications that are acceptable only for a toy model:
#   * the oracle is built from controlled multiplications by a_i^(2^j) mod N,
#     each given as a permutation matrix (UnitaryGate). It computes the same
#     function as in the paper, but it is not Regev's efficient circuit based
#     on repeated squaring;
#   * d, q and R are chosen by hand instead of d = sqrt(n), R = exp(C sqrt(n)).
#
# Usage:  python regev_demo.py                    (N = 35, d = 2, q = 6)
#         python regev_demo.py --N 77 --d 3 --q 4
#         python regev_demo.py --plot              (saves regev_samples.png)
import argparse
import math
from fractions import Fraction

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import QFTGate, StatePreparation, UnitaryGate
from qiskit_aer import AerSimulator


# ---------- 0. Classical preparation ----------------------------------------

def is_prime(m):
    return m >= 2 and all(m % p for p in range(2, math.isqrt(m) + 1))


def choose_small_primes(N, d):
    """First d primes that do not divide N (in the paper b_i is the i-th prime)."""
    primes, p = [], 2
    while len(primes) < d:
        if is_prime(p) and N % p:
            primes.append(p)
        p += 1
    return primes


def check_input(N):
    """The algorithm is needed only for odd N that are not prime powers."""
    if N % 2 == 0:
        return 2
    for k in range(2, N.bit_length() + 1):
        r = round(N ** (1 / k))
        for c in (r - 1, r, r + 1):
            if c > 1 and c ** k == N:
                return c
    return None


# ---------- 1-3. Quantum procedure ------------------------------------------

def gaussian_state(q, R):
    """Amplitudes of the discrete Gaussian state on {-D/2, ..., D/2-1}, D = 2^q."""
    D = 2 ** q
    z = np.arange(D) - D // 2          # index x = z + D/2 (unsigned integer)
    amp = np.exp(-np.pi * z ** 2 / R ** 2)
    return amp / np.linalg.norm(amp)


def controlled_mulmod(c, N, n):
    """Controlled permutation |ctrl>|y> -> |ctrl>|c*y mod N> (if ctrl = 1 and y < N).
    Qubit order: [ctrl, y_0, ..., y_{n-1}]; ctrl is the least significant index bit."""
    dim = 2 ** (n + 1)
    perm = np.zeros((dim, dim))
    for idx in range(dim):
        ctrl, y = idx & 1, idx >> 1
        y2 = (c * y) % N if (ctrl and y < N) else y
        perm[(y2 << 1) | ctrl, idx] = 1
    return UnitaryGate(perm, label=f"x{c}")


def build_circuit(N, a, q, R, measure=True):
    d, n = len(a), N.bit_length()
    zregs = [QuantumRegister(q, f"z{i + 1}") for i in range(d)]
    work = QuantumRegister(n, "e")
    qc = QuantumCircuit(*zregs, work)
    # step 1: Gaussian state in every z-register
    psi = gaussian_state(q, R)
    for zr in zregs:
        qc.append(StatePreparation(psi), zr)
    # step 2: e = 1, then multiply by a_i^(2^j) whenever bit j of x_i equals 1
    qc.x(work[0])
    for i, zr in enumerate(zregs):
        for j in range(q):
            c = pow(a[i], 2 ** j, N)
            if c != 1:
                qc.append(controlled_mulmod(c, N, n), [zr[j], *work])
    # step 3: QFT over Z_D in every z-register; the register e is not needed any more
    for zr in zregs:
        qc.append(QFTGate(q), zr)
    if measure:
        creg = ClassicalRegister(d * q, "w")
        qc.add_register(creg)
        for i, zr in enumerate(zregs):
            qc.measure(zr, creg[i * q:(i + 1) * q])
    return qc


def sample_w(qc, d, q, shots, seed=None):
    """Return a list of vectors k = (k_1, ..., k_d), where w = k / D."""
    sim = AerSimulator(seed_simulator=seed)
    tqc = transpile(qc, sim, optimization_level=1)   # keeps the qubit order
    mem = sim.run(tqc, shots=shots, memory=True).result().get_memory()
    D = 2 ** q
    out = []
    for bits in mem:
        v = int(bits, 2)
        out.append(tuple((v >> (i * q)) & (D - 1) for i in range(d)))
    return out


# ---------- 4. Classical post-processing ------------------------------------

def lll(B, delta=Fraction(3, 4)):
    """Textbook LLL algorithm with exact arithmetic. B is a list of row vectors."""
    B = [list(map(int, b)) for b in B]
    k = len(B)

    def gram_schmidt():
        Bs, mu = [], [[Fraction(0)] * k for _ in range(k)]
        for i in range(k):
            v = [Fraction(x) for x in B[i]]
            for j in range(i):
                mu[i][j] = sum(Fraction(x) * y for x, y in zip(B[i], Bs[j])) / \
                    sum(y * y for y in Bs[j])
                v = [x - mu[i][j] * y for x, y in zip(v, Bs[j])]
            Bs.append(v)
        return Bs, mu

    Bs, mu = gram_schmidt()
    i = 1
    while i < k:
        for j in range(i - 1, -1, -1):              # size reduction
            r = round(mu[i][j])
            if r:
                B[i] = [x - r * y for x, y in zip(B[i], B[j])]
                Bs, mu = gram_schmidt()
        norm = lambda v: sum(x * x for x in v)
        if norm(Bs[i]) >= (delta - mu[i][i - 1] ** 2) * norm(Bs[i - 1]):
            i += 1                                   # Lovasz condition holds
        else:
            B[i], B[i - 1] = B[i - 1], B[i]
            Bs, mu = gram_schmidt()
            i = max(i - 1, 1)
    return B


def postprocess(samples, N, b, q, R):
    """Lattice L' from Lemma 4.4 (S = 1/delta) -> LLL -> check the vectors -> gcd."""
    d, m, D = len(b), len(samples), 2 ** q
    a = [x * x % N for x in b]
    S = max(1, round(math.sqrt(2) * R / math.sqrt(d)))   # S = 1/delta, delta = sqrt(d)/(sqrt(2) R)
    # Basis rows multiplied by D so that all entries are integers:
    #   (D*e_j | S*k_1j, ..., S*k_mj)   and   (0 | S*D*e_i)
    basis = []
    for j in range(d):
        basis.append([D if t == j else 0 for t in range(d)] + [S * k[j] for k in samples])
    for i in range(m):
        basis.append([0] * d + [S * D if t == i else 0 for t in range(m)])
    found = []
    for vec in lll(basis):
        u = [x // D for x in vec[:d]]               # first d coordinates
        if not any(u):
            continue
        in_L = math.prod(pow(ai, ui, N) for ai, ui in zip(a, u)) % N == 1
        if not in_L:
            continue
        x = math.prod(pow(bi, ui, N) for bi, ui in zip(b, u)) % N  # x^2 = 1 mod N
        found.append((u, x))
        if x not in (1, N - 1):                       # nontrivial square root of 1
            return math.gcd(x - 1, N), found
    return None, found


# ---------- Main program ----------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Toy demonstration of Regev's factoring algorithm")
    ap.add_argument("--N", type=int, default=35, help="number to factor")
    ap.add_argument("--d", type=int, default=2, help="dimension (number of z-registers)")
    ap.add_argument("--q", type=int, default=6, help="qubits per z-register, D = 2^q")
    ap.add_argument("--R", type=float, default=None, help="Gaussian radius (default D/(2*sqrt(d)))")
    ap.add_argument("--attempts", type=int, default=10, help="how many times to retry on failure")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--plot", action="store_true", help="save a map of 4000 measurements (d = 2 only)")
    args = ap.parse_args()

    N, d, q = args.N, args.d, args.q
    D = 2 ** q
    R = args.R or D / (2 * math.sqrt(d))           # condition from the paper: D >= 2*sqrt(d)*R
    trivial = check_input(N)
    if trivial:
        print(f"N = {N} is even or a prime power: factor {trivial} is found classically.")
        return
    b = choose_small_primes(N, d)
    a = [x * x % N for x in b]
    qc = build_circuit(N, a, q, R)
    print(f"N = {N}, d = {d}, b = {b}, a = b^2 mod N = {a}")
    print(f"D = {D}, R = {R:.2f}, qubits: {qc.num_qubits} "
          f"({d} x {q} in z-registers + {N.bit_length()} in the work register)")

    rng = np.random.default_rng(args.seed)
    for attempt in range(1, args.attempts + 1):
        samples = sample_w(qc, d, q, shots=d + 4, seed=int(rng.integers(1 << 30)))
        print()
        print(f"Attempt {attempt}: {d + 4} circuit runs, w = k/{D}:")
        for k in samples:
            print("   k =", k, "  w =", tuple(round(x / D, 3) for x in k))
        factor, found = postprocess(samples, N, b, q, R)
        for u, x in found:
            print(f"   vector u = {u} is in L:  prod b_i^u_i mod N = {x}")
        if factor:
            print()
            print(f"Success: {N} = {factor} x {N // factor}")
            break
        print("   no nontrivial square root of 1 found, retrying")

    if args.plot and d == 2:
        import matplotlib.pyplot as plt
        many = np.array(sample_w(qc, d, q, shots=4000, seed=args.seed))
        H = np.zeros((D, D))
        for k1, k2 in many:
            H[k2, k1] += 1
        h = 0.5 / D                                  # cell k is centred at k/D
        plt.figure(figsize=(4.2, 3.6))
        plt.imshow(H, origin="lower", extent=(-h, 1 - h, -h, 1 - h), cmap="Purples")
        plt.colorbar(label="number of measurements")
        plt.xlabel(r"$w_1$")
        plt.ylabel(r"$w_2$")
        plt.title(f"N = {N}: 4000 measurements")
        plt.tight_layout()
        plt.savefig("regev_samples.png", dpi=200)
        print("Figure saved: regev_samples.png")


if __name__ == "__main__":
    main()
