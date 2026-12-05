"""Individual variant 3 and the numbers used in the other experiments."""

from __future__ import annotations

# variant 3: N = 143 (8 bits), three bases coprime to N
N_VARIANT = 143
BASES = (10, 3, 4)

# small example for the analysis of the five intermediate states (task 1b)
SMALL = (21, 2)
SANITY = (15, 7)

# task 3: balanced odd semiprimes p*q (p < q primes) of every bit length n
SEMIPRIMES = {
    4: 15,  # 3 * 5
    5: 21,  # 3 * 7
    6: 35,  # 5 * 7
    7: 91,  # 7 * 13
    8: 143,  # 11 * 13
    9: 323,  # 17 * 19
    10: 899,  # 29 * 31
    11: 1763,  # 41 * 43
    12: 3599,  # 59 * 61
    13: 6557,  # 79 * 83
    14: 10403,  # 101 * 103
    15: 19043,  # 137 * 139
    16: 39203,  # 197 * 199
}
