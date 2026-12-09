"""Variant 4 data """

from __future__ import annotations

VARIANT = 4
ALICE_BITS = "010111001011"  # b_A, round 1 first
ALICE_BASES = "x+x+xx++x+x+"  # beta_A: "+" = B+ (rectilinear), "x" = Bx (diagonal)
BOB_BASES = "xx+xx++xx+++"  # beta_B
DELTA = 0.3  # share of the sifted key revealed for the QBER test
Q_NOISE = 0.02  # probability of an X error in the channel
P_EVE = 0.3  # probability that Eve intercepts a qubit
