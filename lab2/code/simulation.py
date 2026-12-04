"""Simulation helpers and project paths (thin wrappers over qiskit-aer)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from grover import to_x_order
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "LaTeX" / "figures"

SHOTS = 8192
SEED = 2026

_BACKEND = AerSimulator(method="statevector")


def sample_counts(
    qc: QuantumCircuit, shots: int = SHOTS, seed: int | None = SEED
) -> dict[str, int]:
    """Run a measured circuit on Aer (SamplerV2); keys in variable order x1..xn."""
    tqc = transpile(qc, _BACKEND, optimization_level=0)
    sampler = SamplerV2(
        seed=seed, options={"backend_options": {"method": "statevector"}}
    )
    result = sampler.run([tqc], shots=shots).result()
    creg = qc.cregs[0].name
    counts = getattr(result[0].data, creg).get_counts()
    return {to_x_order(k): v for k, v in counts.items()}


def x_probabilities(qc: QuantumCircuit, n: int) -> np.ndarray:
    """Exact marginal distribution of the first n qubits; index = int(x1..xn, 2)."""
    probs = Statevector(qc.remove_final_measurements(inplace=False)).probabilities(
        range(n)
    )
    out = np.zeros(2**n)
    for idx, p in enumerate(probs):  # Qiskit index -> x1..xn index
        out[int(format(idx, f"0{n}b")[::-1], 2)] = p
    return out


def ensure_dirs() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
