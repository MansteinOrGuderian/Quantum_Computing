"""Simulation helpers and project paths (thin wrappers over qiskit-aer)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from qft import iqft
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.library import SetStatevector
from qiskit_aer.primitives import SamplerV2

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
LATEX = ROOT / "LaTeX"
FIGURES = LATEX / "figures"

SHOTS = 8192
SEED = 2026

BACKEND = AerSimulator(method="statevector")


def sample(qc: QuantumCircuit, shots: int = SHOTS, seed: int | None = SEED) -> list[int]:
    """Run a measured circuit on Aer (SamplerV2); the values y of register "y", shot by shot."""
    tqc = transpile(qc, BACKEND, optimization_level=0)
    sampler = SamplerV2(seed=seed, options={"backend_options": {"method": "statevector"}})
    result = sampler.run([tqc], shots=shots).result()
    return [int(b, 2) for b in result[0].data.y.get_bitstrings()]


def counts_of(values: list[int]) -> dict[int, int]:
    out: dict[int, int] = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))


def probabilities(qc: QuantumCircuit, qubits: list[int]) -> np.ndarray:
    """Exact marginal distribution of `qubits` (qubits[0] = least significant bit)."""
    circ = qc.remove_final_measurements(inplace=False)
    circ.save_probabilities(qubits)
    result = BACKEND.run(transpile(circ, BACKEND, optimization_level=0)).result()
    return np.asarray(result.data(0)["probabilities"])


def statevector(qc: QuantumCircuit) -> np.ndarray:
    circ = qc.remove_final_measurements(inplace=False)
    circ.save_statevector()
    result = BACKEND.run(transpile(circ, BACKEND, optimization_level=0)).result()
    return np.asarray(result.data(0)["statevector"])


def iqft_probabilities(state: np.ndarray, m: int, k_max: int | None) -> np.ndarray:
    """Load a state of the full circuit (counting qubits = 0..m-1), apply the
    (approximate) inverse QFT to the counting qubits and return P(y)."""
    num_qubits = int(np.log2(len(state)))
    circ = QuantumCircuit(num_qubits)
    circ.append(SetStatevector(state), circ.qubits)
    circ.compose(iqft(m, k_max), range(m), inplace=True)
    circ.save_probabilities(list(range(m)))
    result = BACKEND.run(transpile(circ, BACKEND, optimization_level=0)).result()
    return np.asarray(result.data(0)["probabilities"])


def ensure_dirs() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
