"""QAOA hybrid loop for a data-center QUBO.

The cost Hamiltonian of a QUBO is a sum of Z and ZZ terms, so it is diagonal
in the computational basis. One QAOA layer multiplies each amplitude by a
phase from that diagonal, then applies an X rotation on every qubit (the
mixer). A classical COBYLA optimizer chooses the phase angles. After it
stops, the state is measured and the lowest-cost feasible placement among
the most probable bitstrings is returned.

Measurement candidates are only the most probable basis states and a batch
of shots. The probability of the optimum, when it is reported, is computed
afterwards from the finished state. It is not used to pick the answer.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import minimize

from src.models import Assignment, placement_cost
from src.qubo import EncodedProblem, feasible_assignment


@dataclass
class QAOAResult:
    assignment: Assignment | None
    cost: float | None
    feasible: bool
    expectation: float
    qubo_energy: float
    parameters: np.ndarray
    reps: int
    n_qubits: int
    n_parameters: int
    hamiltonian_terms: int
    cnots: int
    penalty: float
    shots: int
    top_k: int
    mode_probability: float
    mode_feasible: bool
    mode_cost: float | None
    best_sample_probability: float
    optimal_probability: float | None
    feasible_probability: float | None
    evaluations: int
    restarts: int
    history: list[float] = field(default_factory=list)
    runtime_s: float = 0.0


def cost_layer_cnots(hamiltonian: SparsePauliOp) -> int:
    """CNOTs in one cost layer using the standard parity-ladder synthesis.

    A weight-w Pauli rotation uses 2(w-1) CNOTs. The mixer is only RX gates.
    """
    paulis = hamiltonian.paulis
    weight = np.count_nonzero(np.logical_or(paulis.x, paulis.z), axis=1)
    return int(np.sum(2 * np.maximum(weight - 1, 0)))


def hamiltonian_diagonal(hamiltonian: SparsePauliOp) -> np.ndarray:
    matrix = hamiltonian.to_matrix(sparse=True)
    diagonal = np.real(np.asarray(matrix.diagonal())).astype(np.float64, copy=False)
    if diagonal.shape != (2 ** hamiltonian.num_qubits,):
        raise RuntimeError("cost Hamiltonian is not diagonal; this QUBO simulator cannot run it")
    return diagonal


def apply_mixer(state: np.ndarray, beta: float, n_qubits: int) -> np.ndarray:
    """Apply exp(-i beta X) on every qubit. Qubit 0 is the least significant bit."""
    cos = np.cos(beta)
    sin = -1j * np.sin(beta)
    tensor = state.reshape([2] * n_qubits)
    for qubit in range(n_qubits):
        axis = n_qubits - 1 - qubit
        tensor = np.moveaxis(tensor, axis, 0)
        zero = tensor[0].copy()
        one = tensor[1].copy()
        tensor[0] = cos * zero + sin * one
        tensor[1] = sin * zero + cos * one
        tensor = np.moveaxis(tensor, 0, axis)
    return np.ascontiguousarray(tensor).reshape(-1)


def qaoa_state(diagonal: np.ndarray, gammas: np.ndarray, betas: np.ndarray) -> np.ndarray:
    n_qubits = int(np.log2(diagonal.size))
    amplitude = 2 ** (-0.5 * n_qubits)
    state = np.full(diagonal.size, amplitude, dtype=np.complex128)
    for gamma, beta in zip(gammas, betas):
        state = state * np.exp(-1j * gamma * diagonal)
        state = apply_mixer(state, float(beta), n_qubits)
    return state


def _sample_candidates(
    probabilities: np.ndarray,
    rng: np.random.Generator,
    shots: int,
    top_k: int,
) -> tuple[np.ndarray, int]:
    top_k = min(top_k, int(probabilities.size))
    top = np.argpartition(probabilities, -top_k)[-top_k:]
    draws = rng.choice(probabilities.size, size=shots, replace=True, p=probabilities)
    return np.unique(np.concatenate([top, draws])), int(np.argmax(probabilities))


def solve_qaoa(
    encoded: EncodedProblem,
    *,
    reps: int = 1,
    maxiter: int = 80,
    restarts: int = 3,
    shots: int = 4096,
    top_k: int = 32,
    seed: int = 7,
    optimal: Assignment | None = None,
    verbose: bool = False,
) -> QAOAResult:
    """Minimize the QAOA energy, then read a placement from the measured state."""
    if reps < 1:
        raise ValueError("reps must be at least 1")
    if restarts < 1:
        raise ValueError("restarts must be at least 1")
    if encoded.n_qubits > 16:
        raise ValueError(f"{encoded.n_qubits} qubits is past the statevector limit of this study (16)")

    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    diagonal = hamiltonian_diagonal(encoded.hamiltonian)
    # Center and scale so COBYLA's step size matches the phase landscape.
    # This is a reparameterization: the states QAOA can prepare do not change.
    mean = float(diagonal.mean())
    centered = diagonal - mean
    scale = float(np.max(np.abs(centered)))
    if scale == 0:
        scale = 1.0
    normalized = centered / scale

    evaluations = 0
    best_energy = float("inf")
    best_theta = np.zeros(2 * reps)
    best_history: list[float] = []

    def run_state(theta: np.ndarray) -> tuple[float, np.ndarray]:
        gammas = np.asarray(theta[0::2], dtype=float)
        betas = np.asarray(theta[1::2], dtype=float)
        state = qaoa_state(normalized, gammas, betas)
        probabilities = np.abs(state) ** 2
        energy = float(np.dot(probabilities, normalized))
        return energy, state

    for restart in range(restarts):
        if restart == 0:
            theta0 = np.array([0.4, 0.6] * reps, dtype=float)
        else:
            theta0 = rng.uniform(0.0, np.pi, size=2 * reps)
        history: list[float] = []
        best_restart_energy = float("inf")
        best_restart_theta = theta0.copy()

        def objective(theta: np.ndarray, trace: list[float] = history) -> float:
            nonlocal evaluations, best_restart_energy, best_restart_theta
            evaluations += 1
            normalized_energy, _ = run_state(theta)
            original_energy = normalized_energy * scale + mean
            trace.append(original_energy)
            if normalized_energy < best_restart_energy:
                best_restart_energy = normalized_energy
                best_restart_theta = np.asarray(theta, dtype=float).copy()
            return normalized_energy

        minimize(
            objective,
            theta0,
            method="COBYLA",
            options={"maxiter": maxiter, "rhobeg": 0.5, "tol": 1e-4},
        )
        original_best = best_restart_energy * scale + mean
        if verbose:
            print(
                f"  restart {restart + 1}/{restarts}: "
                f"energy {original_best:.3f} after {len(history)} evaluations"
            )
        if original_best < best_energy:
            best_energy = original_best
            best_theta = best_restart_theta
            best_history = history

    _, state = run_state(best_theta)
    probabilities = np.abs(state) ** 2
    probabilities = np.clip(probabilities, 0.0, None)
    total = float(probabilities.sum())
    if total <= 0:
        raise RuntimeError("QAOA state has zero probability mass")
    probabilities /= total

    candidate_indices, mode_index = _sample_candidates(probabilities, rng, shots, top_k)
    best_assignment: Assignment | None = None
    best_cost: float | None = None
    best_probability = 0.0
    for index in candidate_indices:
        assignment = feasible_assignment(encoded, int(index))
        if assignment is None:
            continue
        cost = placement_cost(encoded.instance, assignment)
        probability = float(probabilities[int(index)])
        better_cost = best_cost is None or cost < best_cost - 1e-9
        same_cost_more_likely = (
            best_cost is not None
            and abs(cost - best_cost) <= 1e-9
            and probability > best_probability
        )
        if better_cost or same_cost_more_likely:
            best_assignment = assignment
            best_cost = cost
            best_probability = probability

    mode_assignment = feasible_assignment(encoded, int(mode_index))
    mode_cost = None if mode_assignment is None else placement_cost(encoded.instance, mode_assignment)

    feasible_mass = 0.0
    optimal_mass = 0.0
    optimal_items = None if optimal is None else tuple(sorted(optimal.items()))
    for index, probability in enumerate(probabilities):
        if probability < 1e-15:
            continue
        assignment = feasible_assignment(encoded, index)
        if assignment is None:
            continue
        feasible_mass += float(probability)
        if optimal_items is not None and tuple(sorted(assignment.items())) == optimal_items:
            optimal_mass += float(probability)

    return QAOAResult(
        assignment=best_assignment,
        cost=best_cost,
        feasible=best_assignment is not None,
        expectation=best_energy,
        qubo_energy=best_energy + encoded.offset,
        parameters=best_theta,
        reps=reps,
        n_qubits=encoded.n_qubits,
        n_parameters=2 * reps,
        hamiltonian_terms=len(encoded.hamiltonian),
        cnots=reps * cost_layer_cnots(encoded.hamiltonian),
        penalty=encoded.penalty,
        shots=shots,
        top_k=top_k,
        mode_probability=float(probabilities[mode_index]),
        mode_feasible=mode_assignment is not None,
        mode_cost=mode_cost,
        best_sample_probability=best_probability,
        optimal_probability=None if optimal is None else optimal_mass,
        feasible_probability=feasible_mass,
        evaluations=evaluations,
        restarts=restarts,
        history=best_history,
        runtime_s=time.perf_counter() - started,
    )
